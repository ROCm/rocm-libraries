# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Which store batches convert the bf16 elements of consecutive stores together.

GlobalWriteBatchWriter._bf16StoreWeaveStores gives the number of stores per group: 4 stores of
one element or 2 stores of two, only for targets that round with vector ALU instructions
(RDNA) and only for the plain store path. GlobalWriteBatchWriter._bf16BorrowTemps lends the
registers of the interleaved conversion while a conversion is emitted, and
PackData_BF16.interleaveOn says which kernels may convert interleaved."""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from tensilelite.Common.DataType import DataType  # noqa: E402
from tensilelite.Components.GlobalWriteBatch import GlobalWriteBatchWriter  # noqa: E402
from rocisa.enum import RegisterType  # noqa: E402
from rocisa import rocIsa  # noqa: E402
from rocisa.register import RegisterPool  # noqa: E402

from tensilelite.Components.PackData import PackData_BF16  # noqa: E402
from tensilelite.KernelWriterAssembly import KernelWriterAssembly  # noqa: E402

pytestmark = pytest.mark.unit


def _writer(arch="gfx1151", dest="B", **over):
    init_rocisa(arch, 32)
    kernel = {"ProblemType": {"DestDataType": DataType(dest)}, "GroupLoadStore": False, "ExpertSchedulingMode": 0,
              "UseSubtileImpl": False, "_GlobalAccumulation": None, "BufferStore": True}
    kernel.update(over.pop("kernel", {}))
    asmCaps = {"SeparateVscnt": True, "SeparateVMcnt": False}
    asmCaps.update(over.pop("asmCaps", {}))
    kernel["ProblemType"]["HighPrecisionAccumulate"] = True
    kernel.setdefault("CompactLoopStore", False)
    ti = rocIsa.getInstance()
    states = SimpleNamespace(asmCaps=dict(ti.getAsmCaps(), **asmCaps), archCaps=ti.getArchCaps())
    w = SimpleNamespace(kernel=kernel, needsAccumToDestConversion=True, packdata=PackData_BF16(),
                        gwvw=1, atomic=False, storeRemap=0, edge=False, parentWriter=SimpleNamespace(states=states))
    for k, v in over.items():
        setattr(w, k, v)
    w._bf16InterleaveOn = lambda: GlobalWriteBatchWriter._bf16InterleaveOn(w)
    return w


def _stores(w, is16bitSubtile=False, tdmStore=False):
    return GlobalWriteBatchWriter._bf16StoreWeaveStores(w, is16bitSubtile, tdmStore)


@pytest.mark.parametrize("gwvw,stores", [(1, 4), (2, 2), (4, 0), (8, 0)])
def test_group_size_by_store_width(gwvw, stores):
    assert _stores(_writer(gwvw=gwvw)) == stores


def test_targets_with_a_bf16_conversion_instruction_keep_their_code():
    assert _stores(_writer(arch="gfx950")) == 0


@pytest.mark.parametrize("over", [
    dict(dest="H"), dict(needsAccumToDestConversion=False), dict(atomic=True), dict(storeRemap=4),
    dict(kernel={"GroupLoadStore": True}), dict(kernel={"ExpertSchedulingMode": 1}), dict(kernel={"UseSubtileImpl": True}),
    dict(kernel={"_GlobalAccumulation": "MultipleBuffer"}), dict(kernel={"_GlobalAccumulation": "MultipleBufferSingleKernel"}),
    dict(edge=True, kernel={"BufferStore": False}),
])
def test_other_store_paths_keep_one_store_after_the_other(over):
    assert _stores(_writer(**over)) == 0


def test_subtile_and_tdm_stores_are_excluded():
    assert _stores(_writer(), is16bitSubtile=True) == 0
    assert _stores(_writer(), tdmStore=True) == 0


def test_edge_batch_with_buffer_stores_is_woven():
    assert _stores(_writer(edge=True)) == 4


def test_a_target_that_counts_stores_with_loads_keeps_one_store_after_the_other():
    # the store wait count is then derived from the stores issued in emission order
    assert _stores(_writer(asmCaps={"SeparateVscnt": False})) == 0
    assert _stores(_writer(asmCaps={"SeparateVscnt": False, "SeparateVMcnt": True})) == 4


# ---- which batches store a single bf16 from the high half of its register (_bf16StoreHigh) ----

def _high(w, is16bitSubtile=False, tdmStore=False):
    w.storeBiasD = getattr(w, "storeBiasD", 0)
    return GlobalWriteBatchWriter._bf16StoreHigh(w, is16bitSubtile, tdmStore)


def test_a_plain_buffer_store_of_one_element_takes_the_high_half():
    assert _high(_writer()) is True
    assert _high(_writer(edge=True)) is True


@pytest.mark.parametrize("over", [
    dict(gwvw=2), dict(gwvw=4),                                  # two or more elements are packed to a register
    dict(arch="gfx950"), dict(dest="H"),                         # one conversion instruction: the value is in the low half
    dict(needsAccumToDestConversion=False),
    dict(atomic=True), dict(storeRemap=4), dict(storeBiasD=1),   # the register is read again after the conversion
    dict(kernel={"BufferStore": False}),
    dict(kernel={"_GlobalAccumulation": "MultipleBuffer"}), dict(kernel={"_GlobalAccumulation": "MultipleBufferSingleKernel"}),
])
def test_other_batches_store_the_low_half(over):
    assert _high(_writer(**over)) is False


def test_subtile_and_tdm_stores_take_the_low_half():
    assert _high(_writer(), is16bitSubtile=True) is False
    assert _high(_writer(), tdmStore=True) is False


def test_expert_scheduling_mode_and_grouped_load_store_still_take_the_high_half():
    # the high half changes the store instruction, not the order of the stores
    assert _high(_writer(kernel={"ExpertSchedulingMode": 2})) is True
    assert _high(_writer(kernel={"GroupLoadStore": True})) is True


# ---- the registers are borrowed while a conversion is emitted (_bf16BorrowTemps) ----

def _borrower(freeVgprs, freeSgprs=4, arch="gfx1151", dest="B"):
    """A store writer over pools of 16 registers with the top ``free`` ones available."""
    init_rocisa(arch, 32)
    ti = rocIsa.getInstance()
    vgprs = RegisterPool(16, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False)
    sgprs = RegisterPool(16, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False)
    if freeVgprs:
        vgprs.add(16 - freeVgprs, freeVgprs, "free")
    if freeSgprs:
        sgprs.add(16 - freeSgprs, freeSgprs, "free")
    kernel = {"ProblemType": {"DestDataType": DataType(dest), "HighPrecisionAccumulate": True},
              "UseSubtileImpl": False, "CompactLoopStore": False}
    states = SimpleNamespace(archCaps=ti.getArchCaps(), asmCaps=ti.getAsmCaps())
    writer = SimpleNamespace(kernel=kernel, packdata=PackData_BF16(), laneSGPRC=1,
                             cvtVgprStruct=KernelWriterAssembly.BF16CVTVgprStruct(vgprBf16Temp=0),
                             parentWriter=SimpleNamespace(vgprPool=vgprs, sgprPool=sgprs, states=states))
    writer._bf16InterleaveOn = lambda: GlobalWriteBatchWriter._bf16InterleaveOn(writer)
    writer._bf16TempsFree = lambda: GlobalWriteBatchWriter._bf16TempsFree(writer)
    return writer, vgprs, sgprs


def test_free_registers_are_borrowed_and_given_back():
    writer, vgprs, sgprs = _borrower(freeVgprs=5)
    struct, borrowed = GlobalWriteBatchWriter._bf16BorrowTemps(writer)
    assert borrowed == (struct.vgprBf16TempExtra, struct.sgprBf16Mask2) and PackData_BF16.canInterleave(struct)
    assert (vgprs.available(), vgprs.size(), sgprs.available(), sgprs.size()) == (2, 16, 3, 16)
    assert not PackData_BF16.canInterleave(writer.cvtVgprStruct)          # the store's own struct is not changed
    GlobalWriteBatchWriter._bf16ReturnTemps(writer, borrowed)
    assert (vgprs.available(), vgprs.size(), sgprs.available(), sgprs.size()) == (5, 16, 4, 16)


@pytest.mark.parametrize("freeVgprs,freeSgprs", [(0, 4), (1, 4), (2, 4), (8, 0)])
def test_the_pools_never_grow_for_the_registers(freeVgprs, freeSgprs):
    writer, vgprs, sgprs = _borrower(freeVgprs, freeSgprs)
    struct, borrowed = GlobalWriteBatchWriter._bf16BorrowTemps(writer)
    assert borrowed is None and struct is writer.cvtVgprStruct and not PackData_BF16.canInterleave(struct)
    GlobalWriteBatchWriter._bf16ReturnTemps(writer, borrowed)             # nothing to give back
    assert (vgprs.available(), vgprs.size(), sgprs.available(), sgprs.size()) == (freeVgprs, 16, freeSgprs, 16)


def test_three_free_registers_that_are_not_together_are_not_borrowed():
    writer, _, sgprs = _borrower(freeVgprs=0)
    vgprs = RegisterPool(16, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False)
    for start in (2, 5, 9):
        vgprs.add(start, 1, "free")
    writer.parentWriter.vgprPool = vgprs
    assert GlobalWriteBatchWriter._bf16BorrowTemps(writer)[1] is None
    assert (vgprs.available(), vgprs.size(), sgprs.available()) == (3, 16, 4)


@pytest.mark.parametrize("over", [dict(arch="gfx950"), dict(arch="gfx1250"), dict(dest="H")])
def test_a_kernel_that_does_not_convert_interleaved_borrows_nothing(over):
    writer, vgprs, sgprs = _borrower(freeVgprs=8, **over)
    struct, borrowed = GlobalWriteBatchWriter._bf16BorrowTemps(writer)
    assert borrowed is None and struct is writer.cvtVgprStruct and (vgprs.available(), sgprs.available()) == (8, 4)


# ---- which kernels may convert interleaved (PackData_BF16.interleaveOn) ----

def _kernel(dest="B", hpa=True, **over):
    k = {"ProblemType": {"DestDataType": DataType(dest), "HighPrecisionAccumulate": hpa},
         "UseSubtileImpl": False, "CompactLoopStore": False}
    k.update(over)
    return k


def _caps(arch):
    """The capabilities the generator probes for ``arch``."""
    init_rocisa(arch, 32)
    ti = rocIsa.getInstance()
    return ti.getArchCaps(), ti.getAsmCaps()


# RDNA 3, 3.5 and 4: no f32 -> bf16 conversion instruction
@pytest.mark.parametrize("arch", ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
                                  "gfx1170", "gfx1171", "gfx1200", "gfx1201"])
def test_rdna_bf16_kernels_convert_interleaved(arch):
    assert PackData_BF16.interleaveOn(_kernel(), *_caps(arch)) is True


# CDNA: gfx950 and gfx1250 convert with one instruction; the others have no vgpr banks
@pytest.mark.parametrize("arch", ["gfx90a", "gfx942", "gfx950", "gfx1250"])
def test_other_architectures_keep_their_code(arch):
    assert PackData_BF16.interleaveOn(_kernel(), *_caps(arch)) is False


_RDNA = ({"VgprBank": True}, {"HasBF16CVT": False})


@pytest.mark.parametrize("kernel,caps", [
    (_kernel(dest="H"), _RDNA),                       # fp16: one conversion instruction, nothing to interleave
    (_kernel(hpa=False), _RDNA),
    (_kernel(UseSubtileImpl=True), _RDNA),
    (_kernel(CompactLoopStore=True), _RDNA),
    (_kernel(), ({"VgprBank": True}, {"HasBF16CVT": True})),
    (_kernel(), ({"VgprBank": False}, {"HasBF16CVT": False})),
])
def test_kernels_without_the_rounding_chain_reserve_nothing(kernel, caps):
    assert PackData_BF16.interleaveOn(kernel, *caps) is False
