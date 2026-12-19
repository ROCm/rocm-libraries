# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emission contracts for DataParallel with StaticGrid assignment.

Every workgroup processes complete tiles, so no partial reduction, workspace,
or synchronizer flags are needed. The DataParallel component folds local K
bounds and omits AddressWS, AddressFlags, SrdWS, StreamKLocalStart, and
StreamKLocalEnd. These tests compare those paths with partial-tile StreamK
emission and check canonical SizeMapping metadata.

The component-level harness (SimpleNamespace / mock-writer + rocisa RegisterPool,
introspecting emitted items) is reused from ``test_PrefetchAcrossPersistent``; the
real-Solution gfx1250 fixtures (auto-skip without an amdclang++ that can target
gfx1250) are reused from ``test_prefetchgl2_streamk_guard``.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from rocisa.code import Label, Module
from rocisa.container import sgpr, vgpr
from rocisa.enum import RegisterType
from rocisa.instruction import (
    SAddCU32,
    SAddU32,
    SAndB32,
    SBranch,
    SCmpEQU32,
    SCmpEQU64,
    SCmpGeU32,
    SMovB32,
    SMulHIU32,
    SMulI32,
    SSubU32,
    VMovB32,
)
from rocisa.register import RegisterPool

import tensilelite.KernelWriter as kw_module
import tensilelite.KernelWriterAssembly as kwa_module
from tensilelite.Common.DataType import DataType
from tensilelite.Components.StreamK import StreamKTwoTileDPFirst
from tensilelite.Components.TileProcessingStrategy import DataParallel
from tensilelite.Components.PersistentLoop import PersistentLoopOn
from tensilelite.Components.WorkAssignment import StaticGrid
from tensilelite.Components.Subtile.SubtileGREmit import tdmApplyTileKOffsetSubtile
from tensilelite.Contractions import SizeMapping

# Reuse the established component-level harness helpers rather than reinventing
# them (see test_segment_interleave_state / cms_validation_base for the in-repo
# cross-test-module import idiom).
from test_PrefetchAcrossPersistent import (
    _StubLabels,
    _StubStreamK,
    _ClassicPapWrapperWriter,
    _instruction_indices,
    _module_items,
    _pap_wrapper_kernel,
    _tensor_parameters,
)

# Reuse the gfx1250 global setup and PrefetchGL2 capability gate. The assembler
# fixture is inherited from unit/conftest.py.
from test_prefetchgl2_streamk_guard import (  # noqa: F401  (fixtures used by name)
    _gp_gfx1250,
    gfx1250_iim,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Shared minimal mock writer for the StreamK component / TDM emitter methods.
# The DP-only branches of the methods under test early-return or emit a tiny
# constant sequence, so only a small surface of the real writer is exercised.
# ---------------------------------------------------------------------------
class _SimpleSgprPool:
    def __init__(self):
        self._next = 40
        self.checked_out = []
        self.checked_in = []

    def checkOut(self, size, tag="", *args, **kwargs):
        base = self._next
        self._next += size
        self.checked_out.append((base, size, tag))
        return base

    def checkOutAligned(self, size, alignment, tag="", *args, **kwargs):
        self._next += (-self._next) % alignment
        return self.checkOut(size, tag)

    def checkIn(self, idx):
        self.checked_in.append(idx)


class _SKWriter:
    """Mock writer sufficient to drive the StreamK.py Common methods and the
    KernelWriterAssembly TDM StreamK-offset helpers, for both DP-only (constant
    fold / early return) and non-DP-only (partial-tile) paths."""

    def tileReg(self, name):
        return name

    def __init__(self):
        self.labels = _StubLabels()
        self.sgprPool = _SimpleSgprPool()
        # Hands out indices and records them, which is all a vgpr pool has to do
        # for these methods, so the same stub serves both files.
        self.vgprPool = _SimpleSgprPool()
        self.states = SimpleNamespace(
            unrollIdx=0,
            indexChars=["I", "J", "K", "L", "M"],
            persistentConstVgprs={},
            papIssueInLastTrip=False,
            # loopDepthUBytes is the whole iteration's K extent and depthUBytes
            # the owning LocalSplitU group's; they coincide at LocalSplitU=1,
            # which is what this stub models.
            a=SimpleNamespace(tileInfo=SimpleNamespace(depthUBytes=256,
                                                       loopDepthUBytes=256)),
            b=SimpleNamespace(tileInfo=SimpleNamespace(depthUBytes=256,
                                                       loopDepthUBytes=256)),
        )
        self._next_tmp = 90

    @contextmanager
    def allocTmpSgpr(self, size, alignment=1, tag=""):
        base = self._next_tmp
        self._next_tmp += size + alignment
        yield SimpleNamespace(idx=base, size=size)

    @contextmanager
    def allocTmpSgprList(self, nums, alignmentList=None, tag=""):
        out = []
        for size in nums:
            out.append(SimpleNamespace(idx=self._next_tmp, size=size))
            self._next_tmp += size
        yield out

    # StreamK constant SGPRs are kept in-place (returns the symbolic name) in this
    # mock; isPersistentConstantsToVgprEnabled=False so no VGPR readfirstlane fires.
    def acquirePersistentConstSgpr(self, kernel, name):
        return name

    def releasePersistentConstSgpr(self, nameOrIdx):
        pass

    def isPersistentConstantsToVgprEnabled(self, kernel):
        return False

    def readbackStreamKConst(self, kernel, dst, name):
        return Module("readback %s" % name)

    def cmpNamedArgTypeEq(self, module, value, comment=""):
        kw_module.KernelWriter.cmpNamedArgTypeEq(self, module, value, comment)

    def strideRef(self, tc, idx):
        return 1

    def s_mul_u64_u32(self, *args, **kwargs):
        return Module("s_mul_u64_u32 stub")


    globalReadIncsOperand = kwa_module.KernelWriterAssembly.globalReadIncsOperand
    useConstSgprGlobalReadIncsForTc = kwa_module.KernelWriterAssembly.useConstSgprGlobalReadIncsForTc

    def isTdmWaveSeparated(self, kernel):
        return kwa_module.KernelWriterAssembly.isTdmWaveSeparated(self, kernel)


    def tdmFusePaired(self, kernel):
        return kwa_module.KernelWriterAssembly.tdmFusePaired(self, kernel)


    def _tdmPairedParityOrder(self, kernel, tpa, tpb):
        return kwa_module.KernelWriterAssembly._tdmPairedParityOrder(self, kernel, tpa, tpb)


    def tdmPairOnEveryWave(self, kernel, tpa, tpb):
        return kwa_module.KernelWriterAssembly.tdmPairOnEveryWave(self, kernel, tpa, tpb)


def _sk_common_kernel(dp_only):
    return {
        "TileProcessingStrategy": "DataParallel" if dp_only else "StreamK",
        "WorkAssignment": "StaticGrid",
        "NoTailLoop": True,
        "DepthU": 64,
        "ProblemType": {
            "Sparse": 0,
            "IndicesSummation": [0],
            "ComputeDataType": DataType("s"),
        },
    }


def _processing(dp_only=True):
    return DataParallel() if dp_only else StreamKTwoTileDPFirst()


# ---------------------------------------------------------------------------
# 1. classic PAP: the AddressFlags "parallel reduction: skip PAP" compare is
#    folded out under DP-only. Assignment owns the pending-work bound check.
# ---------------------------------------------------------------------------
def test_pap_addressflags_compare_folded_under_dp_only(monkeypatch):
    dp_items = _pap_items(monkeypatch, dp_only=True)
    nodp_items = _pap_items(monkeypatch, dp_only=False)

    # DP-only: no AddressFlags synchronizer compare ...
    assert not _instruction_indices(dp_items, SCmpEQU64, src_contains="AddressFlags")
    # non-DP-only: the AddressFlags compare is present (path unchanged).
    assert _instruction_indices(nodp_items, SCmpEQU64, src_contains="AddressFlags")

    assert _instruction_indices(dp_items, SCmpGeU32, src_contains="NextTile")
    assert _instruction_indices(nodp_items, SCmpGeU32, src_contains="PersistentIteration")


# ---------------------------------------------------------------------------
# 2. Subtile PAP (KernelWriter.prefetchAcrossPersistentSubtile): same fold.
# ---------------------------------------------------------------------------
class _SubtilePapWriter(_ClassicPapWrapperWriter):
    def setupPrefetchAcrossPersistentSubtileLoads(self, kernel, tpa, tpb, preloopGrModule=None):
        return Module("setupPrefetchAcrossPersistentSubtileLoads")


def _pap_items(monkeypatch, dp_only, subtile=False):
    processing = _processing(dp_only)
    processing.prefetchAcrossPersistentSetupNextTile = _StubStreamK().prefetchAcrossPersistentSetupNextTile
    monkeypatch.setattr(kw_module.Component.TileProcessingStrategy, "find", lambda writer: processing)
    monkeypatch.setattr(kw_module.Component.WorkAssignment, "find", lambda writer: StaticGrid())
    monkeypatch.setattr(kw_module.Component.PersistentLoop, "find", lambda writer: PersistentLoopOn())
    writer = _SubtilePapWriter() if subtile else _ClassicPapWrapperWriter()
    kernel = _pap_wrapper_kernel(UseSubtileImpl=subtile,
                                TileProcessingStrategy="DataParallel" if dp_only else "StreamK")
    writer.states.kernel = kernel
    writer.states.currentTileWork = processing.tileWork(kernel)
    tpa, tpb = _tensor_parameters()
    if subtile:
        module = kw_module.KernelWriter.prefetchAcrossPersistentSubtile(writer, kernel, tpa, tpb)
    else:
        module = kwa_module.KernelWriterAssembly.prefetchAcrossPersistent(writer, kernel, tpa, tpb)
    return list(module.flatitems())


def test_subtile_pap_addressflags_compare_folded_under_dp_only(monkeypatch):
    dp_items = _pap_items(monkeypatch, dp_only=True, subtile=True)
    nodp_items = _pap_items(monkeypatch, dp_only=False, subtile=True)

    assert not _instruction_indices(dp_items, SCmpEQU64, src_contains="AddressFlags")
    assert _instruction_indices(dp_items, SCmpGeU32, src_contains="NextTile")

    assert _instruction_indices(nodp_items, SCmpEQU64, src_contains="AddressFlags")
    assert _instruction_indices(nodp_items, SCmpGeU32, src_contains="PersistentIteration")


# ---------------------------------------------------------------------------
# 3. general-batched flag check (StreamK.stridedBatchOrGeneralBatch): DP-only
#    folds the AddressFlags synchronizer compare into an unconditional branch to
#    the general-batched target.
# ---------------------------------------------------------------------------
def _strided_or_general_items(dp_only):
    strided = Label("StridedBatchedGemmLoad", "")
    general = Label("GeneralBatchedGemmLoad", "")
    kernel = {
        "TileProcessingStrategy": "DataParallel" if dp_only else "StreamK",
        "WorkAssignment": "StaticGrid",
        "ProblemType": {"SupportUserArgs": True},
    }
    module = _processing(dp_only).routeToGeneralBatchedOrStridedBatched(_SKWriter(), strided, general, kernel)
    return list(module.flatitems()), general.getLabelName()


def test_general_batched_flag_check_folded_under_dp_only():
    dp_items, general_name = _strided_or_general_items(dp_only=True)
    nodp_items, _ = _strided_or_general_items(dp_only=False)

    # DP-only: no AddressFlags compare, and an unconditional branch to general.
    assert not _instruction_indices(dp_items, SCmpEQU64, src_contains="AddressFlags")
    assert any(isinstance(i, SBranch) and general_name in str(i) for i in dp_items)
    # Named ArgType==3 is masked (bit 8 = TDM wave-parity) then compared.
    assert _instruction_indices(dp_items, SAndB32, src_contains="ArgType")
    assert _instruction_indices(dp_items, SCmpEQU32)

    # non-DP-only: the AddressFlags synchronizer compare is present.
    assert _instruction_indices(nodp_items, SCmpEQU64, src_contains="AddressFlags")
    assert _instruction_indices(nodp_items, SAndB32, src_contains="ArgType")
    assert _instruction_indices(nodp_items, SCmpEQU32)


# ---------------------------------------------------------------------------
# 4. calculateLoopNumIterCommon: DP-only loop count folds to ItersPerTile (an
#    SMovB32) instead of StreamKLocalEnd - StreamKLocalStart (an SSubU32); and
#    computeLoadSrd / declareStaggerParms / tailLoopNumIter become empty.
# ---------------------------------------------------------------------------
def _calc_loop_num_iter_items(dp_only):
    writer = _SKWriter()
    kernel = _sk_common_kernel(dp_only)
    module = _processing(dp_only).calculateLoopNumIter(
        writer, kernel, "LoopCounterL", 0, SimpleNamespace(idx=50)
    )
    return list(module.flatitems())


def test_calculate_loop_num_iter_folds_to_iterspertile_under_dp_only():
    dp_items = _calc_loop_num_iter_items(dp_only=True)
    nodp_items = _calc_loop_num_iter_items(dp_only=False)

    # DP-only: loop count comes from an SMovB32 (ItersPerTile), never from an
    # SSubU32 reading the (now-absent) StreamKLocalStart/End SGPRs.
    assert not _instruction_indices(dp_items, SSubU32, src_contains="StreamKLocalStart")
    assert not _instruction_indices(dp_items, SSubU32, src_contains="StreamKLocalEnd")
    assert _instruction_indices(dp_items, SMovB32, dst_contains="LoopCounterL")

    # non-DP-only: loop count = StreamKLocalEnd - StreamKLocalStart.
    ssub = _instruction_indices(nodp_items, SSubU32, dst_contains="LoopCounterL")
    assert ssub
    ssub_item = nodp_items[ssub[0]]
    srcs = [str(s) for s in ssub_item.srcs]
    assert any("StreamKLocalEnd" in s for s in srcs)
    assert any("StreamKLocalStart" in s for s in srcs)


def test_dp_only_streamk_common_helpers_emit_empty_modules():
    writer = _SKWriter()
    kernel = _sk_common_kernel(dp_only=True)
    tp = {"tensorChar": "A", "bpe": 2}

    assert _processing().computeLoadSrd(writer, kernel, tp, 60).itemsSize() == 0
    assert _processing().declareStaggerParms(writer, kernel).itemsSize() == 0
    assert _processing().tailLoopNumIter(writer, kernel, sgpr("LoopCounterL")).itemsSize() == 0


# ---------------------------------------------------------------------------
# 5. graAddressesCommon: DP-only emits only VMovB32 of Address{tc}; no
#    StreamKLocalStart-scaled partial-tile offset.
# ---------------------------------------------------------------------------
def _gra_addresses_items(dp_only):
    writer = _SKWriter()
    kernel = _sk_common_kernel(dp_only)
    tp = {"tensorChar": "A", "bpe": 2}
    module = _processing(dp_only).graAddresses(writer, kernel, tp, 10)
    return list(module.flatitems())


def test_gra_addresses_dp_only_moves_only_base_address():
    dp_items = _gra_addresses_items(dp_only=True)
    nodp_items = _gra_addresses_items(dp_only=False)

    # DP-only: two VMovB32 of AddressA lo/hi, nothing scaled by StreamKLocalStart.
    assert len(_instruction_indices(dp_items, VMovB32, src_contains="AddressA")) == 2
    assert not any("StreamKLocalStart" in str(i) for i in dp_items)

    # non-DP-only: the partial-tile start offset (StreamKLocalStart * depthU) is
    # computed via SMulI32.
    assert _instruction_indices(nodp_items, SMulI32, src_contains="StreamKLocalStart")


# ---------------------------------------------------------------------------
# 6. TDM StreamK-offset appliers: DP-only makes the wave-separated K-offset and
#    the subtile K-offset no-ops, and the tail applier reads no StreamKLocalEnd.
# ---------------------------------------------------------------------------
def test_tdm_apply_streamk_offset_wave_separated_noop_under_dp_only():
    writer = _SKWriter()
    tpa, tpb = _tensor_parameters()

    for method in (kwa_module.KernelWriterAssembly.tdmApplyTileKOffsetWaveSeparated,
                   kwa_module.KernelWriterAssembly.tdmApplyTileKOffset):
        dp_mod = method(writer, {"TileProcessingStrategy": "DataParallel"}, tpa, tpb)
        assert dp_mod.itemsSize() == 0
    nodp_mod = kwa_module.KernelWriterAssembly.tdmApplyTileKOffsetWaveSeparated(
        writer, {"TileProcessingStrategy": "StreamK"}, tpa, tpb
    )

    assert _instruction_indices(_module_items(nodp_mod), SMulI32, src_contains="StreamKLocalStart")


@pytest.mark.parametrize("waves,constant_increments,metadata", [
    (1, False, False), (1, False, True), (1, True, True),
    (4, False, False), (4, False, True),
])
def test_tdm_k_offsets_use_each_descriptor_increment_and_full_width_add(waves, constant_increments, metadata):
    writer = _SKWriter()
    writer.states.a.useConstSgprGlobalReadIncs = constant_increments
    writer.states.b.useConstSgprGlobalReadIncs = constant_increments
    kernel = {"TileProcessingStrategy": "StreamK", "TDMFuse": 0,
              "NumWaves": waves, "enableTDMMetadata": metadata}
    tpa, tpb = _tensor_parameters()
    if waves == 1:
        method = kwa_module.KernelWriterAssembly.tdmApplyTileKOffset
        descriptors = [(tc, "GlobalReadIncs" + tc if constant_increments
                        else sgpr("GlobalReadIncs" + tc + "+0")) for tc in ("A", "B")]
    else:
        method = kwa_module.KernelWriterAssembly.tdmApplyTileKOffsetWaveSeparated
        descriptors = [("A", sgpr("tdmABIncs"))]
    if metadata:
        descriptors.append(("Metadata", sgpr("GlobalReadIncsMetadata")))
    instructions = list(method(writer, kernel, tpa, tpb).flatitems())
    assert len(instructions) == 4 * len(descriptors)
    for index, (tensor, increment) in enumerate(descriptors):
        high, low, add, carry = instructions[4 * index:4 * index + 4]
        assert [type(i) for i in (high, low, add, carry)] == [SMulHIU32, SMulI32, SAddU32, SAddCU32]
        assert list(high.getParams())[1:] == list(low.getParams())[1:] == [
            sgpr("StreamKLocalStart"), increment]
        address = "tdm" + tensor + "Group0"
        assert list(add.getParams()) == [sgpr(address + "+2"), sgpr(address + "+2"), low.getParams()[0]]
        assert list(carry.getParams()) == [sgpr(address + "+3"), sgpr(address + "+3"), high.getParams()[0]]


def _tdm_setup_increment_items(dp_only):
    writer = _SKWriter()
    tpa, tpb = _tensor_parameters(with_mx=True)
    # Keys so TDMFuse=2 actually resolves; the increment reads the grouping table.
    kernel = {
        "TileProcessingStrategy": "DataParallel" if dp_only else "StreamK",
        "TDMFuse": 2,
        "TDMInst": 3,
        "NumWaves": 4,
        "TDMSplit": False,
        "UseSubtileImpl": False,
        "enableTDMA": True,
        "enableTDMB": True,
        "ProblemType": {"MXBlockA": 32, "MXBlockB": 32},
    }
    return _module_items(
        kwa_module.KernelWriterAssembly.tdmSetupIncrementWaveSeparated(writer, kernel, tpa, tpb)
    )


@pytest.mark.parametrize("dp_only", [True, False])
def test_tdm_shared_set_increment_is_seeded_regardless_of_dp_only(dp_only):
    """TDMFuse=2 shares one descriptor; a wave matching no arm still needs A's increment in tdmABIncs."""
    items = _tdm_setup_increment_items(dp_only)
    writes = [i for i in items if "tdmABIncs" in str(getattr(i, "dst", ""))]
    assert writes, "tdmABIncs is never written"
    first = writes[0]
    srcs = [str(src) for src in getattr(first, "srcs", [])]
    assert any("GlobalReadIncsA" in src for src in srcs), srcs
    assert not any("tdmABIncs" in src for src in srcs), (
        "the first write to tdmABIncs reads it back, so a wave taking no arm "
        "advances the shared descriptor by whatever the register held: %s" % srcs)


def test_tdm_streamk_offset_applier_never_writes_the_shared_set_increment():
    writer = _SKWriter()
    tpa, tpb = _tensor_parameters()
    for dp_only in (0, 1):
        items = _module_items(
            kwa_module.KernelWriterAssembly.tdmApplyTileKOffsetWaveSeparated(
                writer, {"TileProcessingStrategy": "DataParallel" if dp_only else "StreamK"}, tpa, tpb
            )
        )
        assert not [i for i in items if "tdmABIncs" in str(getattr(i, "dst", ""))]


def test_tdm_apply_streamk_offset_subtile_noop_under_dp_only():
    writer = _SKWriter()
    tp = {"tensorChar": "A"}

    dp_mod = tdmApplyTileKOffsetSubtile(writer, {"TileProcessingStrategy": "DataParallel"}, tp)
    nodp_mod = tdmApplyTileKOffsetSubtile(writer, {"TileProcessingStrategy": "StreamK"}, tp)

    assert dp_mod.itemsSize() == 0
    assert _instruction_indices(_module_items(nodp_mod), SMulI32, src_contains="StreamKLocalStart")


def test_tdm_apply_streamk_tail_offset_derives_iterspertile_under_dp_only():
    writer = _SKWriter()
    tpa, tpb = _tensor_parameters()

    dp_items = _module_items(
        kwa_module.KernelWriterAssembly.tdmApplyTileTailOffsetWaveSeparated(
            writer, _sk_common_kernel(dp_only=True), tpa, tpb
        )
    )
    nodp_items = _module_items(
        kwa_module.KernelWriterAssembly.tdmApplyTileTailOffsetWaveSeparated(
            writer, _sk_common_kernel(dp_only=False), tpa, tpb
        )
    )

    # DP-only: tail index derived from ItersPerTile, never reads StreamKLocalEnd.
    assert not _instruction_indices(dp_items, SSubU32, src_contains="StreamKLocalEnd")
    assert _instruction_indices(dp_items, SSubU32, src_contains="ItersPerTile")
    # non-DP-only: tail index = StreamKLocalEnd - 1.
    assert _instruction_indices(nodp_items, SSubU32, src_contains="StreamKLocalEnd")


# ---------------------------------------------------------------------------
# 9. SizeMapping seam: canonical strategy round-trips from the solution state
#    (the host contract that keeps ContractionSolution.cpp in sync).
# ---------------------------------------------------------------------------
def _minimal_size_mapping_state():
    from test_streamk_force_dp_only import minimal_size_mapping_state

    state = minimal_size_mapping_state()
    state.pop("StreamK")
    return state


def test_size_mapping_data_parallel_round_trips():
    assert "tileProcessingStrategy" in SizeMapping.StateKeys

    state = _minimal_size_mapping_state()
    state["TileProcessingStrategy"] = "DataParallel"
    state["WorkAssignment"] = "StaticGrid"
    assert SizeMapping.FromOriginalState(state).tileProcessingStrategy == "DataParallel"

    state_off = _minimal_size_mapping_state()
    state_off["TileProcessingStrategy"] = "StreamK"
    state_off["WorkAssignment"] = "StaticGrid"
    assert SizeMapping.FromOriginalState(state_off).tileProcessingStrategy == "StreamK"


# ---------------------------------------------------------------------------
# 7 + 8 + 10. Real gfx1250 static kernel emit (CPU-only assembly text). Auto-skips
# when amdclang++ cannot target gfx1250 (via the gfx1250_iim fixture). Proves the
# dead workspace/flag SGPRs and the StreamK local-bound SGPRs are absent from the
# emitted assembly (SGPR defines, .kd signature metadata) under DP-only, and
# present under non-DP-only.
# ---------------------------------------------------------------------------
_DEAD_SGPR_SYMBOLS = ["AddressWS", "AddressFlags", "SrdWS", "StreamKLocalStart", "StreamKLocalEnd"]


def _static_gfx1250_params(gfx1250_iim, dp_only):
    """A minimal, valid F16 TN static gfx1250 solution config.

    Kept intentionally SGPR-light (no MX, PrefetchAcrossPersistent=0,
    PrefetchGL2=0) so the *non*-DP-only variant, which still defines
    AddressWS/AddressFlags/SrdWS/StreamKLocalStart/StreamKLocalEnd, fits under the
    gfx1250 SGPR budget and emits cleanly -- otherwise the non-DP baseline
    overflows (which is exactly the pressure the DP-only reduction relieves)."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx1250")
    mi = [16, 16, 32, 1, 1, 2, 2, 2, 2]
    problem_type = {
        "OperationType": "GEMM",
        "DataType": "H",
        "DestDataType": "H",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "StridedBatched": True,
    }
    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1],
        "WavefrontSize": 32,
        "DepthU": 64,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 0,
        "StaggerU": 0,
        "GlobalSplitU": 0,
        "InnerUnroll": 1,
        "TransposeLDS": -1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1,
        "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0,
        "VectorWidthA": -1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1,
        "GlobalReadVectorWidthB": -1,
        "LocalReadVectorWidth": -1,
        "SourceSwap": False,
        "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "TileProcessingStrategy": "DataParallel" if dp_only else "StreamK",
        "WorkAssignment": "StaticGrid",
        "PrefetchAcrossPersistent": 0,
        "PrefetchGL2": 0,
        "UseSubtileImpl": False,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False,
        "WorkGroupMapping": 1,
        "ClusterLocalRead": 0,
    }
    params.update(
        matrixInstructionToMIParameters(
            mi, isa, params["WavefrontSize"], problem_type, params["WorkGroup"], gfx1250_iim
        )
    )
    return params


def _emit_static_kernel_asm(gfx1250_iim, assembler, capsys, dp_only):
    import shutil

    import rocisa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        processKernelSource,
    )

    params = _static_gfx1250_params(gfx1250_iim, dp_only)
    sol = Solution(params, False, True, False, assembler, gfx1250_iim)
    capsys.readouterr()
    assert sol.get("Valid") is True, "base static gfx1250 solution must derive cleanly"

    kernels = generateKernelObjectsFromSolutions([sol])
    assert kernels, "solution produced no kernels"
    kernel = kernels[0]

    isa = tuple(kernel["ISA"])
    asmpath = shutil.which("amdclang++") or "/usr/bin/amdclang++"
    ri = rocisa.rocIsa.getInstance()
    ri.init(isa, asmpath)
    ri.setKernel(isa, kernel["WavefrontSize"])

    kwa = KernelWriterAssembly(assembler, DebugConfig())
    kernel["BaseName"] = getKernelFileBase(False, kernel)
    res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
    src = res.src
    if isinstance(src, (bytes, bytearray)):
        src = src.decode(errors="replace")
    assert res.err == 0, "kernel emit returned nonzero err=%s" % res.err
    return src


def test_dp_only_kernel_asm_omits_workspace_and_local_sgpr_symbols(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    src = _emit_static_kernel_asm(gfx1250_iim, assembler, capsys, dp_only=True)
    for symbol in _DEAD_SGPR_SYMBOLS:
        assert symbol not in src, "DP-only asm unexpectedly references %s" % symbol


def test_non_dp_only_kernel_asm_retains_workspace_and_local_sgpr_symbols(
    _gp_gfx1250, gfx1250_iim, assembler, capsys
):
    src = _emit_static_kernel_asm(gfx1250_iim, assembler, capsys, dp_only=False)
    for symbol in _DEAD_SGPR_SYMBOLS:
        assert symbol in src, "non-DP-only asm unexpectedly missing %s" % symbol


# ---------------------------------------------------------------------------
# 10. peekTileBatch with an M-tile: which A the tile at NextTile needs -- its
#     batch and its M-tile -- with none of the side effects that would make it
#     unsafe where ReuseAcrossPersistent needs it.
# ---------------------------------------------------------------------------
def test_rap_tile_a_identity_reads_the_pending_tile_without_claiming_it(monkeypatch):
    """RAP asks for this before it knows whether it will run the tile here.

    The reuse copy can only serve tiles whose A is the one its resident
    registers were filled from, so it opens by comparing the pending tile's A
    identity against that one and branching to the fill copy when they differ.
    The comparison therefore runs at a point that may still jump away, and the
    two emitters that already compute this identity cannot: ``skTileIndex``
    resets the local-read offsets and ``skIndexToWG`` claims WorkGroup0/1/2 for
    the tile.

    So peekTileBatch repeats their arithmetic and writes only its destinations.
    A later edit that reaches for skIndexToWG instead would leave WorkGroup* set
    for a tile the fill copy then re-derives, which no build failure would catch.
    """
    writer = _SKWriter()
    kernel = _sk_common_kernel(dp_only=True)
    kernel.update({
        "WavefrontSize": 32,
        "WorkGroupMappingXCC": 1,
        "ClusterDim": [1, 1],
    })

    monkeypatch.setattr(kw_module.Component.TileProcessingStrategy, "find", lambda writer: _processing())
    rendered = str(
        StaticGrid().peekTileBatch(writer, kernel, "RAPResidentBatch", "RAPResidentMTile")
    )

    # NextTile names pending work; activation advances it only when claimed.
    assert "s[sgprNextTile]" in rendered
    # Tiles per batch, the divisor that turns a tile index into a batch.
    assert "s[sgprNumWorkGroups0], s[sgprNumWorkGroups1]" in rendered
    assert "s[sgprRAPResidentBatch]" in rendered
    # A is indexed by M as well, so the M-tile has to come out of the same walk.
    # Without it the guard would pass a tile that shares the batch but needs a
    # different A -- which is every extra M-tile M > MacroTile0 introduces.
    assert "s[sgprRAPResidentMTile]" in rendered
    assert "s[sgprNumWorkGroups0]" in rendered
    # A reads the M-tile DefaultWGM gives the tile, so the peek remaps it too
    # (test_ReuseAcrossPersistent checks the values).
    assert "s[sgprWGM]" in rendered

    for claimed in ("sgprWorkGroup0", "sgprWorkGroup1", "sgprWorkGroup2"):
        assert claimed not in rendered, (
            "peekTileBatch claimed %s for a tile it may hand back to the fill copy"
            % claimed
        )
