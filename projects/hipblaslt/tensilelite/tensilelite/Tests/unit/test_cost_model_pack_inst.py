# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Equivalence coverage for the W5-S1 capability cost model.

``CostModel.packInstructionsPerIter`` consolidates the ``instPerPack`` arithmetic
that used to live inline in
``KernelWriter._makeSubIterSchedule`` (ScheduleIterAlg 2 = base A/B only;
ScheduleIterAlg 3 = base + fp8 ConvertAfterDS ladder + MX-scale + sparse
metadata).

That pack-count path is only exercised by ScheduleIterAlg 2/3 (CDNA heavy
interleave); gfx1250 runs ScheduleIterAlg 0 and never reaches it, so a gfx1250
A/B diff cannot validate this refactor. Instead this test re-implements the
legacy inline formulas independently (``_oracle_base`` / ``_oracle_full``) and
asserts the cost model reproduces them across a capability / dtype / lrvwTile /
MX / sparse grid, plus a handful of hand-computed golden values to break any
correlated transcription error between oracle and cost model. Separate tests
exercise the scalar and packed capability split added after the consolidation.
"""

import itertools
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tensilelite.CostModel import CostModel  # noqa: E402


class _DT:
    """Minimal DataType stand-in exposing only what the cost model reads."""

    def __init__(self, num_registers, is_fp8=False):
        self._n = num_registers
        self._fp8 = is_fp8

    def numRegisters(self):
        return self._n

    def isAnyFloat8(self):
        return self._fp8


def _mk_kernel(*, macA, macB, umldsA, umldsB, miptA, miptB,
               convertAfterDS=False, dtA=None, dtB=None,
               mxBlockA=0, mxBlockB=0, matrixInstK=128,
               umldsMXSA=False, umldsMXSB=False, miptMXSA=4, miptMXSB=4,
               dtMXSA=None, dtMXSB=None,
               sparse=False, dtvSparse=False, umldsMeta=False, miptMeta=4):
    dtA = dtA if dtA is not None else macA
    dtB = dtB if dtB is not None else macB
    dtMXSA = dtMXSA if dtMXSA is not None else _DT(0.25)
    dtMXSB = dtMXSB if dtMXSB is not None else _DT(0.25)
    return {
        "ProblemType": {
            "MacDataTypeA": macA, "MacDataTypeB": macB,
            "DataTypeA": dtA, "DataTypeB": dtB,
            "MXBlockA": mxBlockA, "MXBlockB": mxBlockB,
            "DataTypeMXSA": dtMXSA, "DataTypeMXSB": dtMXSB,
            "Sparse": sparse,
        },
        "UnrollMajorLDSA": umldsA, "UnrollMajorLDSB": umldsB,
        "MIInputPerThreadA": miptA, "MIInputPerThreadB": miptB,
        "ConvertAfterDS": convertAfterDS,
        "MatrixInstK": matrixInstK,
        "UnrollMajorLDSMXSA": umldsMXSA, "UnrollMajorLDSMXSB": umldsMXSB,
        "MIInputPerThreadMXSA": miptMXSA, "MIInputPerThreadMXSB": miptMXSB,
        "DirectToVgprSparseMetadata": dtvSparse,
        "UnrollMajorLDSMetadata": umldsMeta,
        "MIInputPerThreadMetadata": miptMeta,
    }


# ---------------------------------------------------------------------------
# Independent oracles -- transcribed directly from the pre-W5 inline code.
# ---------------------------------------------------------------------------

def _oracle_regpack(kernel, asmCaps, archCaps):
    pt = kernel["ProblemType"]
    if archCaps["HasEccHalf"] or not asmCaps["HasWMMA_V1"]:
        rA = 1 / pt["MacDataTypeA"].numRegisters() - 1
        rB = 1 / pt["MacDataTypeB"].numRegisters() - 1
        rMX = 4 - 1
    else:
        rA = 1 if (pt["MacDataTypeA"].numRegisters() == 0.25) else 0
        rB = 1 if (pt["MacDataTypeB"].numRegisters() == 0.25) else 0
        rMX = 1
    return rA, rB, rMX


def _oracle_base(kernel, asmCaps, archCaps):
    pt = kernel["ProblemType"]
    rA, rB, _ = _oracle_regpack(kernel, asmCaps, archCaps)
    a = 0 if kernel["UnrollMajorLDSA"] else int(kernel["MIInputPerThreadA"] * pt["MacDataTypeA"].numRegisters() * rA)
    b = 0 if kernel["UnrollMajorLDSB"] else int(kernel["MIInputPerThreadB"] * pt["MacDataTypeB"].numRegisters() * rB)
    return a, b


def _oracle_full(kernel, asmCaps, archCaps, iteration, lrvwA, lrvwB, nrcA, nrcB, lrvwM):
    pt = kernel["ProblemType"]
    rA, rB, rMX = _oracle_regpack(kernel, asmCaps, archCaps)

    mxsA = 0
    mxsB = 0
    mxUnitA = kernel["MatrixInstK"] // pt["MXBlockA"] if pt["MXBlockA"] else 0
    mxUnitB = kernel["MatrixInstK"] // pt["MXBlockB"] if pt["MXBlockB"] else 0
    if pt["MXBlockA"] and mxUnitA == 1:
        mxsA = 0
    elif pt["MXBlockA"] and (not kernel["UnrollMajorLDSMXSA"]):
        mxsA = int(kernel["MIInputPerThreadMXSA"] * pt["DataTypeMXSA"].numRegisters() * rMX)
    if pt["MXBlockB"] and mxUnitB == 1:
        mxsB = 0
    elif pt["MXBlockB"] and (not kernel["UnrollMajorLDSMXSB"]):
        mxsB = int(kernel["MIInputPerThreadMXSB"] * pt["DataTypeMXSB"].numRegisters() * rMX)

    a = 0 if kernel["UnrollMajorLDSA"] else int(kernel["MIInputPerThreadA"] * pt["MacDataTypeA"].numRegisters() * rA)
    b = 0 if kernel["UnrollMajorLDSB"] else int(kernel["MIInputPerThreadB"] * pt["MacDataTypeB"].numRegisters() * rB)

    hasCvt = asmCaps["Hascvtf16_fp8_sf32"]
    if kernel["ConvertAfterDS"]:
        if pt["DataTypeA"].isAnyFloat8():
            if kernel["UnrollMajorLDSA"]:
                if hasCvt:
                    a = 2 * nrcA if (iteration % nrcA == 0) else 0
                else:
                    a = 6 * nrcA if (iteration % nrcA == 0) else 0
            elif lrvwA == 1:
                a = 4 if hasCvt else 8
            elif lrvwA == 2:
                a = 8 if hasCvt else 16
            elif lrvwA == 4:
                a = 20 if hasCvt else 36
            elif lrvwA == 8:
                a = 44 if hasCvt else 76
        if pt["DataTypeB"].isAnyFloat8():
            if kernel["UnrollMajorLDSB"]:
                if hasCvt:
                    b = 2 * nrcB if (iteration % nrcB == 0) else 0
                else:
                    b = 6 * nrcB if (iteration % nrcB == 0) else 0
            elif lrvwB == 1:
                b = 4 if hasCvt else 8
            elif lrvwB == 2:
                b = 8 if hasCvt else 16
            elif lrvwB == 4:
                b = 20 if hasCvt else 36
            elif lrvwB == 8:
                b = 44 if hasCvt else 76

    m = 0
    if pt["Sparse"] and not kernel["DirectToVgprSparseMetadata"] and not kernel["UnrollMajorLDSMetadata"]:
        m = 1
        if lrvwM > 1:
            if kernel["MIInputPerThreadMetadata"] == 1:
                m = 1.5
            elif kernel["MIInputPerThreadMetadata"] == 4:
                m = 3
            elif kernel["MIInputPerThreadMetadata"] == 8:
                m = 6
        elif kernel["MIInputPerThreadMetadata"] == 4:
            m = 3
        elif kernel["MIInputPerThreadMetadata"] == 8:
            m = 6
    return a, b, mxsA, mxsB, m


# ---------------------------------------------------------------------------
# dtypes: int8/fp8 = 0.25 reg, bf16/fp16 = 0.5 reg, f32 = 1.0 reg.
# ---------------------------------------------------------------------------
_DT_INT8 = _DT(0.25)
_DT_FP8 = _DT(0.25, is_fp8=True)
_DT_HALF = _DT(0.5)
_DT_F32 = _DT(1.0)

_ARCH_GRID = list(itertools.product([True, False], [True, False]))  # (HasEccHalf, HasWMMA_V1)
_HASCVT_GRID = [True, False]


def _caps(hasEcc, hasWmmaV1, hasCvt):
    return ({
        "HasWMMA_V1": hasWmmaV1,
        "Hascvtf16_fp8_sf32": hasCvt,
        "HasCvtFP8toF16": False,
        "HasCvtScalePkFP8toF16": hasCvt,
        "HasCvtPkFP8toF16": False,
    }, {"HasEccHalf": hasEcc})


@pytest.mark.parametrize("hasEcc,hasWmmaV1", _ARCH_GRID)
@pytest.mark.parametrize("macA", [_DT_INT8, _DT_HALF, _DT_F32])
@pytest.mark.parametrize("macB", [_DT_INT8, _DT_HALF, _DT_F32])
@pytest.mark.parametrize("umldsA,umldsB", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("miptA,miptB", [(4, 4), (8, 16), (16, 8)])
def test_base_matches_oracle(hasEcc, hasWmmaV1, macA, macB, umldsA, umldsB, miptA, miptB):
    """ScheduleIterAlg 2 path: base A/B, no fp8 ladder / MX / metadata."""
    asmCaps, archCaps = _caps(hasEcc, hasWmmaV1, hasCvt=True)
    kernel = _mk_kernel(macA=macA, macB=macB, umldsA=umldsA, umldsB=umldsB,
                        miptA=miptA, miptB=miptB)
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0,
        lrvwTileA=1, lrvwTileB=1, numReadsIterCoalescedA=1, numReadsIterCoalescedB=1,
        lrvwTileMetadata=1, applyConvertAfterDS=False, computeMXMeta=False)
    expA, expB = _oracle_base(kernel, asmCaps, archCaps)
    assert (got.A, got.B) == (expA, expB)
    assert (got.mxsA, got.mxsB, got.m) == (0, 0, 0)


@pytest.mark.parametrize("hasEcc,hasWmmaV1", _ARCH_GRID)
@pytest.mark.parametrize("hasCvt", _HASCVT_GRID)
@pytest.mark.parametrize("convertAfterDS", [True, False])
@pytest.mark.parametrize("fp8A,fp8B", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("umldsA,umldsB", [(False, False), (True, True)])
@pytest.mark.parametrize("lrvwA", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("iteration,nrc", [(0, 1), (0, 2), (1, 2), (2, 3)])
def test_full_fp8_ladder_matches_oracle(hasEcc, hasWmmaV1, hasCvt, convertAfterDS,
                                        fp8A, fp8B, umldsA, umldsB, lrvwA, iteration, nrc):
    """ScheduleIterAlg 3 path: fp8 ConvertAfterDS ladder (+ base), no MX / sparse."""
    asmCaps, archCaps = _caps(hasEcc, hasWmmaV1, hasCvt)
    macA = _DT_FP8 if fp8A else _DT_HALF
    macB = _DT_FP8 if fp8B else _DT_HALF
    kernel = _mk_kernel(macA=macA, macB=macB, umldsA=umldsA, umldsB=umldsB,
                        miptA=8, miptB=8, convertAfterDS=convertAfterDS,
                        dtA=macA, dtB=macB)
    lrvwB = lrvwA
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=iteration,
        lrvwTileA=lrvwA, lrvwTileB=lrvwB,
        numReadsIterCoalescedA=nrc, numReadsIterCoalescedB=nrc,
        lrvwTileMetadata=1, applyConvertAfterDS=True, computeMXMeta=True)
    expA, expB, expMXSA, expMXSB, expM = _oracle_full(
        kernel, asmCaps, archCaps, iteration, lrvwA, lrvwB, nrc, nrc, 1)
    assert (got.A, got.B, got.mxsA, got.mxsB, got.m) == (expA, expB, expMXSA, expMXSB, expM)


@pytest.mark.parametrize("hasEcc,hasWmmaV1", _ARCH_GRID)
@pytest.mark.parametrize("mxBlockA", [0, 32, 128])
@pytest.mark.parametrize("mxBlockB", [0, 32, 128])
@pytest.mark.parametrize("umldsMXSA,umldsMXSB", [(False, False), (True, True)])
@pytest.mark.parametrize("miptMXSA,miptMXSB", [(4, 4), (8, 16)])
def test_full_mx_scale_matches_oracle(hasEcc, hasWmmaV1, mxBlockA, mxBlockB,
                                      umldsMXSA, umldsMXSB, miptMXSA, miptMXSB):
    asmCaps, archCaps = _caps(hasEcc, hasWmmaV1, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_FP8, macB=_DT_FP8, umldsA=False, umldsB=False,
                        miptA=8, miptB=8, mxBlockA=mxBlockA, mxBlockB=mxBlockB,
                        matrixInstK=128, umldsMXSA=umldsMXSA, umldsMXSB=umldsMXSB,
                        miptMXSA=miptMXSA, miptMXSB=miptMXSB)
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0,
        lrvwTileA=4, lrvwTileB=4, numReadsIterCoalescedA=1, numReadsIterCoalescedB=1,
        lrvwTileMetadata=1, applyConvertAfterDS=True, computeMXMeta=True)
    expA, expB, expMXSA, expMXSB, expM = _oracle_full(
        kernel, asmCaps, archCaps, 0, 4, 4, 1, 1, 1)
    assert (got.mxsA, got.mxsB) == (expMXSA, expMXSB)
    assert (got.A, got.B, got.m) == (expA, expB, expM)


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("dtvSparse,umldsMeta", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("lrvwM", [1, 2])
@pytest.mark.parametrize("miptMeta", [1, 4, 8])
def test_full_metadata_matches_oracle(sparse, dtvSparse, umldsMeta, lrvwM, miptMeta):
    asmCaps, archCaps = _caps(True, True, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_HALF, macB=_DT_HALF, umldsA=False, umldsB=False,
                        miptA=4, miptB=4, sparse=sparse, dtvSparse=dtvSparse,
                        umldsMeta=umldsMeta, miptMeta=miptMeta)
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0,
        lrvwTileA=1, lrvwTileB=1, numReadsIterCoalescedA=1, numReadsIterCoalescedB=1,
        lrvwTileMetadata=lrvwM, applyConvertAfterDS=True, computeMXMeta=True)
    _, _, _, _, expM = _oracle_full(kernel, asmCaps, archCaps, 0, 1, 1, 1, 1, lrvwM)
    assert got.m == expM


@pytest.mark.parametrize("lrvwM", [1, 2])
@pytest.mark.parametrize("miptMeta,ldsTr,wider,expM", [
    # Without ds_load_tr the software pack stays.
    (4, False, 0, 3), (8, False, 0, 6),
    # ds_load_tr_b64_b8 returns the metadata already transposed: one move, no unpack.
    (4, True, 0, 1), (8, True, 0, 1),
    # widerLDSTrMetadata: the odd iteration reads the even one's high VGPR in place.
    (4, True, 1, 0),
])
def test_metadata_lds_transpose(lrvwM, miptMeta, ldsTr, wider, expM):
    asmCaps, archCaps = _caps(True, True, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_HALF, macB=_DT_HALF, umldsA=False, umldsB=False,
                        miptA=4, miptB=4, sparse=True, miptMeta=miptMeta)
    kernel["enableLDSTrMetadata"] = ldsTr
    kernel["widerLDSTrMetadata"] = wider
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0,
        lrvwTileA=1, lrvwTileB=1, numReadsIterCoalescedA=1, numReadsIterCoalescedB=1,
        lrvwTileMetadata=lrvwM, applyConvertAfterDS=True, computeMXMeta=True)
    # lrvwTileMetadata > 1 never takes the ds_load_tr path, so it keeps the legacy ladder.
    if lrvwM > 1:
        expM = {4: 3, 8: 6}[miptMeta]
    assert got.m == expM


# ---------------------------------------------------------------------------
# Hand-computed golden values (independent of the oracle) to catch a shared
# transcription error between oracle and cost model.
# ---------------------------------------------------------------------------

def test_golden_bf16_base():
    # HasEccHalf: regPack = 1/0.5 - 1 = 1 ; base = int(MIInput * 0.5 * 1).
    asmCaps, archCaps = _caps(hasEcc=True, hasWmmaV1=True, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_HALF, macB=_DT_HALF, umldsA=False, umldsB=False,
                        miptA=8, miptB=4)
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0, lrvwTileA=1, lrvwTileB=1,
        numReadsIterCoalescedA=1, numReadsIterCoalescedB=1, lrvwTileMetadata=1,
        applyConvertAfterDS=False, computeMXMeta=False)
    assert (got.A, got.B) == (4, 2)  # int(8*0.5*1)=4, int(4*0.5*1)=2


def test_golden_int8_no_ecc():
    # not HasEccHalf and HasWMMA_V1: int8 (0.25) -> regPack=1 ; base=int(MIInput*0.25*1).
    asmCaps, archCaps = _caps(hasEcc=False, hasWmmaV1=True, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_INT8, macB=_DT_HALF, umldsA=False, umldsB=False,
                        miptA=16, miptB=8)
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0, lrvwTileA=1, lrvwTileB=1,
        numReadsIterCoalescedA=1, numReadsIterCoalescedB=1, lrvwTileMetadata=1,
        applyConvertAfterDS=False, computeMXMeta=False)
    # A: int(16*0.25*1)=4 ; B: half with regPack=0 -> 0.
    assert (got.A, got.B) == (4, 0)


def test_golden_fp8_ladder_values():
    asmCaps, archCaps = _caps(hasEcc=True, hasWmmaV1=True, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_FP8, macB=_DT_FP8, umldsA=False, umldsB=False,
                        miptA=8, miptB=8, convertAfterDS=True, dtA=_DT_FP8, dtB=_DT_FP8)
    # lrvwTile=4, Hascvt=True -> 20 ; lrvwTile=8 -> 44.
    g4 = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0, lrvwTileA=4, lrvwTileB=8,
        numReadsIterCoalescedA=1, numReadsIterCoalescedB=1, lrvwTileMetadata=1,
        applyConvertAfterDS=True, computeMXMeta=True)
    assert (g4.A, g4.B) == (20, 44)
    # Hascvt=False -> 36 / 76.
    asmCaps2, archCaps2 = _caps(hasEcc=True, hasWmmaV1=True, hasCvt=False)
    g2 = CostModel.packInstructionsPerIter(
        kernel, asmCaps2, archCaps2, iteration=0, lrvwTileA=4, lrvwTileB=8,
        numReadsIterCoalescedA=1, numReadsIterCoalescedB=1, lrvwTileMetadata=1,
        applyConvertAfterDS=True, computeMXMeta=True)
    assert (g2.A, g2.B) == (36, 76)


@pytest.mark.parametrize("cap,expected", [
    ("Hascvtf16_fp8_sf32", (4, 16, 36, 76, 12)),
    ("HasCvtFP8toF16", (4, 16, 36, 76, 12)),
    ("HasCvtScalePkFP8toF16", (8, 8, 20, 44, 4)),
    ("HasCvtPkFP8toF16", (8, 8, 20, 44, 4)),
])
def test_fp8_convert_counts_use_only_the_caps_for_each_shape(cap, expected):
    asmCaps, archCaps = _caps(hasEcc=True, hasWmmaV1=True, hasCvt=False)
    asmCaps[cap] = True
    kernel = _mk_kernel(macA=_DT_FP8, macB=_DT_FP8, umldsA=False, umldsB=True,
                        miptA=8, miptB=8, convertAfterDS=True, dtA=_DT_FP8, dtB=_DT_FP8)
    counts = [CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0,
        lrvwTileA=tile, lrvwTileB=1, numReadsIterCoalescedA=1, numReadsIterCoalescedB=2,
        lrvwTileMetadata=1, applyConvertAfterDS=True, computeMXMeta=True)
        for tile in (1, 2, 4, 8)]
    assert tuple(c.A for c in counts) == expected[:4]
    assert all(c.B == expected[4] for c in counts)


def test_golden_sia2_ignores_convert_after_ds():
    # ScheduleIterAlg 2 never applied the fp8 ladder even when ConvertAfterDS set.
    asmCaps, archCaps = _caps(hasEcc=True, hasWmmaV1=True, hasCvt=True)
    kernel = _mk_kernel(macA=_DT_FP8, macB=_DT_FP8, umldsA=False, umldsB=False,
                        miptA=8, miptB=8, convertAfterDS=True, dtA=_DT_FP8, dtB=_DT_FP8)
    got = CostModel.packInstructionsPerIter(
        kernel, asmCaps, archCaps, iteration=0, lrvwTileA=4, lrvwTileB=4,
        numReadsIterCoalescedA=1, numReadsIterCoalescedB=1, lrvwTileMetadata=1,
        applyConvertAfterDS=False, computeMXMeta=False)
    # base: HasEccHalf -> regPack=1/0.25-1=3 ; int(8*0.25*3)=6, not the ladder's 20.
    assert (got.A, got.B) == (6, 6)
