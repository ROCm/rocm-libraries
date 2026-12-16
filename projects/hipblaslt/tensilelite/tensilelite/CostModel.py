################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
################################################################################

"""Capability cost model (decoupling-doc cat4-cost / migration workstream W5).

Centralizes the "how many instructions does this op need on this arch" decisions
that ``KernelWriter._makeSubIterSchedule`` previously computed inline via scattered
``if archCaps[...] / if asmCaps[...]`` branches. The writer now queries the cost
model instead of branching on capabilities itself.

The pack-count path is exercised by ``ScheduleIterAlg`` 2/3, and must agree
with the converts that ``LocalRead`` expands before scheduling. The default
gfx1250 schedule bypasses these counts, so the cost model is also tested
directly. ``issueLatency`` cost is deferred to W6 (version->trait).
"""

from dataclasses import dataclass


@dataclass
class PackInstCounts:
    """Number of pack instructions to interleave per sub-iteration, per operand.

    ``m`` may be fractional (e.g. 1.5) exactly as the legacy writer produced it;
    callers apply ``ceil`` where they consume it.
    """
    A: int = 0
    B: int = 0
    mxsA: int = 0
    mxsB: int = 0
    m: float = 0


class CostModel:
    """Arch-capability cost queries for the scheduler."""

    @staticmethod
    def _instPerRegPack(kernel, asmCaps, archCaps):
        # BF16 / FP16: each packCode is one 32-bit reg -> 1 packing inst (half-to-single).
        # INT8      : each packCode is one 32-bit reg -> 3 packing insts (byte-to-half x2 + half-to-single).
        if archCaps["HasEccHalf"] or not asmCaps["HasWMMA_V1"]:
            regA = 1 / kernel["ProblemType"]["MacDataTypeA"].numRegisters() - 1
            regB = 1 / kernel["ProblemType"]["MacDataTypeB"].numRegisters() - 1
            regMX = 4 - 1
        else:
            regA = 1 if (kernel["ProblemType"]["MacDataTypeA"].numRegisters() == 0.25) else 0
            regB = 1 if (kernel["ProblemType"]["MacDataTypeB"].numRegisters() == 0.25) else 0
            regMX = 1
        return regA, regB, regMX

    @staticmethod
    def _packABBase(kernel, regA, regB):
        a = 0 if kernel["UnrollMajorLDSA"] else \
            int(kernel["MIInputPerThreadA"] * kernel["ProblemType"]["MacDataTypeA"].numRegisters() * regA)
        b = 0 if kernel["UnrollMajorLDSB"] else \
            int(kernel["MIInputPerThreadB"] * kernel["ProblemType"]["MacDataTypeB"].numRegisters() * regB)
        return a, b

    @staticmethod
    def _fp8ConvertAfterDSCount(unrollMajorLDS, lrvwTile, numReadsIterCoalesced,
                                iteration, asmCaps, base):
        # Match the scalar vs packed composites expanded by LocalRead.
        hasPacked = asmCaps["HasCvtScalePkFP8toF16"] or asmCaps["HasCvtPkFP8toF16"]
        if unrollMajorLDS:
            if hasPacked:
                return 2 * numReadsIterCoalesced if (iteration % numReadsIterCoalesced == 0) else 0
            return 6 * numReadsIterCoalesced if (iteration % numReadsIterCoalesced == 0) else 0
        if lrvwTile == 1:
            hasScalar = asmCaps["Hascvtf16_fp8_sf32"] or asmCaps["HasCvtFP8toF16"]
            return 4 if hasScalar else 8
        if lrvwTile == 2:
            return 8 if hasPacked else 16
        if lrvwTile == 4:
            return 20 if hasPacked else 36
        if lrvwTile == 8:
            return 44 if hasPacked else 76
        return base

    @staticmethod
    def _metadataPackCount(kernel, lrvwTileMetadata):
        m = 0
        if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"] \
                and not kernel["UnrollMajorLDSMetadata"]:
            m = 1
            if lrvwTileMetadata > 1:
                if kernel["MIInputPerThreadMetadata"] == 1:
                    m = 1.5
                elif kernel["MIInputPerThreadMetadata"] == 4:
                    m = 3
                elif kernel["MIInputPerThreadMetadata"] == 8:
                    m = 6
            elif kernel["MIInputPerThreadMetadata"] == 4:
                # ds_load_tr_b64_b8 delivers the metadata already transposed, so there is no
                # software pack to schedule, and widerLDSTrMetadata emits none either: the odd
                # iteration's MFMA reads the even iteration's high VGPR in place.
                if not kernel.get("enableLDSTrMetadata", False):
                    m = 3
                elif kernel.get("widerLDSTrMetadata", 0):
                    m = 0
            elif kernel["MIInputPerThreadMetadata"] == 8 and not kernel.get("enableLDSTrMetadata", False):
                m = 6
        return m

    @staticmethod
    def packInstructionsPerIter(kernel, asmCaps, archCaps, *, iteration,
                                lrvwTileA, lrvwTileB,
                                numReadsIterCoalescedA, numReadsIterCoalescedB,
                                lrvwTileMetadata,
                                applyConvertAfterDS, computeMXMeta):
        """Pack-instruction counts for one sub-iteration.

        ``applyConvertAfterDS`` / ``computeMXMeta`` mirror the two legacy call
        sites: ScheduleIterAlg 2 computes only the base A/B counts (both False),
        ScheduleIterAlg 3 adds the fp8 ConvertAfterDS ladder, MX-scale and sparse
        metadata counts (both True).
        """
        regA, regB, regMX = CostModel._instPerRegPack(kernel, asmCaps, archCaps)
        counts = PackInstCounts()

        if computeMXMeta:
            mxUnitA = kernel["MatrixInstK"] // kernel["ProblemType"]["MXBlockA"] if kernel["ProblemType"]["MXBlockA"] else 0
            mxUnitB = kernel["MatrixInstK"] // kernel["ProblemType"]["MXBlockB"] if kernel["ProblemType"]["MXBlockB"] else 0
            # MXBlock=MI_K splat v_perm is JIT'd next to the WMMA in mfmaIter, so it
            # is not a pack item for SIA3. 1D: packed last-used. 2D: in-place first-use.
            if kernel["ProblemType"]["MXBlockA"] and mxUnitA == 1:
                counts.mxsA = 0
            elif kernel["ProblemType"]["MXBlockA"] and (not kernel["UnrollMajorLDSMXSA"]):
                counts.mxsA = int(kernel["MIInputPerThreadMXSA"] * kernel["ProblemType"]["DataTypeMXSA"].numRegisters() * regMX)
            if kernel["ProblemType"]["MXBlockB"] and mxUnitB == 1:
                counts.mxsB = 0
            elif kernel["ProblemType"]["MXBlockB"] and (not kernel["UnrollMajorLDSMXSB"]):
                counts.mxsB = int(kernel["MIInputPerThreadMXSB"] * kernel["ProblemType"]["DataTypeMXSB"].numRegisters() * regMX)

        counts.A, counts.B = CostModel._packABBase(kernel, regA, regB)

        if applyConvertAfterDS and kernel["ConvertAfterDS"]:
            if kernel["ProblemType"]["DataTypeA"].isAnyFloat8():
                counts.A = CostModel._fp8ConvertAfterDSCount(
                    kernel["UnrollMajorLDSA"], lrvwTileA, numReadsIterCoalescedA,
                    iteration, asmCaps, counts.A)
            if kernel["ProblemType"]["DataTypeB"].isAnyFloat8():
                counts.B = CostModel._fp8ConvertAfterDSCount(
                    kernel["UnrollMajorLDSB"], lrvwTileB, numReadsIterCoalescedB,
                    iteration, asmCaps, counts.B)

        if computeMXMeta:
            counts.m = CostModel._metadataPackCount(kernel, lrvwTileMetadata)

        return counts
