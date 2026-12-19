# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cluster (multicast) TDM load component.

Owns the multicast ("cluster load") mask machinery: mask value compute, the
``MulticastMask*`` SGPR declare/undeclare, the combined-vs-split topology
decision, and the per-load-site descriptor attach. Each method receives the
SGPR operands the caller already holds rather than re-allocating them.
Capability-selected (``HasTDM`` + ``TDMInst == 3``), like ``TensorDataMoverLoad``.
"""

from ..Component import ClusterLoad
from ..Common import clusterEnabled, persistentSpatialCluster, \
    persistentMulticast, clusterRuntime, clusterRuntimeShapes
from .TDMFuse import tdmMemberIsLive, tdmWavePartition
from typing import Mapping
from rocisa.code import Module, Label
from rocisa.container import sgpr
from rocisa.instruction import SLShiftLeftB32, SMulI32, SBitcmp1B32, SCBranchSCC1, SBranch, \
    SMovB32, SAndB32, SOrB32, SAddU32, SBfeU32, SBfmB32, SFf1B32, SCmpLtU32, SCSelectB32


class ClusterLoadTDM(ClusterLoad):
    asmCaps = {"HasTDM": True}
    kernel  = {"TDMInst": 3}

    def __call__(self, writer: "KernelWriterAssembly", kernel: Mapping):
        # Abstract-satisfying no-op, mirrors TensorDataMoverLoad.__call__.
        pass

    # -- topology decision ---------------------------------------------------

    def usesCombinedMask(self, kernel: Mapping) -> bool:
        """True when the single-parity combined ``MulticastMask`` applies.

        Subtile and persistent cluster multicast both need the split A/B masks
        (subtile issues A and B on every wave; the persistent cluster broadcasts A
        and B along different cluster axes), so the combined parity mask applies
        only to the wave-separated dense case whose TDMFuse grouping keeps each
        wave on one cluster axis.
        """
        if persistentSpatialCluster(kernel):
            return False
        tdmA: bool = kernel["enableTDMA"]
        tdmB: bool = kernel["enableTDMB"]
        if not (tdmA and tdmB and kernel["NumWaves"] > 1 and not kernel.get("UseSubtileImpl")):
            return False
        return self.waveParityMatchesMaskAxis(kernel)

    @staticmethod
    def waveParityMatchesMaskAxis(kernel: Mapping) -> bool:
        """The combined mask is maskA on even waves and maskB on odd ones, and
        each MX scale multicasts along its data tensor's axis."""
        for tc in ("A", "B", "MXSA", "MXSB"):
            if not tdmMemberIsLive(kernel, tc):
                continue
            _, waves = tdmWavePartition(kernel, tc)
            onOddWaves = tc.endswith("B")
            if any((w % 2 == 1) != onOddWaves for w in waves):
                return False
        return True

    def maskSgprName(self, kernel: Mapping, tc: str, *, subtile: bool = False,
                     waveSeparated: bool = False) -> str:
        """Resolve the multicast-mask SGPR name.

        Wave-separated (non-subtile) uses the combined ``"MulticastMask"`` when
        ``usesCombinedMask`` holds; everything else uses the split
        ``f"MulticastMask{tc}"`` (any ``MXS`` prefix stripped) so B never resolves
        to the never-declared combined SGPR.
        """
        if waveSeparated and not subtile and self.usesCombinedMask(kernel):
            return "MulticastMask"
        return f"MulticastMask{tc.removeprefix('MXS')}"

    # -- SGPR declare / undeclare -------------------------------------------

    def declareSgprs(self, writer: "KernelWriter", kernel: Mapping) -> None:
        """Allocate the ``MulticastMask*`` SGPRs."""
        if not kernel["Multicast"]:
            return
        tdmM: bool = kernel["enableTDMMetadata"]
        if self.usesCombinedMask(kernel):
            writer.defineSgpr("MulticastMask", 1)
        else:
            writer.defineSgpr("MulticastMaskA", 1)
            writer.defineSgpr("MulticastMaskB", 1)
        if tdmM:
            writer.defineSgpr("MulticastMaskMetadata", 1)

    def zeroMasks(self, writer: "KernelWriterAssembly", kernel: Mapping) -> Module:
        """Zero the ``MulticastMask*`` SGPRs so TDM loads are plain per-workgroup loads."""
        mod = Module()
        if not kernel["Multicast"]:
            return mod
        if self.usesCombinedMask(kernel):
            names = ["MulticastMask"]
        else:
            names = ["MulticastMaskA", "MulticastMaskB"]
        if kernel["enableTDMMetadata"]:
            names.append("MulticastMaskMetadata")
        for name in names:
            mod.add(SMovB32(dst=sgpr(name), src=0, comment="non-cluster launch: no multicast"))
        return mod

    def persistentRefreshesMask(self, kernel: Mapping) -> bool:
        """True when the mask is re-applied after the prologue.

        A persistent cluster re-emits the TDM descriptor setup
        (``applyToDescriptor``) for every tile, and PrefetchAcrossPersistent
        again for the next tile's prefetch, so the multicast mask SGPR must stay
        live past the prologue -- once freed, it is reused as scratch.
        """
        return bool(persistentMulticast(kernel))

    def persistentDropsSelfOnlyMaskA(self, kernel: Mapping) -> bool:
        """True when the live A mask can be freed because it is self-only.

        With ``Ck == 1`` A has no peers, so its mask collapses to the self bit
        (``maskA == 1`` -> ``1 << wg_x``) and re-applying it is a no-op. Free the
        SGPR to stay within the 106-SGPR budget (at 107 SGPRs the kernel is
        replaced by an ``s_endpgm`` stub and the output tensor is left unwritten).
        With ``Ck > 1`` A is a real multicast and must stay live.
        """
        # A runtime-ClusterDim kernel does not know Ck: the A mask is live for every shape.
        return (self.persistentRefreshesMask(kernel) and not clusterRuntime(kernel)
                and kernel["ClusterDim"][1] == 1)

    def undeclareSgprs(self, writer: "KernelWriter", kernel: Mapping) -> Module:
        """Free the ``MulticastMask*`` SGPRs."""
        mod = Module()
        if not (kernel["Multicast"] and kernel["TDMInst"] != 0):
            return mod
        tdmM: bool = kernel["enableTDMMetadata"]
        refresh: bool = self.persistentRefreshesMask(kernel)
        dropMaskA: bool = self.persistentDropsSelfOnlyMaskA(kernel)
        if self.usesCombinedMask(kernel):
            mod.add(writer.undefineSgpr("MulticastMask"))
        else:
            # A persistent A mask stays live unless it is self-only (freed then).
            if not refresh or dropMaskA:
                mod.add(writer.undefineSgpr("MulticastMaskA"))
            # A persistent B broadcast mask is re-applied every tile: keep live.
            if not refresh:
                mod.add(writer.undefineSgpr("MulticastMaskB"))
        # Sparse metadata descriptors are also rebuilt for every tile.
        if tdmM and not refresh:
            mod.add(writer.undefineSgpr("MulticastMaskMetadata"))
        return mod

    # -- mask value computation ---------------------------------------------

    def computeMasks(self, writer: "KernelWriterAssembly", kernel: Mapping, *,
                     sgprWgX: int, sgprWgY: int, sgprNWgX: int, sTmp: int) -> Module:
        """Compute the multicast mask value(s) into the ``MulticastMask*`` SGPRs.

        The caller passes the operands it already holds (``sgprWgX``/``sgprWgY``/
        ``sgprNWgX`` and ``sTmp`` whose ``+4`` slot is scratch).
        """
        mod = Module()
        if not kernel["Multicast"]:
            return mod
        mod.addComment0("Calculate multicast mask")

        # sTmp+0 / sTmp+4 double as scratch for the reduced-bit masks of a padded
        # boundary cluster: maskCol = (1<<(validY*cx))-1 (AND with maskA), maskRow =
        # (1<<validX)-1 (AND with maskB). computeMulticastMaskReduction writes them.
        maskColSgpr = sTmp + 0
        maskRowSgpr = sTmp + 4

        runtime = clusterRuntime(kernel)
        if runtime:
            # Persistent kernels only (validated), so there is no padded boundary cluster to reduce.
            assert not self.usesCombinedMask(kernel)
            maskA = maskB = None
        else:
            maskA = 1
            for idx in range(kernel["ClusterDim"][1]):
                maskA |= (1 << (idx * kernel["ClusterDim"][0]))

            maskB = (1 << kernel["ClusterDim"][0]) - 1

        # Reduce the broadcast mask to the WGs actually present in a padded boundary
        # cluster (grid rounded up to ClusterDim): writes maskColSgpr/maskRowSgpr and
        # returns True, else returns False and we fall back to the full mask.
        reduced = writer.computeMulticastMaskReduction(
            kernel, mod, sgprWgX, sgprWgY, maskColSgpr, maskRowSgpr)
        assert not (runtime and reduced)
        if not reduced:
            maskColSgpr = None
            maskRowSgpr = None

        def setMask(dst, maskConst, shiftReg, reducedBits, comment):
            # dst = (maskConst [& reducedBits]) << shiftReg. When reducedBits is present
            # the constant is first ANDed to the WGs that really exist in this cluster;
            # otherwise it degenerates to the original single shift of the immediate.
            # A runtime-ClusterDim mask is a value in an SGPR (maskConst is the SGPR container).
            if runtime:
                mod.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=sgpr(shiftReg), src=maskConst,
                                       comment=comment))
            elif reducedBits is not None:
                mod.add(SMovB32(dst=sgpr(dst), src=hex(maskConst), comment=comment))
                mod.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=sgpr(reducedBits),
                                comment="reduce to real WGs"))
                mod.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=sgpr(shiftReg), src=sgpr(dst),
                                       comment=comment))
            else:
                mod.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=sgpr(shiftReg), src=hex(maskConst),
                                       comment=comment))
            # The mask is ORed into D# Group1 dword0, whose bits 15:0 are workgroup_mask
            # and bits 16+ are data_size/pad fields. Keep a bad shift from corrupting them.
            mod.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0xFFFF),
                            comment="keep workgroup_mask bits 15:0"))

        if runtime:
            # Sparse metadata masks follow A or B; no runtime form yet (validated in Solution).
            assert not kernel["enableTDMMetadata"]
            # The values of maskA / maskB are built in the mask SGPRs themselves and shifted in place below.
            maskA = sgpr("MulticastMaskA")
            maskB = sgpr("MulticastMaskB")
            self.buildRuntimeMasks(writer, kernel, mod, sgprNWgX,
                                   writer.sgprs["MulticastMaskA"], writer.sgprs["MulticastMaskB"])

        if kernel["enableTDMMetadata"]:
            if kernel["ProblemType"]["Sparse"] == 1:
                setMask("MulticastMaskMetadata", maskA, sgprWgX, maskColSgpr,
                        "Setting metadata mask (follows sparse A)")
            elif kernel["ProblemType"]["Sparse"] == 2:
                with writer.allocTmpSgpr(1, tag="multicastMetadataShift") as shiftTmp:
                    mod.add(SMulI32(dst=sgpr(shiftTmp.idx), src0=sgpr(sgprWgY), src1=sgpr(sgprNWgX),\
                                    comment="Shift factor: wg_y * nwg_x (metadata)"))
                    setMask("MulticastMaskMetadata", maskB, shiftTmp.idx, maskRowSgpr,
                            "Setting metadata mask (follows sparse B)")

        if self.usesCombinedMask(kernel):
            setMulticastMaskLblOdd = Label(writer.labels.getNameInc("setMulticastMask_OddWave"), "")
            setMulticastMaskLblEven = Label(writer.labels.getNameInc("setMulticastMask_EvenWave"), "")
            setMulticastMaskLblEnd = Label(writer.labels.getNameInc("setMulticastMaskEnd"), "")

            mod.add(SBitcmp1B32(sgpr("WaveIdx"), 0, "Check parity of wId"))
            mod.add(SCBranchSCC1(setMulticastMaskLblOdd.getLabelName(), "Jump if wId is odd"))

            mod.add(setMulticastMaskLblEven)
            setMask("MulticastMask", maskA, sgprWgX, maskColSgpr, "Setting maskA for even wave")
            mod.add(SBranch(setMulticastMaskLblEnd.getLabelName()))
            mod.add(setMulticastMaskLblOdd)
            mod.add(SMulI32(dst=sgpr(sgprWgY), src0=sgpr(sgprWgY), src1=sgpr(sgprNWgX),\
                            comment="Shift factor: wg_y * nwg_x"))
            setMask("MulticastMask", maskB, sgprWgY, maskRowSgpr, "Setting maskB for odd wave")
            mod.add(setMulticastMaskLblEnd)

        else:
            setMask("MulticastMaskA", maskA, sgprWgX, maskColSgpr, "Setting maskA")

            mod.add(SMulI32(dst=sgpr(sgprWgY), src0=sgpr(sgprWgY), src1=sgpr(sgprNWgX),\
                            comment="Shift factor: wg_y * nwg_x"))
            setMask("MulticastMaskB", maskB, sgprWgY, maskRowSgpr, "Setting maskB")
        return mod

    def buildRuntimeMasks(self, writer, kernel: Mapping, mod: Module, sgprNWgX: int,
                          dstA: int, dstB: int) -> None:
        """maskA/maskB of the launch's cluster shape (Cs = ``sgprNWgX``), before the shift by position.

        maskB = (1 << Cs) - 1: the Cs bits of this WG's row.
        maskA = sum over idx < Ck of 1 << (idx * Cs): the Ck bits of this WG's column, Cs apart. It is built
        by doubling, m |= m << (Cs << k) for k < log2(Ck), each step taken only while k < log2(Ck); the
        steps beyond the largest Ck of the supported set are not emitted.
        """
        maxLogCk = max(ck.bit_length() - 1 for _, ck in clusterRuntimeShapes(kernel))
        mod.addComment0("Runtime multicast masks: maskA = bits idx*Cs for idx < Ck, maskB = (1<<Cs)-1")
        with writer.allocTmpSgpr(2, tag="runtimeMaskA") as t:
            sLogCk, sStep = t.idx, t.idx + 1
            mod.add(SBfeU32(dst=sgpr(sLogCk), src0="ttmp6", src1=((4 << 16) | 16), comment="Ck - 1"))
            mod.add(SAddU32(dst=sgpr(sLogCk), src0=sgpr(sLogCk), src1=1, comment="Ck"))
            mod.add(SFf1B32(dst=sgpr(sLogCk), src=sgpr(sLogCk), comment="log2(Ck)"))
            mod.add(SMovB32(dst=sgpr(dstA), src=1, comment="maskA = 1"))
            for k in range(maxLogCk):
                mod.add(SLShiftLeftB32(dst=sgpr(sStep), shiftHex=hex(k), src=sgpr(sgprNWgX), comment="Cs << %d" % k))
                mod.add(SLShiftLeftB32(dst=sgpr(sStep), shiftHex=sgpr(sStep), src=sgpr(dstA), comment="maskA << (Cs << %d)" % k))
                mod.add(SCmpLtU32(src0=k, src1=sgpr(sLogCk), comment="step %d < log2(Ck) ?" % k))
                mod.add(SCSelectB32(dst=sgpr(sStep), src0=sgpr(sStep), src1=0, comment="take the step only while k < log2(Ck)"))
                mod.add(SOrB32(dst=sgpr(dstA), src0=sgpr(dstA), src1=sgpr(sStep), comment="maskA |= step"))
        mod.add(SBfmB32(dst=sgpr(dstB), src0=sgpr(sgprNWgX), src1=0, comment="maskB = (1 << Cs) - 1"))

    # -- descriptor attach ---------------------------------------------------

    def applyToDescriptor(self, writer: "KernelWriterAssembly", kernel: Mapping,
                          group1: int | str, tc: str, *, subtile: bool = False,
                          waveSeparated: bool = False) -> Module:
        """OR the multicast mask into descriptor ``Group1[word0]``.

        Folds the ``Multicast and enableCluster`` gate, mask-name choice, and the
        ``SOrB32`` attach; returns an empty ``Module`` when the gate is not met.
        """
        from .TensorDataMover import TensorDataMoverLoad
        mod = Module()
        if kernel["Multicast"] and clusterEnabled(kernel["ClusterDim"]):
            mask = self.maskSgprName(kernel, tc, subtile=subtile, waveSeparated=waveSeparated)
            # A persistent self-only A-side mask SGPR is freed (see
            # persistentDropsSelfOnlyMaskA): with Ck == 1 the A mask carries no
            # multicast peers, so re-applying it is a no-op. Skip it so the freed
            # SGPR is not referenced across the persistent-loop refresh.
            if self.persistentDropsSelfOnlyMaskA(kernel) and mask == "MulticastMaskA":
                return mod
            tdm = TensorDataMoverLoad.find(writer)
            mod.add(tdm.setMulticastMask(group1, mask, writer))
        return mod
