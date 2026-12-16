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
    persistentMulticast
from .TDMFuse import tdmMemberIsLive, tdmWavePartition
from typing import Mapping
from rocisa.code import Module, Label
from rocisa.container import sgpr
from rocisa.instruction import SLShiftLeftB32, SMulI32, SBitcmp1B32, SCBranchSCC1, SBranch, \
    SMovB32, SAndB32, SBfmB32, SOrB32, SMinU32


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
        return self.persistentRefreshesMask(kernel) and kernel["ClusterDim"][1] == 1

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
                     sgprWgX: int, sgprWgY: int, sgprNWgX: int, sgprNWgY: int,
                     sTmp: int) -> Module:
        """Compute the multicast mask value(s) into the ``MulticastMask*`` SGPRs.

        The caller passes the operands it already holds: ``sgprWgX``/``sgprWgY``
        (this WG's position in the cluster), ``sgprNWgX``/``sgprNWgY`` (the
        launched cluster shape from TTMP6) and ``sTmp`` whose ``+0``/``+4`` slots
        are scratch. The masks follow the launched shape, so they do not depend
        on ``ClusterDim`` being known at compile time.
        """
        mod = Module()
        if not kernel["Multicast"]:
            return mod
        mod.addComment0("Calculate multicast mask")

        # Unshifted masks for this WG's cluster, restricted to the WGs that exist:
        #   maskB0 = (1<<validX)-1                      (one cluster row)
        #   maskA0 = pattern(nwg_x) & ((1<<(validY*nwg_x))-1)  (column 0 of each row)
        # validX/validY drop the padded WGs of a boundary cluster (grid rounded up to
        # the cluster shape); without that reduction they are nwg_x/nwg_y.
        maskA0 = sTmp + 0
        maskB0 = sTmp + 4
        reduced = writer.computeMulticastMaskReduction(
            kernel, mod, sgprWgX, sgprWgY, sgprNWgX, sgprNWgY, maskA0, maskB0)
        if not reduced:
            mod.add(SMulI32(dst=sgpr(maskA0), src0=sgpr(sgprNWgX), src1=sgpr(sgprNWgY),
                            comment="nwg_x * nwg_y"))
            mod.add(SBfmB32(dst=sgpr(maskA0), src0=sgpr(maskA0), src1=0,
                            comment="maskCol bits = (1<<(nwg_x*nwg_y))-1"))
            mod.add(SBfmB32(dst=sgpr(maskB0), src0=sgpr(sgprNWgX), src1=0,
                            comment="maskRow bits = (1<<nwg_x)-1"))
        # pattern = one bit every nwg_x bits (column 0 of every cluster row), built
        # by doubling the covered rows: pattern |= pattern << (nwg_x << i). Four
        # steps cover 16 rows, enough for nwg_x * nwg_y <= 16 with any nwg_x.
        # SALU shifts use only the low 5 bits of the amount, so clamp it to 31:
        # any amount >= 16 leaves the low 16 bits (the mask) unchanged anyway.
        with writer.allocTmpSgpr(3, tag="multicastMaskAPattern") as patternTmp:
            pattern = sgpr(patternTmp.idx)
            step = sgpr(patternTmp.idx + 1)
            shifted = sgpr(patternTmp.idx + 2)
            mod.add(SMovB32(dst=pattern, src=1, comment="maskA pattern: row 0"))
            mod.add(SMovB32(dst=step, src=sgpr(sgprNWgX), comment="row stride = nwg_x"))
            for i in range(4):
                mod.add(SLShiftLeftB32(dst=shifted, shiftHex=step, src=pattern,
                                       comment=f"rows {1 << i}..{(2 << i) - 1}"))
                mod.add(SOrB32(dst=pattern, src0=pattern, src1=shifted,
                               comment=f"maskA pattern: {2 << i} rows"))
                if i < 3:
                    mod.add(SLShiftLeftB32(dst=step, shiftHex=1, src=step,
                                           comment="double the covered rows"))
                    mod.add(SMinU32(dst=step, src0=step, src1=31,
                                    comment="clamp shift (low 16 bits are final)"))
            mod.add(SAndB32(dst=sgpr(maskA0), src0=sgpr(maskA0), src1=pattern,
                            comment="maskA0 = pattern & maskCol"))

        def setMask(dst, mask0, shiftReg, comment):
            mod.add(SLShiftLeftB32(dst=sgpr(dst), shiftHex=sgpr(shiftReg), src=sgpr(mask0),
                                   comment=comment))
            # The mask is ORed into D# Group1 dword0, whose bits 15:0 are workgroup_mask
            # and bits 16+ are data_size/pad fields. Keep a bad shift from corrupting them.
            mod.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex(0xFFFF),
                            comment="keep workgroup_mask bits 15:0"))

        if kernel["enableTDMMetadata"]:
            if kernel["ProblemType"]["Sparse"] == 1:
                setMask("MulticastMaskMetadata", maskA0, sgprWgX,
                        "Setting metadata mask (follows sparse A)")
            elif kernel["ProblemType"]["Sparse"] == 2:
                with writer.allocTmpSgpr(1, tag="multicastMetadataShift") as shiftTmp:
                    mod.add(SMulI32(dst=sgpr(shiftTmp.idx), src0=sgpr(sgprWgY), src1=sgpr(sgprNWgX),\
                                    comment="Shift factor: wg_y * nwg_x (metadata)"))
                    setMask("MulticastMaskMetadata", maskB0, shiftTmp.idx,
                            "Setting metadata mask (follows sparse B)")

        if self.usesCombinedMask(kernel):
            setMulticastMaskLblOdd = Label(writer.labels.getNameInc("setMulticastMask_OddWave"), "")
            setMulticastMaskLblEven = Label(writer.labels.getNameInc("setMulticastMask_EvenWave"), "")
            setMulticastMaskLblEnd = Label(writer.labels.getNameInc("setMulticastMaskEnd"), "")

            mod.add(SBitcmp1B32(sgpr("WaveIdx"), 0, "Check parity of wId"))
            mod.add(SCBranchSCC1(setMulticastMaskLblOdd.getLabelName(), "Jump if wId is odd"))

            mod.add(setMulticastMaskLblEven)
            setMask("MulticastMask", maskA0, sgprWgX, "Setting maskA for even wave")
            mod.add(SBranch(setMulticastMaskLblEnd.getLabelName()))
            mod.add(setMulticastMaskLblOdd)
            mod.add(SMulI32(dst=sgpr(sgprWgY), src0=sgpr(sgprWgY), src1=sgpr(sgprNWgX),\
                            comment="Shift factor: wg_y * nwg_x"))
            setMask("MulticastMask", maskB0, sgprWgY, "Setting maskB for odd wave")
            mod.add(setMulticastMaskLblEnd)

        else:
            setMask("MulticastMaskA", maskA0, sgprWgX, "Setting maskA")

            mod.add(SMulI32(dst=sgpr(sgprWgY), src0=sgpr(sgprWgY), src1=sgpr(sgprNWgX),\
                            comment="Shift factor: wg_y * nwg_x"))
            setMask("MulticastMaskB", maskB0, sgprWgY, "Setting maskB")
        return mod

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
