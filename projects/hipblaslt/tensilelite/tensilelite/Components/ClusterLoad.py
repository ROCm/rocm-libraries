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
from ..Common import clusterEnabled, log2, persistentSpatialCluster, \
    persistentMulticast
from .TDMFuse import tdmMemberIsLive, tdmWavePartition
from typing import Mapping
from rocisa.code import Module, Label
from rocisa.container import sgpr
from rocisa.instruction import SLShiftLeftB32, SMulI32, SBitcmp1B32, SCBranchSCC1, SBranch, \
    SMovB32, SAndB32, SSubU32, SMinU32, SBfmB32, SCmpLgU32, SCMovB32, SOrB32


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

        maskA = 1
        for idx in range(kernel["ClusterDim"][1]):
            maskA |= (1 << (idx * kernel["ClusterDim"][0]))

        maskB = (1 << kernel["ClusterDim"][0]) - 1

        # Reduce the broadcast mask to the WGs actually present in a padded boundary
        # cluster (grid rounded up to ClusterDim): writes maskColSgpr/maskRowSgpr and
        # returns True, else returns False and we fall back to the full mask.
        reduced = writer.computeMulticastMaskReduction(
            kernel, mod, sgprWgX, sgprWgY, maskColSgpr, maskRowSgpr)
        if not reduced:
            maskColSgpr = None
            maskRowSgpr = None

        def setMask(dst, maskConst, shiftReg, reducedBits, comment):
            # dst = (maskConst [& reducedBits]) << shiftReg. When reducedBits is present
            # the constant is first ANDed to the WGs that really exist in this cluster;
            # otherwise it degenerates to the original single shift of the immediate.
            if reducedBits is not None:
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
            setMulticastMaskLblOdd = Label(f"setMulticastMask_OddWave", "")
            setMulticastMaskLblEven = Label(f"setMulticastMask_EvenWave", "")
            setMulticastMaskLblEnd = Label(f"setMulticastMaskEnd", "")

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

    # -- descriptor attach ---------------------------------------------------

    def usesPerTileMask(self, kernel: Mapping, *, subtile: bool = False) -> bool:
        """True when the multicast mask is reduced to each tile's real peers.

        A persistent spatial cluster walks padded ``Cs x Ck`` blocks, so a peer of
        a boundary block can sit past the tile edge (a phantom tile, see
        ``ClusterTileMapping.materialize``). Its coordinates are clamped to the
        edge tile, so a load from it would request the same data as the real
        peers under another mask. Such a peer issues a NULL tensor instead, and
        the real peers' mask keeps only the real peers of the block, the per-tile
        equivalent of ``computeMulticastMaskReduction``.

        The subtile descriptors keep the prologue mask.
        """
        return bool(persistentMulticast(kernel)) and not subtile

    @staticmethod
    def _maskFollowsA(kernel: Mapping, mask: str) -> bool:
        """Whether ``mask`` broadcasts along Y, like A (else along X, like B)."""
        if mask == "MulticastMaskMetadata":
            return kernel["ProblemType"]["Sparse"] == 1
        return mask == "MulticastMaskA"

    def perTileMask(self, kernel: Mapping, mask: str, sBits: int, sValid: int) -> Module:
        """Reduce ``mask`` to the real peers of the current tile's block.

        Writes the result to ``sBits`` (0 on a phantom tile) with ``sValid`` as
        scratch, from the tile's ``WorkGroup0/1``, ``NumWorkGroups0/1`` and
        ``PersistentPhantomTile``. Returns with SCC set on a phantom tile.
        """
        cs, ck = kernel["ClusterDim"]
        mod = Module("per-tile multicast mask")
        if self._maskFollowsA(kernel, mask):
            # A is shared along Y: keep rows below validY.
            mod.add(SAndB32(dst=sgpr(sValid), src0=sgpr("WorkGroup1"), src1=hex(0xFFFFFFFF & ~(ck - 1)), comment="blockBaseY"))
            mod.add(SSubU32(dst=sgpr(sValid), src0=sgpr("NumWorkGroups1"), src1=sgpr(sValid), comment="tilesN - blockBaseY"))
            mod.add(SMinU32(dst=sgpr(sValid), src0=sgpr(sValid), src1=ck, comment="validY"))
            mod.add(SLShiftLeftB32(dst=sgpr(sValid), shiftHex=hex(log2(cs)), src=sgpr(sValid), comment="validY * Cs"))
            mod.add(SBfmB32(dst=sgpr(sBits), src0=sgpr(sValid), src1=0, comment="bits of the real rows"))
        else:
            # B is shared along X: keep the low validX bits of this row.
            mod.add(SAndB32(dst=sgpr(sValid), src0=sgpr("WorkGroup0"), src1=hex(0xFFFFFFFF & ~(cs - 1)), comment="blockBaseX"))
            mod.add(SSubU32(dst=sgpr(sValid), src0=sgpr("NumWorkGroups0"), src1=sgpr(sValid), comment="tilesM - blockBaseX"))
            mod.add(SMinU32(dst=sgpr(sValid), src0=sgpr(sValid), src1=cs, comment="validX"))
            mod.add(SAndB32(dst=sgpr(sBits), src0=sgpr("WorkGroup1"), src1=hex(ck - 1), comment="peerY"))
            mod.add(SLShiftLeftB32(dst=sgpr(sBits), shiftHex=hex(log2(cs)), src=sgpr(sBits), comment="peerY * Cs"))
            mod.add(SBfmB32(dst=sgpr(sBits), src0=sgpr(sValid), src1=sgpr(sBits), comment="bits of the real columns of this row"))
        mod.add(SAndB32(dst=sgpr(sBits), src0=sgpr(sBits), src1=sgpr(mask), comment="mask of the real peers"))
        mod.add(SCmpLgU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="phantom tile?"))
        mod.add(SCMovB32(dst=sgpr(sBits), src=0, comment="phantom: no multicast"))
        return mod

    @staticmethod
    def nullPhantomDescriptors(enableWords, *, compare: bool = True) -> Module:
        """Turn the descriptors of a phantom tile into NULL tensors (count 0).

        ``enableWords`` are Group0 word-0 SGPR names. The load still issues and
        still retires, it moves nothing. ``compare=False`` reuses the SCC that
        ``perTileMask`` left.
        """
        mod = Module("phantom tile: NULL tensor")
        if compare:
            mod.add(SCmpLgU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="phantom tile?"))
        for name in enableWords:
            mod.add(SCMovB32(dst=sgpr(name), src=0, comment="phantom: NULL tensor, load nothing"))
        return mod

    def applyToDescriptor(self, writer: "KernelWriterAssembly", kernel: Mapping,
                          group1: int | str, tc: str, *, subtile: bool = False,
                          waveSeparated: bool = False, group0: int | str | None = None) -> Module:
        """OR the multicast mask into descriptor ``Group1[word0]``.

        Folds the ``Multicast and enableCluster`` gate, mask-name choice, and the
        ``SOrB32`` attach; returns an empty ``Module`` when the gate is not met.
        With a per-tile mask (``usesPerTileMask``) it attaches the reduced mask
        and turns a phantom tile's descriptor into a NULL tensor through
        ``group0``, which is then required.
        """
        from .TensorDataMover import TensorDataMoverLoad
        mod = Module()
        if kernel["Multicast"] and clusterEnabled(kernel["ClusterDim"]):
            mask = self.maskSgprName(kernel, tc, subtile=subtile, waveSeparated=waveSeparated)
            # A persistent self-only A-side mask SGPR is freed (see
            # persistentDropsSelfOnlyMaskA): with Ck == 1 the A mask carries no
            # multicast peers, so re-applying it is a no-op. Skip it so the freed
            # SGPR is not referenced across the persistent-loop refresh.
            dropMaskA = self.persistentDropsSelfOnlyMaskA(kernel) and mask == "MulticastMaskA"
            if self.usesPerTileMask(kernel, subtile=subtile):
                if group0 is None:
                    raise ValueError(f"per-tile multicast mask for {tc} needs the descriptor's Group0")
                enable = [f"{group0}+0"]
                if dropMaskA:
                    mod.add(self.nullPhantomDescriptors(enable))
                    return mod
                with writer.allocTmpSgpr(2, tag="perTileMulticastMask") as tmp:
                    sValid, sBits = tmp.idx, tmp.idx + 1
                    mod.add(self.perTileMask(kernel, mask, sBits, sValid))
                    mod.add(self.nullPhantomDescriptors(enable, compare=False))
                    mod.add(SOrB32(sgpr(f"{group1}"), sgpr(f"{group1}"), sgpr(sBits), "per-tile multicast mask"))
                return mod
            if dropMaskA:
                return mod
            tdm = TensorDataMoverLoad.find(writer)
            mod.add(tdm.setMulticastMask(group1, mask, writer))
        return mod
