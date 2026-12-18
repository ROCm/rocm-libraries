# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The workgroup-cluster shape [Cs, Ck] as code-generation operands.

A kernel normally bakes its ClusterDim into immediates (shift amounts, masks, constants). A
runtime-ClusterDim kernel (ClusterDim authored as [-1, -1], ClusterDimRuntime != 0 after derivation;
see Common/Utilities.py) is one binary launched with any shape of a supported set, so those operands
come from the launch instead: the hardware reports the cluster's extent in ttmp6, nwg_x - 1 in bits
[15:12] (= Cs - 1) and nwg_y - 1 in bits [19:16] (= Ck - 1). Every supported shape is a power of two,
so each log2 is one ``s_ff1``.

``ClusterShape.operands`` hands a generator the same set of operands either way:
 - compile-time: the immediates the generator always used (python ints; ``h`` formats one as hex)
 - runtime: SGPRs loaded from ttmp6 (``sgpr`` containers), valid inside the ``with`` block

so a call site is written once, with ``sh.h(sh.logCs)`` for a shift that used to be ``hex(log2(cs))`` and
``sh.logCs`` where it used to be a plain int.
"""

from contextlib import contextmanager
from rocisa.container import sgpr
from rocisa.instruction import SAddU32, SBfeU32, SFf1B32, SLShiftLeftB32, SSubU32

from ..Common import clusterRuntime, log2


class ClusterShapeOperands:
    """csM1 = Cs-1, ckM1 = Ck-1, logCs, logCk, logCsCk = log2(Cs*Ck), csckM1 = Cs*Ck-1.

    ``runtime`` operands are SGPR containers; otherwise python ints.
    """
    __slots__ = ("runtime", "csM1", "ckM1", "logCs", "logCk", "logCsCk", "csckM1")

    def __init__(self, runtime, csM1, ckM1, logCs, logCk, logCsCk, csckM1):
        self.runtime = runtime
        self.csM1, self.ckM1 = csM1, ckM1
        self.logCs, self.logCk, self.logCsCk = logCs, logCk, logCsCk
        self.csckM1 = csckM1

    @staticmethod
    def h(x):
        """Hex text for a compile-time immediate; a runtime SGPR operand passes through."""
        return x if not isinstance(x, int) else hex(x)


class ClusterShape:
    # SGPRs ``emitLoad`` writes, in order (the order of ClusterShapeOperands' fields after the flag)
    COUNT = 6

    @staticmethod
    def emitLoad(module, base):
        """Load the cluster shape into SGPRs base..base+5 from ttmp6.

        base+0 Cs-1, +1 Ck-1, +2 log2(Cs), +3 log2(Ck), +4 log2(Cs*Ck), +5 Cs*Ck-1.
        """
        module.addComment0("Runtime ClusterDim: shape from ttmp6 (nwg_x-1 [15:12], nwg_y-1 [19:16])")
        module.add(SBfeU32(dst=sgpr(base + 0), src0="ttmp6", src1=((4 << 16) | 12), comment="Cs - 1"))
        module.add(SBfeU32(dst=sgpr(base + 1), src0="ttmp6", src1=((4 << 16) | 16), comment="Ck - 1"))
        module.add(SAddU32(dst=sgpr(base + 2), src0=sgpr(base + 0), src1=1, comment="Cs"))
        module.add(SFf1B32(dst=sgpr(base + 2), src=sgpr(base + 2), comment="log2(Cs)"))
        module.add(SAddU32(dst=sgpr(base + 3), src0=sgpr(base + 1), src1=1, comment="Ck"))
        module.add(SFf1B32(dst=sgpr(base + 3), src=sgpr(base + 3), comment="log2(Ck)"))
        module.add(SAddU32(dst=sgpr(base + 4), src0=sgpr(base + 2), src1=sgpr(base + 3), comment="log2(Cs*Ck)"))
        module.add(SAddU32(dst=sgpr(base + 5), src0=sgpr(base + 0), src1=1, comment="Cs"))
        module.add(SLShiftLeftB32(dst=sgpr(base + 5), shiftHex=sgpr(base + 3), src=sgpr(base + 5), comment="Cs * Ck"))
        module.add(SSubU32(dst=sgpr(base + 5), src0=sgpr(base + 5), src1=1, comment="Cs*Ck - 1"))

    @staticmethod
    def constants(kernel):
        cs, ck = kernel["ClusterDim"]
        return ClusterShapeOperands(False, cs - 1, ck - 1, log2(cs), log2(ck), log2(cs * ck), cs * ck - 1)

    @staticmethod
    @contextmanager
    def operands(writer, kernel, module):
        """Yield the shape operands; for a runtime kernel the load is emitted into ``module`` first.

        The SGPRs are scratch of the ``with`` block. A caller that already holds a loaded shape should
        reuse it rather than reload (the load is ten scalar instructions).
        """
        if not clusterRuntime(kernel):
            yield ClusterShape.constants(kernel)
            return
        with writer.allocTmpSgpr(ClusterShape.COUNT, tag="ClusterShape") as t:
            ClusterShape.emitLoad(module, t.idx)
            yield ClusterShapeOperands(True, *[sgpr(t.idx + i) for i in range(ClusterShape.COUNT)])
