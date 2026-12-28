# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Which branches of a kernel only some waves of a workgroup take.

A workgroup barrier between such a branch and its label keeps the waves that did not branch waiting
for the ones that did, so whoever places barriers has to know these branches: the token planner
(`KernelWriter._insertBarriersByToken`), and StinkyTofu's GIR fence placement, which reads them from
the frame contract. Only the writer can tell them apart from the branches a whole workgroup takes
together: they test the wave index."""

#: Instructions that set SCC to a comparison, and those that clobber it, by class name prefix.
_COMPARES = ("SBitcmp", "SCmp")
_CLOBBERS = ("SAdd", "SSub", "SAnd", "SOr", "SXor", "SNand", "SNor", "SXnor", "SNot", "SLShift",
             "SAShift", "SBfe", "SAbs", "SBcnt", "SFf", "SFlbit", "SQuadmask", "SWqm", "SBitset",
             "SPack", "SMin", "SMax")
#: The unconditional branches. A branch class missing here counts as conditional: hoisting a barrier
#: ahead of one is safe, and overlooking one is not.
UNCONDITIONAL_BRANCHES = ("SBranch", "SLongBranch", "SLongBranchPositive", "SLongBranchNegative")


def _sgprNumbers(container):
    """The numbered sgprs `container` names."""
    from rocisa.container import RegisterContainer
    if not isinstance(container, RegisterContainer) or container.regType != "s" \
            or container.regName is not None or container.regIdx < 0:
        return ()
    return range(container.regIdx, container.regIdx + max(container.regNum, 1))


def _readsPackedWaveIndex(inst):
    """Whether `inst` reads bits of ArgType that can hold the released WaveIdx. That one takes the
    bits from 8 up, and never reaches the bit that says the host made a pure-gemm call. A test of
    that bit, and one of the domain in the low 8 bits, come out alike for every wave."""
    from ...KernelWriterAssembly import KernelWriterAssembly
    sources = [str(source) for source in (getattr(inst, "srcs", None) or [])]
    if not any("sgprArgType" in source for source in sources):
        return False
    name = type(inst).__name__
    if not name.startswith(("SBitcmp", "SAnd")):
        return True
    for source in sources:
        try:
            bits = int(source, 0)
        except ValueError:
            continue
        mask = 1 << bits if name.startswith("SBitcmp") else bits
        return bool(mask & ((1 << KernelWriterAssembly.PureGemmArgBit) - (1 << 8)))
    return True


def waveDivergentBranches(leaves):
    """`{index of the branch: index of the label it jumps to}` for each forward branch of `leaves`
    on an SCC that depends on the wave index. `leaves` holds a kernel's instructions, labels and
    other items in program order. A branch to a label `leaves` does not define is left out."""
    from rocisa.instruction import BranchInstruction, VReadfirstlaneB32
    from ...ir import sched_is_instruction, sched_rocisa_view

    labels = {}
    for index, leaf in enumerate(leaves):
        if hasattr(leaf, "getLabelName") and not sched_is_instruction(leaf):
            labels.setdefault(leaf.getLabelName(), index)

    #: The numbered sgprs that hold a value computed from the wave index: WaveIdx, its copy in
    #: ArgType, or v_readfirstlane_b32(vgprSerial).
    waveIndex = set()
    out, divergent = {}, False
    for index, leaf in enumerate(leaves):
        if not sched_is_instruction(leaf):
            continue
        inst = sched_rocisa_view(leaf)
        name = type(inst).__name__
        if isinstance(inst, BranchInstruction) and name not in UNCONDITIONAL_BRANCHES:
            end = labels.get(getattr(inst, "labelName", None))
            # A backward branch closes a loop.
            if divergent and end is not None and end > index:
                out[index] = end
            continue
        sources = getattr(inst, "srcs", None) or []
        fromWave = _readsPackedWaveIndex(inst) \
            or any("sgprWaveIdx" in str(source) for source in sources) \
            or any(number in waveIndex for source in sources for number in _sgprNumbers(source)) \
            or (isinstance(inst, VReadfirstlaneB32) and "vgprSerial" in str(inst)) \
            or (divergent and name.startswith("SCSelect"))
        if name.startswith(_COMPARES + _CLOBBERS):
            divergent = fromWave
        written = _sgprNumbers(getattr(inst, "dst", None))
        if fromWave:
            waveIndex.update(written)
        else:
            waveIndex.difference_update(written)
    return out
