# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU test that the loop scheduler keeps the two halves of a flat-load address add together.

A ``BufferLoad: False`` kernel keeps each read address in a VGPR pair and steps
it once per unroll iteration with ``v_add_co_u32`` (carry out in VCC) and
``v_addc_co_u32`` (carry in from VCC). ScheduleIterAlg 3 cuts the increment code
into chunks of ``numInstPerMfma`` instructions and puts one chunk in front of
each matrix instruction, next to the local reads, packs and waits it schedules
there. Between two chunks the carry would have to survive all of that in VCC. A
compare in that code (the Inf guard of the TF32 emulation pack is one) replaces
it, and the address is then wrong as soon as its low word carries, that is past
a 4 GiB boundary. So the two halves have to sit in one chunk.

The tests chunk the increment code of the writer's own ``globalReadIncrementAB``,
and read the text of whole kernels. A buffer-load kernel steps its descriptor
with scalar pairs (carry in SCC), and the tests assert how those are chunked.
"""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rocisa import countInstruction
from rocisa.enum import RegisterType
from rocisa.instruction import VAddCCOU32, VAddCOU32
from rocisa.register import RegisterPool

from tensilelite.Common import INDEX_CHARS
from tensilelite.Common.Types import DebugConfig
from tensilelite.Components.SIA import appendInstToSchedSIA3
from tensilelite.KernelWriter import StateValues
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.ir import reset_active_version, set_active_version
from toolchain_test_helpers import copy_isa_info_map, use_isa

pytestmark = pytest.mark.unit

# ---------------------------------------------------------------------------
# The chunks of the increment code
# ---------------------------------------------------------------------------


def _increments(bufferLoad, numA=1, numB=1, stagger=False):
    """The A and B increment modules of one unroll iteration, as makeSchedule gets them
    from globalReadIncrementAB, for operands with numA and numB read addresses."""
    ri = use_isa("gfx950", 64)
    kernel = {
        "ProblemType": {"IndicesSummation": [3], "MirrorDimsA": [], "MirrorDimsB": [], "Sparse": 0},
        "BufferLoad": bufferLoad, "PrefetchGlobalRead": 1, "DirectToVgprA": False, "DirectToVgprB": False,
        "enableTDMA": False, "enableTDMB": False, "enableTDMMetadata": False, "NumWaves": 4,
    }
    writer = KernelWriterAssembly(MagicMock(), DebugConfig())
    writer.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False)
    writer.sgprPool.add(0, 100, "carry-pair")
    writer.sgprs = {}
    writer.states = StateValues(version=(9, 5, 0), kernel=kernel, kernelName="carry_pair")
    writer.states.unrollIdx = 0
    writer.states.indexChars = list(INDEX_CHARS)
    writer.states.globalReadIncsUseVgpr = not bufferLoad  # as KernelWriter sets it
    writer.states.use64bShadowLimit = True
    writer.states.staggerUCode = stagger
    writer.states.archCaps = ri.getArchCaps()
    writer.states.asmCaps = ri.getAsmCaps()
    writer.states.regCaps = ri.getRegCaps()

    def operand(tc, addresses):
        return {"tensorChar": tc, "isA": tc == "A", "isB": tc == "B",
                "nrp": addresses, "nrpv": 1, "nrc": 1, "nrcv": 1, "nrcvpi": 1}

    # KernelWriter records the ISA with the instruction facade before it builds anything, and
    # globalReadIncrementAB builds its scalar instructions through that facade.
    isa = set_active_version((9, 5, 0))
    try:
        module = writer.globalReadIncrementAB(kernel, operand("A", numA), operand("B", numB), 0, 0)
    finally:
        reset_active_version(isa)
    return module.findNamedItem("globalReadIncrementA"), module.findNamedItem("globalReadIncrementB")


def _schedule(incA, incB, numInstPerMfma, prefetchGlobalRead=1, numEmpty=0):
    """The chunks appendInstToSchedSIA3 cuts the two modules into.

    Checks the layout of the list they come in, which the scheduler's item counts rest on.
    For PrefetchGlobalRead >= 2 the first matrix instruction is left free, then every chunk
    is followed by numEmpty empty items. The number of chunks follows from the instruction
    count alone.
    """
    writer = SimpleNamespace(states=SimpleNamespace(numInstPerMfma=numInstPerMfma))
    items = appendInstToSchedSIA3(writer, {"PrefetchGlobalRead": prefetchGlobalRead}, numEmpty, incA, incB)
    leadIn = numEmpty + 1 if prefetchGlobalRead >= 2 else 0
    numInst = countInstruction(incA) + countInstruction(incB)
    numChunks = -(-numInst // numInstPerMfma)
    assert len(items) == leadIn + numChunks * (1 + numEmpty)
    for index, item in enumerate(items):
        if index < leadIn or (index - leadIn) % (1 + numEmpty):
            assert item.itemsSize() == 0, f"item {index} is padding and holds code"
    return items[leadIn::1 + numEmpty]


def _instructions(module):
    return [item for item in module.flatitems() if countInstruction(item)]


def _chunk_of_each_instruction(chunks):
    return [index for index, chunk in enumerate(chunks) for _ in _instructions(chunk)]


def _text(items):
    return [str(item) for item in items]


def _destination(instruction):
    return str(instruction).split(None, 1)[1].split(",")[0].strip()


@pytest.mark.parametrize("prefetchGlobalRead, numEmpty", [(1, 0), (1, 99), (2, 0), (2, 99)])
@pytest.mark.parametrize("numA, numB", [(1, 1), (1, 2), (2, 3), (3, 3), (4, 4), (5, 8)])
@pytest.mark.parametrize("numInstPerMfma", [1, 2, 3, 4])
def test_chunks_keep_each_address_add_together(numInstPerMfma, numA, numB, prefetchGlobalRead, numEmpty):
    incA, incB = _increments(bufferLoad=False, numA=numA, numB=numB)
    unsplit = incA.flatitems() + incB.flatitems()
    assert len(_instructions(incA)) == 2 * numA and len(_instructions(incB)) == 2 * numB

    chunks = _schedule(incA, incB, numInstPerMfma, prefetchGlobalRead, numEmpty)

    # Nothing is dropped, repeated or reordered.
    assert _text(item for chunk in chunks for item in chunk.flatitems()) == _text(unsplit)
    # Every add of an upper word directly follows, in its chunk, the add of the word below it.
    for index, chunk in enumerate(chunks):
        instructions = _instructions(chunk)
        for position, upper in enumerate(instructions):
            if not isinstance(upper, VAddCCOU32):
                continue
            assert position > 0, f"chunk {index} starts with a carry: {upper}"
            lower = instructions[position - 1]
            assert isinstance(lower, VAddCOU32), f"chunk {index}: {upper} follows {lower}"
            assert _destination(lower).endswith("+0]")
            assert _destination(upper) == _destination(lower)[:-len("+0]")] + "+1]"
    # A lower half that is instruction i is in chunk i // numInstPerMfma, with its upper half.
    assert _chunk_of_each_instruction(chunks) == [
        (i - i % 2) // numInstPerMfma for i in range(2 * (numA + numB))]


@pytest.mark.parametrize("prefetchGlobalRead, numEmpty", [(1, 0), (2, 99)])
@pytest.mark.parametrize("stagger", [False, True])
@pytest.mark.parametrize("numInstPerMfma", [1, 2, 3, 4])
def test_buffer_load_increments_are_chunked_as_before(numInstPerMfma, stagger, prefetchGlobalRead, numEmpty):
    incA, incB = _increments(bufferLoad=True, stagger=stagger)
    unsplit = incA.flatitems() + incB.flatitems()
    numInst = len(_instructions(incA)) + len(_instructions(incB))
    assert numInst == (18 if stagger else 12)
    assert not any(isinstance(item, (VAddCOU32, VAddCCOU32)) for item in unsplit)

    chunks = _schedule(incA, incB, numInstPerMfma, prefetchGlobalRead, numEmpty)

    assert _text(item for chunk in chunks for item in chunk.flatitems()) == _text(unsplit)
    assert _chunk_of_each_instruction(chunks) == [i // numInstPerMfma for i in range(numInst)]


def test_buffer_load_chunk_boundaries():
    """A StaggerU buffer-load kernel's increments are cut every four instructions, also inside
    a scalar pair."""
    chunks = _schedule(*_increments(bufferLoad=True, stagger=True), numInstPerMfma=4)
    assert [[type(inst).__name__ for inst in _instructions(chunk)] for chunk in chunks] == [
        ["SCmpEQU32", "SCSelectB32", "SCSelectB32", "SAddU32"],
        ["SAddCU32", "SSubU32", "SSubBU32", "SCmpEQU32"],
        ["SCSelectB32", "SCmpEQU32", "SCSelectB32", "SCSelectB32"],
        ["SAddU32", "SAddCU32", "SSubU32", "SSubBU32"],
        ["SCmpEQU32", "SCSelectB32"],
    ]


# ---------------------------------------------------------------------------
# Whole kernels
# ---------------------------------------------------------------------------

_LOWER = re.compile(r"v_add_co_u32\s+v\[(vgprGlobalReadAddr\w+\+\d+)\+0\]\s*,\s*vcc\s*,")
_UPPER = re.compile(r"v_addc_co_u32\s+v\[(vgprGlobalReadAddr\w+\+\d+)\+1\]\s*,\s*vcc\s*,.*,\s*vcc$")
_SLOT = re.compile(r"/\*\s*mfmaIndex:\d+\s*\*/")


def _flat_params(iim, dataType="s", mi=(16, 16, 4, 1, 1, 2, 2, 2, 2), depthU=16, problem=None, **solution):
    """A flat-load gfx950 kernel scheduled with ScheduleIterAlg 3."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Problem import ProblemType
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa = gfxToIsa("gfx950")
    problemType = {
        "OperationType": "GEMM", "DataType": dataType, "DestDataType": dataType, "ComputeDataType": dataType,
        "TransposeA": False, "TransposeB": False, "UseBeta": True, "Batched": True, "UseBias": 0,
    }
    problemType.update(problem or {})
    problemType = ProblemType(problemType, False).state
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": list(mi), "WorkGroup": [16, 16, 1],
        "WavefrontSize": 64, "DepthU": depthU, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1,
        "GlobalSplitU": 1, "BufferLoad": False, "SourceSwap": False, "ScheduleIterAlg": 3,
    }
    params.update(solution)
    params.update(matrixInstructionToMIParameters(list(mi), isa, params["WavefrontSize"], problemType,
                                                  params["WorkGroup"], iim, params["SourceSwap"]))
    return params


XF32 = {"F32XdlMathOp": "X", "HighPrecisionAccumulate": True}
XF32_MI = (16, 16, 32, 1, 1, 2, 2, 2, 2)

KERNELS = {
    "fp32": dict(mi=(16, 16, 4, 1, 1, 4, 4, 2, 2), depthU=32),
    "fp64-one-per-mfma": dict(dataType="d", depthU=32, MinGRIncPerMfma=1),
    "xf32-emulation": dict(mi=XF32_MI, depthU=64, problem=dict(XF32, TransposeB=True), SourceSwap=True),
}


def _code_lines(asm):
    """(line number, text) of every line of a kernel that is not a comment or blank."""
    lines, inComment = [], False
    for number, line in enumerate(asm.splitlines(), 1):
        if inComment:
            if "*/" not in line:
                continue
            line, inComment = line.split("*/", 1)[1], False
        line = re.sub(r"/\*.*?\*/", "", line)
        if "/*" in line:
            line, inComment = line.split("/*", 1)[0], True
        line = line.split("//", 1)[0].strip()
        if line:
            lines.append((number, line))
    return lines


def _address_adds(asm):
    """Every add of the low word of a read address with what lies before the add of its high word,
    as [(line number, register, [(line number, text) between the two])]."""
    lines = _code_lines(asm)
    adds = []
    for index, (number, line) in enumerate(lines):
        lower = _LOWER.match(line)
        if not lower:
            continue
        for end in range(index + 1, len(lines)):
            upper = _UPPER.match(lines[end][1])
            if upper and upper.group(1) == lower.group(1):
                break
        else:
            raise AssertionError(f"line {number}: the high word of {lower.group(1)} is never added")
        adds.append((number, lower.group(1), lines[index + 1:end]))
    uppers = [line for _, line in lines if _UPPER.match(line)]
    assert len(uppers) == len(adds), "a carry is added to a read address without an add below it"
    return adds


def _writes_vcc(line):
    """VCC is the destination of a compare, or the carry out of an add."""
    operands = [operand.strip() for operand in line.partition(" ")[2].split(",")]
    return "vcc" in operands[:2]


def _unrolled_loop(asm):
    """The line numbers of the first matrix-instruction slot of the unrolled loop and of the label
    that ends that loop. The no-load loops and the tail loop lie behind the label."""
    first = None
    for number, line in enumerate(asm.splitlines(), 1):
        if first is None:
            if _SLOT.search(line):
                first = number
        elif line.startswith("label_LoopEnd"):
            return first, number
    raise AssertionError("the kernel has no unrolled loop with matrix-instruction slots")


def _scheduled_slots(asm):
    """The number of matrix-instruction slots of the unrolled loop that hold an address add."""
    first, last = _unrolled_loop(asm)
    slots, slot = set(), None
    for number, line in enumerate(asm.splitlines()[:last - 1], 1):
        if number < first:
            continue
        if _SLOT.search(line):
            slot = number
        elif _LOWER.match(line.strip()):
            slots.add(slot)
    return len(slots)


def _check_address_adds(asm):
    adds = _address_adds(asm)
    assert adds
    split = [(number, register, between) for number, register, between in adds if between]
    report = "\n".join(
        "line %d: %d line(s) between the halves of %s, writing VCC: %s"
        % (number, len(between), register, [text for _, text in between if _writes_vcc(text)] or "none")
        for number, register, between in split)
    assert not split, "the scheduler separated %d of %d address adds\n%s" % (len(split), len(adds), report)


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_kernel_adds_each_read_address_in_one_piece(gp_gfx950, gfx950_iim, assembler, name):
    from emit_test_helpers import emit_asm

    sol, asm = emit_asm(gfx950_iim, assembler, _flat_params(gfx950_iim, **KERNELS[name]))
    assert asm is not None, f"the {name} kernel was rejected"
    assert not sol["BufferLoad"] and sol["_ScheduleIterAlg"] == 3
    assert _scheduled_slots(asm) > 1, "the increments were not cut into chunks: nothing to keep together"
    _check_address_adds(asm)


def test_tf32_inf_guard_does_not_replace_the_carry(gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The TF32 emulation pack compares into VCC (``v_cmp_class_f32``, the Inf guard) under
    ``F32XEmulationInfSupport`` and is scheduled between the matrix instructions. Only gfx1250
    and gfx1251 have the capability. It is switched on here for a gfx950 kernel, which no
    architecture ships, to show the scheduler with those instructions."""
    from emit_test_helpers import emit_asm

    inf = {"archCaps": {"F32XEmulationInfSupport": True}}
    iim = copy_isa_info_map(gfx950_iim)
    for info in iim.values():
        info.archCaps.update(inf["archCaps"])
    monkeypatch.setattr("tensilelite.KernelWriter.archCapOverrides", lambda name: inf)

    params = _flat_params(iim, mi=XF32_MI, depthU=64, problem=dict(XF32, TransposeA=True))
    sol, asm = emit_asm(iim, assembler, params)
    assert asm is not None, "the kernel was rejected"
    assert not sol["BufferLoad"] and sol["_ScheduleIterAlg"] == 3 and sol["UseF32XEmulation"]
    first, last = _unrolled_loop(asm)
    guards = [text for number, text in _code_lines(asm)
              if first < number < last and text.startswith("v_cmp_class_f32") and _writes_vcc(text)]
    assert guards, "the Inf guard is not in the unrolled loop"
    assert _scheduled_slots(asm) > 1

    compares = [(number, text) for _, _, between in _address_adds(asm) for number, text in between
                if text.startswith("v_cmp_class_f32")]
    assert not compares, "%d compares write VCC between an address add and its carry, the first at line %d: %s" % (
        len(compares), *compares[0])
    _check_address_adds(asm)
