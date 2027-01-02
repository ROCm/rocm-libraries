# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU test for the per-iteration read-address step of a flat-load kernel.

A ``BufferLoad: False`` kernel keeps each read address in a VGPR pair and adds
the pair ``GlobalReadIncs{A,B}`` to it once per unroll iteration. The step is
``stride * (GSUC ? 1 : GSU) * DepthU * bytes``. The stride of an operand that a
free index leads is lda / ldb (up to 2^32-1), so the step needs both words.
The test emits the step through ``KernelWriterAssembly.graIncrements`` (the
entry point a kernel uses), runs the emitted instructions through a one-lane
emulator of just the opcodes they use, and compares the pair with the Python
integer product.
"""

import random
import re
from unittest.mock import MagicMock

import pytest

from rocisa import rocIsa
from rocisa.container import sgpr, vgpr
from rocisa.enum import RegisterType
from rocisa.register import RegisterPool

from tensilelite.Common.Types import DebugConfig
from tensilelite.KernelWriter import StateValues
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.Components.GSU import GSUOff, GSUOn
from toolchain_test_helpers import cxx_compiler

pytestmark = pytest.mark.unit

U32 = 0xFFFFFFFF
# Bit 15 of the GSU kernel argument ("coalesced"). With it every split steps by one DepthU.
GSUC = 0x8000

# In hipBLASLt's batched GEMM, I and J are free, K is the batch and L is the summation.
SUM = 3
INDEX_CHARS = ["0I", "1J", "K", "L"]
# IndexAssignmentsA, IndexAssignmentsB. The stride along L is lda / ldb unless L leads the operand.
LAYOUTS = {"NN": ([0, SUM, 2], [SUM, 1, 2]), "TT": ([SUM, 0, 2], [1, SUM, 2])}


def _kernel(layout, depthU, globalSplitU=1, initialStrides=False, argsVersion=3, scaleAlphaVec=0):
    """The kernel parameters graIncrements reads. GlobalSplitU 0 is a persistent kernel."""
    assignmentsA, assignmentsB = LAYOUTS[layout]
    return {
        "ProblemType": {
            "NumIndicesSummation": 1,
            "IndicesSummation": [SUM],
            "IndexAssignmentsA": assignmentsA,
            "IndexAssignmentsB": assignmentsB,
            "UseInitialStridesAB": initialStrides,
            "MirrorDimsA": [],
            "MirrorDimsB": [],
            "UseScaleAlphaVec": scaleAlphaVec,
        },
        "GlobalSplitU": globalSplitU,
        "DepthU": depthU,
        "_DepthUA": depthU,
        "_DepthUB": depthU,
        "InternalSupportParams": {"KernArgsVersion": argsVersion},
    }


def _writer(kernel, hasSMulHi):
    """A KernelWriterAssembly holding only the state graIncrements reads (as test_r7_gsu_reduce_char)."""
    ri = rocIsa.getInstance()
    writer = KernelWriterAssembly(MagicMock(), DebugConfig())
    writer.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False)
    writer.sgprPool.add(0, 100, "flat-load-step")
    writer.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False)
    writer.vgprPool.add(0, 64, "flat-load-step")
    writer.sgprs = {}
    writer.dontAppendCode = False
    writer.states = StateValues(version=(9, 4, 2), kernel=kernel, kernelName="flat_load_step")
    writer.states.unrollIdx = 0
    writer.states.globalReadIncsUseVgpr = True  # what BufferLoad: False sets
    writer.states.indexChars = list(INDEX_CHARS)
    writer.states.archCaps = ri.getArchCaps()
    writer.states.asmCaps = dict(ri.getAsmCaps(), HasSMulHi=hasSMulHi)
    writer.states.regCaps = ri.getRegCaps()
    return writer


def _emit(kernel, tc, nbytes, component=None, hasSMulHi=True):
    """Text of the unroll step of tensor ``tc``, from the writer's entry point or from a GSU component."""
    writer = _writer(kernel, hasSMulHi)
    tP = {"tensorChar": tc, "idx": "AB".index(tc), "bpeGR": nbytes}
    if component is None:
        return str(writer.graIncrements(kernel, 0, tP))
    return str(component().graIncrements(writer, kernel, 0, tP))


_SGPR = re.compile(r"s\d+|s\[sgpr\w+(\+\d+)*\]")
_VGPR = re.compile(r"v\d+|v\[vgpr\w+(\+\d+)*\]")
_LITERAL = re.compile(r"0x[0-9a-f]+|\d+")
# Each opcode maps to its number of sources and its result for one lane. SCC is handled in _run.
_OPS = {
    "s_mov_b32": (1, lambda a: a),
    "s_cmov_b32": (1, lambda a: a),
    "s_and_b32": (2, lambda a, b: a & b),
    "s_mul_i32": (2, lambda a, b: (a * b) & U32),
    "s_mul_hi_u32": (2, lambda a, b: (a * b) >> 32),
    "v_mov_b32": (1, lambda a: a),
    "v_mul_lo_u32": (2, lambda a, b: (a * b) & U32),
    "v_mul_hi_u32": (2, lambda a, b: (a * b) >> 32),
    "v_readfirstlane_b32": (1, lambda a: a),
}


def _run(asm, registers, symbols):
    """Run the emitted text for one uniform lane and return the register file.

    A source is a register that already holds a value, a 32-bit literal, or a
    product of literals and assembler ``symbols``. Anything else raises.
    """
    regs = dict(registers)
    scc = None

    def read(operand, line):
        if _SGPR.fullmatch(operand) or _VGPR.fullmatch(operand):
            assert operand in regs, f"'{line}' reads {operand}, which nothing has written"
            return regs[operand]
        value = 1
        for factor in operand.split("*"):
            assert factor in symbols or _LITERAL.fullmatch(factor), f"unknown operand in '{line}'"
            value *= symbols[factor] if factor in symbols else int(factor, 0)
        return value & U32

    for line in asm.splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        op, _, rest = line.partition(" ")
        dst, *srcs = [x.strip() for x in rest.split(",")]
        assert op in _OPS and len(srcs) == _OPS[op][0], f"emulator does not model: {line}"
        scalar = op.startswith("s_") or op == "v_readfirstlane_b32"
        assert (_SGPR if scalar else _VGPR).fullmatch(dst), f"unexpected destination: {line}"
        if op == "v_readfirstlane_b32":
            assert _VGPR.fullmatch(srcs[0]), f"unexpected source: {line}"
        result = _OPS[op][1](*(read(s, line) for s in srcs))
        if op == "s_cmov_b32":
            assert scc is not None, f"'{line}' reads SCC, which nothing has set"
            if not scc:
                continue
        regs[dst] = result
        if op == "s_and_b32":
            scc = result != 0
    return regs


def _step(asm, tc, depthU, stride=None, gsu=None):
    """(upper, lower) word of ``GlobalReadIncs{tc}`` after running ``asm``.

    The registers hold lda / ldb and the GSU argument, as a kernel receives them.
    ``None`` leaves a register unwritten, so a sequence that reads it fails.
    An operand with the unit-stride symbol has no stride register, and a persistent
    kernel has no GSU argument. The symbols are those the kernel prologue sets.
    """
    registers = {}
    symbols = {"DepthU": depthU}
    if stride is None:
        symbols["constStride%sL" % tc] = 1
    else:
        registers[str(sgpr("Stride%sL" % tc))] = stride
    if gsu is not None:
        registers[str(sgpr("GSU"))] = gsu
    out = _run(asm, registers, symbols)
    return out[str(vgpr("GlobalReadIncs%s+0+1" % tc))], out[str(vgpr("GlobalReadIncs%s+0+0" % tc))]


def _wrong_steps(asm, tc, unitStride, depthU, nbytes, gsuValues, countMask=0x0FFF):
    """Cases in which the emitted pair is not the Python product ``stride * split * DepthU * bytes``."""
    wrong = []
    for stride in [None] if unitStride else STRIDES:
        for gsu in gsuValues:
            split = 1 if gsu is None or gsu & GSUC else gsu & countMask
            want = (stride or 1) * split * depthU * nbytes
            upper, lower = _step(asm, tc, depthU, stride, gsu)
            if (upper, lower) != (want >> 32, want & U32):
                wrong.append("stride %s, GSU %s: step %#x, want %#x"
                             % (stride, gsu if gsu is None else hex(gsu), upper << 32 | lower, want))
    return wrong


def _report(wrong):
    return f"{len(wrong)} wrong, first: " + "; ".join(wrong[:4])


def _gsu_values(countMask, flagBits):
    """Split counts with every combination of GSUC and the other flag bits of the argument."""
    flags = [0]
    for bit in (GSUC,) + tuple(flagBits):
        flags += [f | bit for f in flags]
    return [count | f for count in (1, 2, 255, 2047, 4095, 16383) if count <= countMask for f in flags]


_rng = random.Random(64)
STRIDES = [1, 2, 4098, 8192, 65794, (1 << 24) - 1, 1 << 24, (1 << 24) + 1,
           (1 << 31) - 1, 1 << 31, (1 << 31) + 1, U32 - 1, U32]
STRIDES += [_rng.getrandbits(_rng.randint(2, 32)) or 1 for _ in range(8)]

# With KernArgsVersion >= 3 the split count is bits 0..11. Bits 12 and 13 (non-temporal A and B)
# and 14 (round-robin work-group mapping) are flags.
GSU_V3 = _gsu_values(0x0FFF, (0x4000, 0x2000, 0x1000))

# layout, UseInitialStridesAB, tensor, True when the L stride is the unit-stride symbol
OPERANDS = [
    pytest.param("NN", False, "A", False, id="NN-A-lda"),
    pytest.param("NN", False, "B", True, id="NN-B-unit"),
    pytest.param("TT", False, "A", True, id="TT-A-unit"),
    pytest.param("TT", False, "B", False, id="TT-B-ldb"),
    pytest.param("NN", True, "B", False, id="NN-B-initial-stride"),
    pytest.param("TT", True, "A", False, id="TT-A-initial-stride"),
]
# DepthU, bytes per element
SHAPES = [
    pytest.param(32, 8, id="fp64-DU32"),
    pytest.param(64, 4, id="fp32-DU64"),
    pytest.param(24, 4, id="fp32-DU24"),
    pytest.param(16, 16, id="complex-fp64-DU16"),
    pytest.param(1024, 16, id="complex-fp64-DU1024"),
]


@pytest.fixture(autouse=True)
def _gfx942():
    ri = rocIsa.getInstance()
    ri.init((9, 4, 2), cxx_compiler())
    ri.setKernel((9, 4, 2), 64)


@pytest.mark.parametrize("depthU,nbytes", SHAPES)
@pytest.mark.parametrize("layout,initialStrides,tc,unitStride", OPERANDS)
def test_step_is_the_64bit_product(layout, initialStrides, tc, unitStride, depthU, nbytes):
    asm = _emit(_kernel(layout, depthU, initialStrides=initialStrides), tc, nbytes)
    wrong = _wrong_steps(asm, tc, unitStride, depthU, nbytes, GSU_V3)
    assert not wrong, _report(wrong)


# For each split count, the smallest lda whose step reaches 4 GiB (fp64, DepthU 32, plain A).
@pytest.mark.parametrize("component", [pytest.param(None, id="entry-point"), pytest.param(GSUOn, id="component")])
@pytest.mark.parametrize("lda,split", [(1 << 24, 1), (8192, 2048), (4098, 4095), (65794, 255)])
def test_first_step_past_4GiB(lda, split, component):
    asm = _emit(_kernel("NN", 32), "A", 8, component)
    below, reached = (lda - 1) * split * 32 * 8, lda * split * 32 * 8
    assert below < 1 << 32 <= reached
    assert _step(asm, "A", 32, lda - 1, split) == (0, below)
    assert _step(asm, "A", 32, lda, split) == (1, reached - (1 << 32))


# The count field of the GSU argument, and the flag bits outside it, per argument layout.
@pytest.mark.parametrize("argsVersion,scaleAlphaVec,countMask,flagBits", [
    pytest.param(3, 0, 0x0FFF, (0x4000, 0x2000, 0x1000), id="args-v3"),
    pytest.param(2, 0, 0x3FFF, (0x4000,), id="args-v2"),
    pytest.param(3, 5, 0x07FF, (0x4000, 0x2000, 0x1000, 0x0800), id="device-scalar-alpha"),
])
@pytest.mark.parametrize("depthU,nbytes", [(32, 8), (1024, 16)])
def test_split_count_and_flag_bits(argsVersion, scaleAlphaVec, countMask, flagBits, depthU, nbytes):
    kernel = _kernel("NN", depthU, argsVersion=argsVersion, scaleAlphaVec=scaleAlphaVec)
    asm = _emit(kernel, "A", nbytes)
    wrong = _wrong_steps(asm, "A", False, depthU, nbytes, _gsu_values(countMask, flagBits), countMask)
    assert not wrong, _report(wrong)


# A persistent kernel (GlobalSplitU 0) has no GSU argument, so the step is stride * DepthU * bytes.
@pytest.mark.parametrize("component", [pytest.param(None, id="entry-point"), pytest.param(GSUOff, id="component")])
@pytest.mark.parametrize("layout,initialStrides,tc,unitStride", OPERANDS)
def test_persistent_step_is_the_64bit_product(layout, initialStrides, tc, unitStride, component):
    asm = _emit(_kernel(layout, 32, globalSplitU=0, initialStrides=initialStrides), tc, 8, component)
    wrong = _wrong_steps(asm, tc, unitStride, 32, 8, [None])
    assert not wrong, _report(wrong)


# Without s_mul_hi_u32 the 64-bit product is formed in two scratch VGPRs.
@pytest.mark.parametrize("globalSplitU", [1, 0])
@pytest.mark.parametrize("tc,layout", [("A", "NN"), ("B", "TT")])
def test_step_without_scalar_mul_hi(tc, layout, globalSplitU):
    asm = _emit(_kernel(layout, 32, globalSplitU=globalSplitU), tc, 8, hasSMulHi=False)
    assert "v_mul_hi_u32" in asm
    assert "s_mul_hi_u32" not in asm
    wrong = _wrong_steps(asm, tc, False, 32, 8, GSU_V3 if globalSplitU else [None])
    assert not wrong, _report(wrong)
