# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A kernel without buffer loads serves a pointer-array batch (hipBLASLt's general batched mode).

For such a batch the host passes, as A and B, the address of an array of per-batch matrix
pointers, sets ArgType (the two top bits of the first kernel argument) to 3 and appends a
byte offset per operand, batchOffsetA and batchOffsetB, to the argument block. A buffer-load
kernel resolves this in computeLoadSrd. A flat-load kernel takes Address{A,B} as the matrix
base, adds batch x batch stride, and ends its tail-loop reads at Address + extent. So both
registers have to hold the batch's own matrix, and no batch stride, before the first read
address is formed.

The tests run the emitted instructions through a one-lane emulator of just the opcodes they
use, with the pointer arrays and the argument block as a small memory, and compare with
Python integers. They do so for the setup alone, from a minimal writer, and for the setup and
the tail-loop guard of whole kernels, with the kernels' own registers.
"""

import re
import struct
from itertools import product
from unittest.mock import MagicMock

import pytest

from emit_test_helpers import emit_asm
from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit

M32, M64 = (1 << 32) - 1, (1 << 64) - 1
_LANES = M64                     # mask of a wave of 64 lanes that are all on

# Where the request lives. Each address has a nonzero upper half. The pointer array of A
# crosses a 4 GiB boundary between its entries 1 and 2.
_KERNARG = 0x00007F0000002000
_ARRAY = {"A": 0x00007F12FFFFFFF0, "B": 0x00007F2000004000}
_OFFSET_ARG = {"A": 0x90, "B": 0x98}     # of batchOffsetA/B in the argument block of the sequence tests
_GENERAL_BATCHED, _STRIDED_BATCHED = 3, 0
# Internal flags above the low byte of sgpr ArgType. They are TDM wave parity, device scalar
# alpha and the host's pure-gemm bit (KernelWriter.cmpNamedArgTypeEq).
_FLAGS = (0, 1 << 8, 1 << 9, 1 << 29, 1 << 8 | 1 << 9 | 1 << 29)
# IndexAssignmentsA, IndexAssignmentsB of a batched GEMM. 0 and 1 are free, 2 is the batch, 3 the sum.
_LAYOUTS = {"NN": ([0, 3, 2], [3, 1, 2]), "TN": ([3, 0, 2], [3, 1, 2]),
            "NT": ([0, 3, 2], [1, 3, 2]), "TT": ([3, 0, 2], [1, 3, 2])}
# Alpha by compute type, as the words of its registers, for 1, the imaginary unit and -0.
_ONE = {"s": [0x3F800000], "d": [0, 0x3FF00000], "c": [0x3F800000, 0], "z": [0, 0x3FF00000, 0, 0]}
_IMAGINARY = {"c": [0, 0x3F800000], "z": [0, 0, 0, 0x3FF00000]}
_NEGATIVE_ZERO = {"s": [0x80000000], "d": [0, 0x80000000], "c": [0x80000000, 0], "z": [0, 0x80000000, 0, 0]}


def _matrix(tc, batch):
    """Address of the batch's matrix, above 4 GiB and for B close below a 4 GiB boundary."""
    if tc == "A":
        return 0x00007A0100000000 + batch * 0x0000000300000040
    return 0x00007B02FFFFF000 + batch * 0x0000000500000100


def _memory(offset_a, offset_b, offset_arg=None, batches=8):
    """Map of address to 64-bit value for both pointer arrays and the two batch offsets of the argument block."""
    offset_arg = offset_arg or _OFFSET_ARG
    memory = {_KERNARG + offset_arg["A"]: offset_a & M64, _KERNARG + offset_arg["B"]: offset_b & M64}
    for tc in "AB":
        for batch in range(batches):
            memory[_ARRAY[tc] + 8 * batch] = _matrix(tc, batch)
    return memory


# ---- the emulator ----------------------------------------------------------------------------

class _NoModel(AssertionError):
    pass


def _float(bits, words):
    return struct.unpack("<f" if words == 1 else "<d", struct.pack("<I" if words == 1 else "<Q", bits))[0]


def _run(text, symbols, registers, memory):
    """Run emitted scalar text for one wave whose lanes are all on.

    ``symbols`` maps a name of the text to its value (the number of a named SGPR, or a
    constant), ``registers`` an SGPR number to its 32-bit value, ``memory`` an address to the
    64-bit value a scalar load reads there. Returns (registers, addresses of the scalar loads,
    registers of loads not yet waited for).

    The semantics follow the instruction set. A scalar load is complete only after s_waitcnt
    lgkmcnt(0). Until then its destination is neither read nor written. The rule of the targets
    that replay a scalar load (they read its base again) is applied on every target. The base is
    disjoint from the destination and is not written before the wait. A line without a model
    raises.
    """
    registers = dict(registers)
    state = {"scc": 0, "vcc": 0}
    loading, replayed, loads = set(), set(), []

    def number(expression):
        total = 0
        for term in expression.split("+"):
            term = term.strip()
            if term.isdigit():
                total += int(term)
            elif term in symbols:
                total += symbols[term]
            else:
                raise _NoModel("unknown name %r" % term)
        return total

    def sgprs(operand):
        """SGPR numbers of ``s7``, ``s[name+1]`` or the pair ``s[a:a+1]``, or None for anything else."""
        match = re.fullmatch(r"s(\d+)|s\[([^\]]+)\]", operand)
        if not match:
            return None
        if match.group(1):
            return [int(match.group(1))]
        first, colon, last = match.group(2).partition(":")
        if not colon:
            return [number(first)]
        low, high = number(first), number(last)
        if high != low + 1:
            raise _NoModel("register range %s is not a pair" % operand)
        return [low, high]

    def read(operand, words=1):
        if operand == "vcc":
            return state["vcc"]
        numbers = sgprs(operand)
        if numbers is None:
            value = int(operand, 0) if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", operand) else number(operand)
            return value & (M32 if words == 1 else M64)
        if len(numbers) != words:
            raise _NoModel("%s is not %d register(s)" % (operand, words))
        if loading & set(numbers):
            raise AssertionError("%s is read before its scalar load was waited for" % operand)
        return sum(registers[n] << 32 * i for i, n in enumerate(numbers))

    def write(operand, value, words=1):
        if operand == "vcc":
            state["vcc"] = value & M64
            return
        numbers = sgprs(operand)
        if numbers is None or len(numbers) != words:
            raise _NoModel("%s is not a destination of %d register(s)" % (operand, words))
        if (loading | replayed) & set(numbers):
            raise AssertionError("%s is written while a scalar load that uses it is outstanding" % operand)
        for i, n in enumerate(numbers):
            registers[n] = value >> 32 * i & M32

    lines = []
    for line in text.splitlines():
        line = re.sub(r"/\*.*?\*/", "", line.split("//")[0]).strip()
        if line:
            lines.append(line)
    labels = {line[:-1]: index for index, line in enumerate(lines) if line.endswith(":")}

    pc, steps = 0, 0
    while pc < len(lines):
        line, pc, steps = lines[pc], pc + 1, steps + 1
        assert steps < 10000, "the emitted text does not end"
        if line.endswith(":"):
            continue
        op, _, rest = line.partition(" ")
        args = [arg.strip() for arg in rest.split(",")]
        if op in ("s_cbranch_scc0", "s_cbranch_scc1", "s_cbranch_vccnz") and len(args) == 1:
            taken = {"s_cbranch_scc0": not state["scc"], "s_cbranch_scc1": bool(state["scc"]),
                     "s_cbranch_vccnz": state["vcc"] != 0}[op]
            if taken:
                pc = labels[args[0]]
        elif op == "s_mov_b32" and len(args) == 2:
            write(args[0], read(args[1]))
        elif op == "s_mov_b64" and len(args) == 2 and args[1].isdigit() and int(args[1]) <= 64:
            write(args[0], int(args[1]), 2)      # an inline constant, the only source with a model
        elif op == "s_cmov_b32" and len(args) == 2:
            value = read(args[1])
            if state["scc"]:
                write(args[0], value)
        elif op in ("s_mul_i32", "s_mul_hi_u32") and len(args) == 3:
            product_ = read(args[1]) * read(args[2])
            write(args[0], product_ & M32 if op == "s_mul_i32" else product_ >> 32)
        elif op in ("s_add_u32", "s_addc_u32") and len(args) == 3:
            total = read(args[1]) + read(args[2]) + (state["scc"] if op == "s_addc_u32" else 0)
            write(args[0], total & M32)
            state["scc"] = total >> 32
        elif op == "s_sub_u32" and len(args) == 3:
            left, right = read(args[1]), read(args[2])
            write(args[0], left - right & M32)
            state["scc"] = int(right > left)
        elif op == "s_lshl_b64" and len(args) == 3:
            value = read(args[1], 2) << (read(args[2]) & 63) & M64
            write(args[0], value, 2)
            state["scc"] = int(value != 0)
        elif op in ("s_and_b32", "s_and_b64") and len(args) == 3:
            words = 1 if op == "s_and_b32" else 2
            value = read(args[1], words) & read(args[2], words)
            write(args[0], value, words)
            state["scc"] = int(value != 0)
        elif op in ("s_cmp_eq_u32", "s_cmp_eq_u64") and len(args) == 2:
            words = 1 if op == "s_cmp_eq_u32" else 2
            state["scc"] = int(read(args[0], words) == read(args[1], words))
        elif op in ("v_cmp_eq_f32", "v_cmp_eq_f64") and len(args) == 3:
            words = 1 if op == "v_cmp_eq_f32" else 2
            equal = _float(read(args[1], words), words) == float(args[2])
            write(args[0], _LANES if equal else 0, 2)
        elif op == "s_load_dwordx2" and len(args) == 3:
            destination, base = sgprs(args[0]), sgprs(args[1])
            if destination is None or base is None or len(destination) != 2 or len(base) != 2:
                raise _NoModel(line)
            assert not set(destination) & set(base), "%s: a scalar load into its own base" % line
            address = read(args[1], 2) + read(args[2]) & M64 & ~3
            assert address in memory, "%s: scalar load from 0x%x, which the request does not define" % (line, address)
            write(args[0], memory[address], 2)
            loads.append(address)
            loading.update(destination)
            replayed.update(base)
        elif op == "s_waitcnt" and args == ["lgkmcnt(0)"]:
            loading.clear()
            replayed.clear()
        else:
            raise _NoModel("the emulator does not model: %s" % line)
    return registers, loads, loading


def _pair(registers, low):
    return registers[low + 1] << 32 | registers[low]


# ---- the emitted setup, from a minimal writer ------------------------------------------------

# The register file of the sequence tests, numbered as a generated fp64 kernel numbers it.
_SYMBOLS = {
    "sgprKernArgAddress": 0, "sgprWorkGroup2": 4, "sgprArgType": 5, "sgprSizesSum": 27,
    "sgprAddressA": 28, "sgprAddressB": 30, "sgprStrideAK": 33, "sgprStrideBK": 35, "sgprAlpha": 36,
}
_FIRST_TEMPORARY = 40
_RESOLVED = {28, 29, 30, 31, 33, 35}     # Address{A,B} and the two batch strides


def _kernel(compute="d"):
    """What the setup reads of a flat-load kernel of a batched GEMM with user arguments."""
    from tensilelite.Common.DataType import DataType

    problemType = {
        "SupportUserArgs": True, "Batched": True, "GroupedGemm": False, "ComputeDataType": DataType(compute),
        "NumIndicesC": 3, "NumIndicesSummation": 1, "IndicesFree": [0, 1], "UseInitialStridesAB": False,
    }
    return {"ProblemType": problemType, "WavefrontSize": 64, "TileProcessingStrategy": "None", "BufferLoad": False}


def _writer(kernel):
    """A KernelWriterAssembly with what the general-batched setup reads, and a real SGPR pool."""
    from rocisa.enum import RegisterType
    from rocisa.register import RegisterPool
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriter import KernelWriter, StateValues
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    ri = use_isa("gfx950", kernel["WavefrontSize"])
    writer = object.__new__(KernelWriterAssembly)
    KernelWriter.__init__(writer, MagicMock(), DebugConfig())
    writer.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False)
    writer.sgprPool.add(_FIRST_TEMPORARY, 24, "temporaries")
    writer.sgprs = {}
    writer.states = StateValues(version=(9, 5, 0), kernel=kernel, kernelName="pointer_array")
    writer.states.indexChars = list("IJKLMNOPQRSTUVWXYZ")
    writer.states.archCaps, writer.states.asmCaps = ri.getArchCaps(), ri.getAsmCaps()
    writer.states.regCaps = ri.getRegCaps()
    writer.states.numSgprSizesSum = 1
    writer.states.batchOffsetAKernArgOffset = _OFFSET_ARG["A"]
    writer.states.batchOffsetBKernArgOffset = _OFFSET_ARG["B"]
    return writer


def _setup(kernel, layout="NN"):
    """What a flat-load kernel emits for a pointer-array batch before it forms a read address."""
    tensors = []
    for tc, indices, tile in zip("AB", _LAYOUTS[layout], (0, 1)):
        kernel["ProblemType"]["IndexAssignments" + tc] = indices
        tensors.append({"tensorChar": tc, "ia": indices, "tileIdx": tile})
    return _writer(kernel).graGeneralBatched(kernel, *tensors)


def _registers(arg_type, batch, alpha, k=64):
    registers = {number: 0xDEAD0000 + number for number in range(_FIRST_TEMPORARY + 24)}
    registers.update({
        0: _KERNARG & M32, 1: _KERNARG >> 32, 4: batch, 5: arg_type, 27: k,
        28: _ARRAY["A"] & M32, 29: _ARRAY["A"] >> 32, 30: _ARRAY["B"] & M32, 31: _ARRAY["B"] >> 32,
        33: 0x12345, 35: 0x6789A,
    })
    registers.update({36 + i: word for i, word in enumerate(alpha)})
    return registers


def _named(registers):
    """The registers a kernel names, which are all below the temporaries."""
    return {number: value for number, value in registers.items() if number < _FIRST_TEMPORARY}


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
@pytest.mark.parametrize("batch", [0, 1, 5])
@pytest.mark.parametrize("offset_a, offset_b", [
    pytest.param(0, 0, id="no-offset"),
    pytest.param(0x18, 0x7FF8, id="small-offset"),
    pytest.param((1 << 32) + 8, (1 << 33) + 0x10, id="offset-past-4GiB"),
    pytest.param(0xFFFFFFF8, 0x1000, id="carry-into-the-upper-half"),
])
def test_pointer_array_batch_reads_its_own_matrix(layout, batch, offset_a, offset_b):
    """With ArgType 3, Address{A,B} become pointer[batch] + batchOffset and the batch strides 0."""
    before = _registers(_GENERAL_BATCHED, batch, _ONE["d"])
    after, loads, loading = _run(str(_setup(_kernel("d"), layout)), _SYMBOLS, before, _memory(offset_a, offset_b))
    assert _pair(after, 28) == _matrix("A", batch) + offset_a
    assert _pair(after, 30) == _matrix("B", batch) + offset_b
    assert (after[33], after[35]) == (0, 0)
    # One entry of each pointer array and its batch offset are read, and nothing else.
    assert loads == [_ARRAY["A"] + 8 * batch, _KERNARG + _OFFSET_ARG["A"],
                     _ARRAY["B"] + 8 * batch, _KERNARG + _OFFSET_ARG["B"]]
    assert not loading, "a scalar load is still outstanding when the read addresses are formed"
    assert {number for number in _named(before) if after[number] != before[number]} <= _RESOLVED


@pytest.mark.parametrize("compute", sorted(_ONE))
@pytest.mark.parametrize("flags", _FLAGS)
def test_internal_flags_do_not_change_what_a_pointer_array_batch_reads(compute, flags):
    """Bits 8, 9 and 29 of sgpr ArgType are internal flags, and its low byte alone selects the mode."""
    for alpha in [_ONE[compute]] + ([_IMAGINARY[compute]] if compute in _IMAGINARY else []):
        before = _registers(_GENERAL_BATCHED | flags, 1, alpha)
        after, _, loading = _run(str(_setup(_kernel(compute))), _SYMBOLS, before, _memory(0x40, 0x80))
        assert _pair(after, 28) == _matrix("A", 1) + 0x40
        assert _pair(after, 30) == _matrix("B", 1) + 0x80
        assert (after[33], after[35]) == (0, 0)
        assert not loading


@pytest.mark.parametrize("compute", sorted(_ONE))
@pytest.mark.parametrize("arg_type, flags", list(product([_STRIDED_BATCHED], _FLAGS)) + [(1, 0), (2, 0)])
def test_strided_batch_keeps_its_arguments(compute, arg_type, flags):
    """Unless ArgType is 3, the matrix addresses and batch strides stay the arguments. No memory is read."""
    before = _registers(arg_type | flags, 5, _ONE[compute])
    # No memory at all, so a scalar load fails the run.
    after, loads, _ = _run(str(_setup(_kernel(compute))), _SYMBOLS, before, {})
    assert loads == []
    assert _named(after) == _named(before)


@pytest.mark.parametrize("compute", sorted(_ONE))
@pytest.mark.parametrize("unused", ["K == 0", "alpha == 0", "alpha == -0"])
def test_unused_contraction_does_not_read_the_pointer_arrays(compute, unused):
    """With K == 0 or alpha == 0 the host may pass no A and B at all, so nothing is dereferenced."""
    alpha = {"K == 0": _ONE[compute], "alpha == 0": [0] * len(_ONE[compute]),
             "alpha == -0": _NEGATIVE_ZERO[compute]}[unused]
    before = _registers(_GENERAL_BATCHED, 3, alpha, k=0 if unused == "K == 0" else 64)
    after, loads, _ = _run(str(_setup(_kernel(compute))), _SYMBOLS, before, {})
    assert loads == []
    assert (_pair(after, 28), _pair(after, 30)) == (_ARRAY["A"], _ARRAY["B"])


@pytest.mark.parametrize("change", [
    pytest.param({"SupportUserArgs": False}, id="no-user-arguments"),
    pytest.param({"Batched": False}, id="not-batched"),
    pytest.param({"GroupedGemm": True}, id="grouped"),
    pytest.param({"BufferLoad": True}, id="buffer-loads"),
    pytest.param({"TileProcessingStrategy": "DataParallel"}, id="persistent-data-parallel"),
    pytest.param({"TileProcessingStrategy": "StreamK"}, id="persistent-stream-k"),
])
def test_kernels_that_get_no_general_batched_setup(change):
    """A kernel that graGeneralBatched does not resolve emits nothing. The plain kernel emits the setup."""
    assert list(_setup(_kernel()).flatitems())
    kernel = _kernel()
    for key, value in change.items():
        (kernel["ProblemType"] if key in kernel["ProblemType"] else kernel)[key] = value
    assert list(_setup(kernel).flatitems()) == []


# ---- where the setup runs -------------------------------------------------------------------

class _Steps:
    """A writer for KernelWriter.setupNewTile whose every step is recorded and emits nothing.

    The predicates setupNewTile asks before a step are the real ones, so the steps are the kernel's.
    """

    def __init__(self):
        from types import SimpleNamespace

        self.calls = []
        self.states = SimpleNamespace(otherSummations=0, doShadowInit=2, unrollIdx=0, staggerUCode=False,
                                      IncLdsBufSwitch=False)
        self.do = {"executeToInitEnd": False}
        self.sgprs = {}

    def __getattr__(self, name):
        def step(*args, **kwargs):
            from rocisa.code import Module

            self.calls.append(name)
            return Module(name)
        return step

    def deferGL2PrefetchCalcAddr(self, kernel):
        from tensilelite.KernelWriter import KernelWriter

        return KernelWriter.deferGL2PrefetchCalcAddr(self, kernel)

    def deferSetupPastFirstTdm(self, kernel):
        from tensilelite.KernelWriter import KernelWriter

        return KernelWriter.deferSetupPastFirstTdm(self, kernel)

    def isTdmWaveSeparated(self, kernel):
        from tensilelite.KernelWriterAssembly import KernelWriterAssembly

        return KernelWriterAssembly.isTdmWaveSeparated(self, kernel)


def _steps_of_setup_new_tile(monkeypatch, buffer_load):
    """The steps the real KernelWriter.setupNewTile takes for a kernel with an L2 prefetch, in order."""
    import tensilelite.KernelWriter as kernel_writer
    from tensilelite.Component import Component

    writer = _Steps()
    monkeypatch.setattr(Component.GSU, "find", lambda _: writer)
    monkeypatch.setattr(kernel_writer.ClusterLoadTDM, "find", lambda _: None)
    problemType = {"Sparse": 0, "MXBlockA": 0, "MXBlockB": 0, "NumIndicesC": 3, "NumIndicesSummation": 1}
    kernel = {
        "ProblemType": problemType, "TileProcessingStrategy": "None", "BufferLoad": buffer_load, "PrefetchGL2": 1,
        "PrefetchGlobalRead": 0, "UseSubtileImpl": False, "EdgeType": "Branch", "DirectToLdsA": False,
        "DirectToLdsB": False, "enableTDMA": False, "enableTDMB": False, "enableTDMMetadata": False,
    }
    tensors = [{"tensorChar": tc, "tpsMetadata": None} for tc in "AB"]
    kernel_writer.KernelWriter.setupNewTile(writer, kernel, *tensors)
    assert writer.calls.count("gl2PrefetchCalcAddr") == 1 and writer.calls.count("graFinalOffsets") == 2
    return writer.calls


def test_setup_follows_the_l2_prefetch_and_precedes_the_offsets(monkeypatch):
    """The L2 prefetch resolves a pointer array from the arguments itself (gl2PrefetchCalcAddr), so it
    has to run before the setup changes them. The offsets and the base have to run after it. With
    buffer loads there is no such step, because the base is resolved with the buffer descriptor."""
    flat = _steps_of_setup_new_tile(monkeypatch, buffer_load=False)
    assert flat.count("graGeneralBatched") == 1
    setup = flat.index("graGeneralBatched")
    assert flat.index("gl2PrefetchCalcAddr") < setup < flat.index("graFinalOffsets") < flat.index("graAddresses")
    assert "graGeneralBatched" not in _steps_of_setup_new_tile(monkeypatch, buffer_load=True)


# ---- whole kernels ---------------------------------------------------------------------------

def _parameters(iim, data_type="d", depth_u=32, transpose_a=False, transpose_b=False, problem=None,
                mi=(16, 16, 4, 1, 1, 2, 2, 2, 2), **more):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa, mi = gfxToIsa("gfx950"), list(mi)
    problemType = {
        "OperationType": "GEMM", "DataType": data_type, "DestDataType": data_type, "ComputeDataType": data_type,
        "HighPrecisionAccumulate": False, "TransposeA": transpose_a, "TransposeB": transpose_b, "UseBeta": True,
        "Batched": True, "UseBias": 0,
    }
    problemType.update(problem or {})
    parameters = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": [16, 16, 1],
        "WavefrontSize": 64, "DepthU": depth_u, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1,
        "1LDSBuffer": 0, "GlobalSplitU": -1, "BufferLoad": False, "SourceSwap": False,
    }
    parameters.update(more)
    parameters.update(matrixInstructionToMIParameters(mi, isa, 64, problemType, parameters["WorkGroup"], iim))
    return parameters


# Each name maps to (layout, data type, what differs from fp64, DepthU 32, a 64 x 64 tile, not
# transposed, automatic split).
_FLAT_KERNELS = {
    "fp64 NN": ("NN", "d", {}),
    "fp64 TN": ("TN", "d", {"transpose_a": True}),
    "fp64 NT": ("NT", "d", {"transpose_b": True}),
    "fp32 TT, split 1": ("TT", "s", {"data_type": "s", "depth_u": 16, "GlobalSplitU": 1,
                                     "transpose_a": True, "transpose_b": True}),
    "fp64 NN, no prefetch": ("NN", "d", {"PrefetchGlobalRead": 0}),
    "complex fp64 NN": ("NN", "z", {"data_type": "z", "depth_u": 16, "mi": (16, 16, 4, 1, 1, 1, 1, 2, 2)}),
}
_OTHER_KERNELS = {
    "fp64 NN, buffer loads": ("NN", "d", {"BufferLoad": True}),
    "fp64 NN, no user arguments": ("NN", "d", {"problem": {"SupportUserArgs": False}}),
}
_MARKER = "global read addresses: general batched"
# The request of the whole-kernel tests is the third of four batches, with a tail loop (K = 45).
_SIZES = {0: 70, 1: 50, 2: 4, 3: 45}     # M, N, batches and K by index
_BATCH = 2
_LEADING = {"A": 1000, "B": 2000}
_BATCH_STRIDE = {"A": 0x12345, "B": 0x6789A}
_BATCH_OFFSET = {"A": (1 << 32) + 8, "B": 0x7FF8}


@pytest.fixture(scope="module")
def emitted(gp_gfx950, gfx950_iim, assembler):
    """A function from a kernel's name to its lines. Each kernel is emitted once."""
    cache = {}

    def emit(name):
        if name not in cache:
            more = (_FLAT_KERNELS.get(name) or _OTHER_KERNELS[name])[2]
            solution, text = emit_asm(gfx950_iim, assembler, _parameters(gfx950_iim, **more))
            assert text is not None, "Solution refuses %s" % name
            assert solution["BufferLoad"] == more.get("BufferLoad", False)
            cache[name] = text.splitlines()
        return cache[name]

    return emit


def _line(lines, pattern, start=0):
    """Index of the first line at or after ``start`` that holds ``pattern``. Fails if there is none."""
    for index in range(start, len(lines)):
        if re.search(pattern, lines[index]):
            return index
    raise AssertionError("the kernel holds no line matching %r from line %d on" % (pattern, start))


def _setup_lines(lines):
    """(first line, line behind) of the kernel's general-batched setup."""
    marked = [index for index, line in enumerate(lines) if _MARKER in line]
    assert len(marked) == 1, ("the kernel has no general-batched setup: for a pointer-array batch it reads "
                              "the pointer arrays as the matrices")
    return marked[0], _line(lines, r"/\* global read addresses: ", marked[0] + 1)


def _names(lines):
    """The value of every SGPR name and stride constant that ``lines`` set, from their .set lines in order."""
    names = {}
    for line in lines:
        match = re.match(r"\.set ((?:sgpr|constStride)\w+), ([\w+]+)\s*$", line)
        if not match:
            continue
        name, value = match.groups()
        if value == "UNDEF":
            names.pop(name, None)
        else:
            names[name] = sum(int(term) if term.isdigit() else names[term] for term in value.split("+"))
    return names


def _destination(line):
    """The first operand of an instruction line, which is what it writes."""
    code = line.split("//")[0].strip()
    return "" if code.startswith(".") else code.partition(" ")[2].split(",")[0].strip()


def _request(name, names, arg_type):
    """The SGPRs of the request, with every other register holding a value of its own."""
    registers = {index: 0xBEEF0000 + index for index in range(128)}
    registers.update({
        names["sgprKernArgAddress"]: _KERNARG & M32, names["sgprKernArgAddress"] + 1: _KERNARG >> 32,
        names["sgprWorkGroup2"]: _BATCH, names["sgprArgType"]: arg_type, names["sgprSizesSum"]: _SIZES[3],
    })
    registers.update({names["sgprSizesFree"] + index: _SIZES[index] for index in range(3)})
    for tc in "AB":
        registers.update({
            names["sgprAddress" + tc]: _ARRAY[tc] & M32, names["sgprAddress" + tc] + 1: _ARRAY[tc] >> 32,
            names["sgprStrides" + tc]: _LEADING[tc], names["sgprStrides" + tc] + 1: _BATCH_STRIDE[tc],
        })
    registers.update({names["sgprAlpha"] + i: word for i, word in enumerate(_ONE[_FLAT_KERNELS[name][1]])})
    return registers


def _kernel_memory(block):
    """The pointer arrays, and the batch offsets where the kernel's signature puts them."""
    # The setup's two loads from the argument block are batchOffsetA, then batchOffsetB behind it.
    offsets = [int(offset, 16) for offset in re.findall(
        r"^s_load_dwordx2 s\[\d+:\d+\], s\[sgprKernArgAddress:sgprKernArgAddress\+1\], (0x[0-9a-f]+)",
        "\n".join(block), flags=re.M)]
    assert len(offsets) == 2 and offsets[1] == offsets[0] + 8, offsets
    return _memory(_BATCH_OFFSET["A"], _BATCH_OFFSET["B"], dict(zip("AB", offsets)))


@pytest.mark.parametrize("name", sorted(_FLAT_KERNELS))
def test_flat_kernel_resolves_the_batch_before_it_forms_a_read_address(emitted, name):
    """The kernel's own setup, run with its own registers, and where it sits in the kernel."""
    lines = emitted(name)
    first, end = _setup_lines(lines)
    block = lines[first:end]
    for tc in "AB":
        # The masked ArgType test, then the load of the matrix address from the pointer array.
        load = _line(block, r"s_load_dwordx2 s\[sgprAddress%s:sgprAddress%s\+1\], s\[\d+:\d+\], 0\b" % (tc, tc))
        compare = max(index for index in range(load) if re.search(r"s_cmp_eq_u32 s\d+, 3\b", block[index]))
        assert re.search(r"s_and_b32 s\d+, s\[sgprArgType\], 0xff", block[compare - 1])
        assert re.search(r"s_cbranch_scc0 ", block[compare + 1])

    # Whatever takes the batch stride or the base of an operand comes after the setup.
    readers = {
        "the batch term of A": r"v_mul_lo_u32 v\d+, s\[sgprStrideAK\]",
        "the batch term of B": r"v_mul_lo_u32 v\d+, s\[sgprStrideBK\]",
        "the base of A": r"v_mov_b32 v\d+, s\[sgprAddressA\+0\]",
        "the base of B": r"v_mov_b32 v\d+, s\[sgprAddressB\+0\]",
        "the first read": r"global_load_\w+ v\[vgprG2L[AB]",
        "the tail-loop guard": r"/\* Tail global read A \*/",
    }
    for what, pattern in readers.items():
        assert _line(lines, pattern) >= end, "%s is formed before the batch is resolved" % what
    # Nothing after the setup writes these registers by name, and only the base move reads the address.
    for line in lines[end:]:
        assert not re.search(r"\bsgpr(Address[AB]|Strides?[AB]\w*)\b", _destination(line)), line
        if re.search(r"\bsgprAddress[AB]\b", line) and not line.startswith(".set"):
            assert re.match(r"v_mov_b32 v\d+, s\[sgprAddress[AB]\+[01]\]\s*(//.*)?$", line), line

    # The setup runs once. The whole kernel has one pointer-array load per operand, and no line from the
    # setup on names a label in front of the setup's end, other than one further down (inside the setup).
    for tc in "AB":
        assert sum(bool(re.match(r"s_load_dwordx2 s\[sgprAddress%s:" % tc, line)
                        and not re.search(r"s\[sgprKernArgAddress", line)) for line in lines) == 1
    code = [re.sub(r"/\*.*?\*/", "", line.split("//")[0]) for line in lines]
    defined = {match.group(1): index for index, line in enumerate(code)
               for match in [re.match(r"\s*(label_\w+):", line)] if match}
    for index in range(first, len(code)):
        for label in re.findall(r"\blabel_\w+\b(?!:)", code[index]):
            assert defined[label] > index or defined[label] >= end, "%s can run the setup again" % lines[index]

    # The kernel's own instructions and register numbers.
    names = _names(lines[:first])
    a, b = names["sgprAddressA"], names["sgprAddressB"]
    stride_a, stride_b = names["sgprStrideAK"], names["sgprStrideBK"]
    assert (stride_a, stride_b) == (names["sgprStridesA"] + 1, names["sgprStridesB"] + 1)
    alpha = _ONE[_FLAT_KERNELS[name][1]]
    inputs = {names["sgprKernArgAddress"], names["sgprKernArgAddress"] + 1, names["sgprWorkGroup2"],
              names["sgprArgType"], names["sgprSizesSum"], a, a + 1, b, b + 1, stride_a, stride_b}
    inputs |= {names["sgprAlpha"] + i for i in range(len(alpha))}
    code = "\n".join(line.split("//")[0] for line in block)
    temporaries = {int(n) for n in re.findall(r"\bs(\d+)\b", code)}
    temporaries |= {int(n) for pair in re.findall(r"\bs\[(\d+):(\d+)\]", code) for n in pair}
    assert temporaries and not temporaries & inputs

    def changed(before, after):
        return {index for index in before if after[index] != before[index]}

    # A pointer-array batch, with an internal flag set in ArgType.
    before = _request(name, names, _GENERAL_BATCHED | 1 << 9)
    after, loads, loading = _run("\n".join(block), names, before, _kernel_memory(block))
    assert _pair(after, a) == _matrix("A", _BATCH) + _BATCH_OFFSET["A"]
    assert _pair(after, b) == _matrix("B", _BATCH) + _BATCH_OFFSET["B"]
    assert (after[stride_a], after[stride_b]) == (0, 0)
    assert len(loads) == 4 and not loading
    assert changed(before, after) <= temporaries | {a, a + 1, b, b + 1, stride_a, stride_b}
    # A strided batch keeps every argument.
    before = _request(name, names, _STRIDED_BATCHED | 1 << 9)
    after, loads, _ = _run("\n".join(block), names, before, {})
    assert loads == [] and changed(before, after) <= temporaries


def _matrix_extent(name, tc):
    """Elements from the first to the last of one matrix of the request's operand, both included."""
    first, second, _ = _LAYOUTS[_FLAT_KERNELS[name][0]][tc == "B"]
    return 1 + (_SIZES[first] - 1) + (_SIZES[second] - 1) * _LEADING[tc]


@pytest.mark.parametrize("name", sorted(_FLAT_KERNELS))
def test_tail_loop_guard_of_a_pointer_array_batch_ends_at_its_own_matrix(emitted, name):
    """The tail loop masks a read at or past the end it computes from the operand's address, sizes
    and strides. For a pointer-array batch that is the end of the batch's own matrix, whatever
    batch count and batch stride arrive. The request is the third of four batches, with batch
    strides set."""
    lines = emitted(name)
    first, end = _setup_lines(lines)
    block = lines[first:end]
    element_bytes = {"s": 4, "d": 8, "z": 16}[_FLAT_KERNELS[name][1]]
    for tc in "AB":
        # From the section's start to the two moves of the end into the VGPR pair the reads are compared with.
        start = _line(lines, r"/\* Tail global read %s \*/" % tc, end)
        stop = _line(lines, r"^v_mov_b32 v\d+, s\d+", start)
        guard = lines[start:stop]
        names = _names(lines[:start])
        # The end is the extent added to the operand's Address register.
        address = names["sgprAddress" + tc]
        low = re.match(r"s_add_u32 s(\d+), s%d, s\1\b" % address, guard[-2])
        high = re.match(r"s_addc_u32 s(\d+), s%d, s\1\b" % (address + 1), guard[-1])
        assert low and high and int(high.group(1)) == int(low.group(1)) + 1, guard[-2:]
        assert [re.match(r"v_mov_b32 v\d+, s(\d+)", line).group(1) for line in lines[stop:stop + 2]] == [
            low.group(1), high.group(1)]

        resolved, _, _ = _run("\n".join(block), names, _request(name, names, _GENERAL_BATCHED), _kernel_memory(block))
        after, _, _ = _run("\n".join(guard), names, resolved, {})
        assert _pair(after, int(low.group(1))) == (_matrix(tc, _BATCH) + _BATCH_OFFSET[tc]
                                                   + element_bytes * _matrix_extent(name, tc))


def test_only_flat_kernels_of_a_user_arguments_problem_type_get_the_setup(emitted):
    """Buffer loads resolve the batch in computeLoadSrd, and without user arguments there is no ArgType."""
    # A matrix address loaded over the argument, or a batch stride cleared.
    in_place = (r"s_load_dwordx2 s\[sgprAddress[AB]:sgprAddress[AB]\+1\], s\[\d+:\d+\], 0\b"
                r"|s_cmov_b32 s\[sgprStride[AB]K\]")
    flat = emitted("fp64 NN")
    _setup_lines(flat)
    assert sum(bool(re.match(in_place, line)) for line in flat) == 4
    for name in sorted(_OTHER_KERNELS):
        lines = emitted(name)
        assert not any(_MARKER in line or re.match(in_place, line) for line in lines), name
    # The buffer-load twin resolves the batch into its buffer descriptor.
    twin = emitted("fp64 NN, buffer loads")
    for tc in "AB":
        _line(twin, r"s_load_dwordx2 s\[sgprSrd%s:sgprSrd%s\+1\], s\[\d+:\d+\], 0\b" % (tc, tc))
