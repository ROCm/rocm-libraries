# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU test for the end address of a flat-load kernel's tail-loop read guard.

A ``BufferLoad: False`` kernel masks each tail-loop read whose address is at or
past an end address (``v_cmpx_lt_u64 address, end``). The end has to be the
first byte past the last element of the matrix the work group reads,

    base + bytes * (batch * batch stride + 1 + sum over the matrix indices of (size - 1) * stride)

where ``batch`` is the batch index of the work group, which its read addresses
are built from as well.

The batch stride of a single batch must not matter. The host passes it as
32 bits and does not check it. Unset, it is 0, and 2^32 elements or more arrive
truncated. An end of ``batches * batch stride`` then lies at or near the base
and masks every tail read, the ones the result needs included. One batch is
batch 0, so its stride drops out.

The end must not lie past the matrix either. The tail loop issues the reads
of a whole DepthU slab, the slices at or past K included. For an operand that
its tile index leads, those are whole columns behind the last one. For an
operand that K leads, they are the rows K.. of every column, inside the matrix
in the earlier columns and behind it in the last. A slice behind the matrix can
still lie inside ``leading dimension * columns`` or, in a batch that is not the
last, inside the tensor. Behind an end that far out a read can reach memory the
caller does not own, and a wide load can start below the end and run past it.

The tests emit the end computation, run the emitted instructions through a
one-lane emulator of just the opcodes it uses, and compare the 64-bit result
with Python integers. They do so for the sequence alone, on every index order
of A and B, and for the guard of whole kernels, with the registers bound by
their kernel argument names.
"""

import random
import re
from collections import namedtuple
from types import SimpleNamespace

import pytest

from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit

U32 = 0xFFFFFFFF
U64 = 0xFFFFFFFFFFFFFFFF
# The operand's address is above 4 GiB, with a low word close enough to 2^32 for
# every end to carry into the high word.
BASE = 0x7F12_FFFF_F000

_SET = re.compile(r"\.set\s+(\w+)\s*,\s*(\S+)$")
_REGISTER = re.compile(r"([sv])(?:(\d+)|\[([^\]:]+)(?::([^\]]+))?\])$")
_LITERAL = re.compile(r"-?(?:0[xX][0-9a-fA-F]+|\d+)$")
# Number of registers each opcode writes.
_OPCODES = {"s_mov_b32": 1, "s_mov_b64": 2, "s_sub_u32": 1, "s_add_u32": 1, "s_addc_u32": 1,
            "s_mul_i32": 1, "s_mul_hi_u32": 1, "s_lshl_b64": 2, "v_mov_b32": 1}


class _Lane:
    """One lane of the opcodes the end computation uses, with their GCN semantics.

    A register operand resolves to its number through ``symbols`` (the ``.set`` names of
    the kernel), so every spelling of a register is that register. Reading a register
    nothing has written, reading the carry before an instruction has produced it, and an
    opcode that is not in ``_OPCODES`` all raise.
    """

    def __init__(self, symbols, sgprs):
        self.symbols = symbols
        self.reg = {"s": dict(sgprs), "v": {}}
        self.read_from = {"s": set(), "v": set()}
        self.written = {"s": set(), "v": set()}
        self.scc = None

    def number(self, expr):
        """Value of a sum of integers and ``.set`` names."""
        total = 0
        for term in expr.split("+"):
            term = term.strip()
            total += int(term, 0) if _LITERAL.match(term) else self.symbols[term]
        return total

    def operand(self, text):
        """(bank, first register, registers) of a register operand, or the value of an immediate."""
        match = _REGISTER.match(text)
        if not match:
            return self.number(text)
        bank, plain, first, last = match.groups()
        first = int(plain) if plain is not None else self.number(first)
        if last is None:
            return bank, first, 1
        assert self.number(last) == first + 1, f"not a register pair: {text}"
        # The assembler refuses a 64-bit scalar operand that starts on an odd register.
        assert bank == "v" or first % 2 == 0, f"misaligned 64-bit scalar operand: {text}"
        return bank, first, 2

    def read(self, operand, registers=1):
        if isinstance(operand, int):
            return operand & (U64 if registers == 2 else U32)
        bank, first, count = operand
        assert count == registers, f"operand of {count} register(s) where {registers} are read"
        self.read_from[bank].update(range(first, first + count))
        value = self.reg[bank][first]
        return value | self.reg[bank][first + 1] << 32 if count == 2 else value

    def write(self, operand, value):
        bank, first, count = operand
        for i in range(count):
            self.reg[bank][first + i] = (value >> (32 * i)) & U32
            self.written[bank].add(first + i)

    def pair(self, bank, first):
        return self.reg[bank][first] | self.reg[bank][first + 1] << 32

    def step(self, line):
        op, _, rest = line.partition(" ")
        if op not in _OPCODES:
            raise AssertionError(f"emulator does not model: {line}")
        dst, *srcs = [self.operand(text.strip()) for text in rest.split(",")]
        assert isinstance(dst, tuple) and dst[0] == op[0] and dst[2] == _OPCODES[op], line
        if op in ("s_mov_b32", "v_mov_b32"):
            self.write(dst, self.read(srcs[0]))
        elif op == "s_mov_b64":
            # Inline constants only, because how a 32-bit literal widens is not modelled.
            assert isinstance(srcs[0], int) and (-16 <= srcs[0] <= 64 or srcs[0] == U64), line
            self.write(dst, self.read(srcs[0], 2))
        elif op == "s_sub_u32":
            a, b = map(self.read, srcs)
            self.write(dst, a - b)
            self.scc = int(b > a)
        elif op in ("s_add_u32", "s_addc_u32"):
            a, b = map(self.read, srcs)
            if op == "s_addc_u32":
                assert self.scc is not None, f"carry read before it was produced: {line}"
                a += self.scc
            self.write(dst, a + b)
            self.scc = int(a + b > U32)
        elif op == "s_mul_i32":
            a, b = map(self.read, srcs)
            self.write(dst, a * b)
        elif op == "s_mul_hi_u32":
            a, b = map(self.read, srcs)
            self.write(dst, (a * b) >> 32)
        else:  # s_lshl_b64
            value = (self.read(srcs[0], 2) << (self.read(srcs[1]) & 63)) & U64
            self.write(dst, value)
            self.scc = int(value != 0)


def _run(lines, symbols, sgprs):
    """Run emitted text for one lane and return the lane."""
    lane = _Lane(symbols, sgprs)
    for line in lines:
        line = line.strip()
        if line.startswith("/*") and line.endswith("*/"):
            continue
        line = line.split("//")[0].strip()
        if line:
            lane.step(line)
    return lane


# A request holds what a kernel is given, that is sizes, leading dimensions, the batch
# strides as they arrive in their 32-bit registers, and the stride of the first index of A
# and B (1 unless the problem type has UseInitialStridesAB).
Request = namedtuple("Request", "m n k batches lda ldb strideA strideB first", defaults=(1,))

LAYOUTS = {"NN": (False, False), "NT": (False, True), "TN": (True, False), "TT": (True, True)}


def _problem_type(layout, batched=True, initialStrides=False):
    from tensilelite.SolutionStructs.Problem import ProblemType

    transposeA, transposeB = LAYOUTS[layout]
    return ProblemType({"OperationType": "GEMM", "DataType": "d", "TransposeA": transposeA,
                        "TransposeB": transposeB, "Batched": batched,
                        "UseInitialStridesAB": initialStrides}, False)


def _dimensions(problemType, tc, req):
    """(index, size, stride) of each dimension of operand tc, in the operand's index order.

    The free indices of a GEMM are M and N, the summation index is K and the batch index
    counts the batches. Dimension j of an operand has the host's stride j, which is 1 (or
    the initial stride), the leading dimension or the batch stride.
    """
    free, summation = problemType["IndicesFree"], problemType["IndicesSummation"]
    size = {free[0]: req.m, free[1]: req.n, summation[0]: req.k}
    size.update({index: req.batches for index in problemType["IndicesBatch"]})
    first = req.first if problemType["UseInitialStridesAB"] else 1
    strides = (first, getattr(req, "ld" + tc.lower()), getattr(req, "stride" + tc))
    return [(index, size[index], stride)
            for index, stride in zip(problemType["IndexAssignments" + tc], strides)]


def _batches(problemType, req):
    """The batch indices that the work groups of a request have."""
    return range(req.batches) if problemType["IndicesBatch"] else (0,)


def _end(problemType, tc, req, batch):
    """Elements from the operand's address to one past the last element of the matrix of
    ``batch``. The matrix starts ``batch`` batch strides in and holds every index but the batch."""
    return 1 + sum(batch * stride if index in problemType["IndicesBatch"] else (size - 1) * stride
                   for index, size, stride in _dimensions(problemType, tc, req))


# ---------------------------------------------------------------------------
# The emitted sequence alone, from a minimal writer
# ---------------------------------------------------------------------------


def _writer(problemType):
    """A KernelWriterAssembly with only what flatReadEnd reads, which is the problem type, the
    index characters, the capabilities, the register pools and the operand addresses."""
    from rocisa.enum import RegisterType
    from rocisa.register import RegisterPool
    from tensilelite.Common import INDEX_CHARS
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    ri = use_isa("gfx950", 64)
    indexChars = list(INDEX_CHARS)
    for position in ("0", "1"):  # as KernelWriter names the two tile indices
        index = problemType["Index" + position]
        indexChars[index] = position + indexChars[index]
    writer = KernelWriterAssembly.__new__(KernelWriterAssembly)
    writer.states = SimpleNamespace(kernel={"ProblemType": problemType}, indexChars=indexChars,
                                    asmCaps=ri.getAsmCaps(), regCaps=ri.getRegCaps())
    writer.sgprPool = RegisterPool(0, RegisterType.Sgpr, False)
    writer.vgprPool = RegisterPool(0, RegisterType.Vgpr, False)
    writer.sgprs = {"Address" + tc: writer.sgprPool.checkOutAligned(2, 2, "Address" + tc, False)
                    for tc in "AB"}
    return writer


def _in_use(pool):
    return pool.size() - pool.available()


class _Sequence:
    """The text flatReadEnd emits for one operand, and the registers it names.

    Every register a kernel has for the operand gets a number of its own. These are the size
    of each matrix index, the work group's index of each batch index (``sgprWorkGroup<index>``,
    as the read addresses use it) and the strides. The batch count is left out, because the
    end of a work group's matrix does not depend on it, and reading it raises.
    """

    def __init__(self, problemType, tc, elementBytes):
        self.problemType, self.tc = problemType, tc
        writer = _writer(problemType)
        self.symbols = {}
        self.address = writer.sgprs["Address" + tc]
        self.sizes, self.groups, self.strides = {}, {}, {}
        for index in problemType["IndexAssignments" + tc]:
            if index in problemType["IndicesBatch"]:
                self.groups[index] = self._define(writer, "sgprWorkGroup%u" % index)
            else:
                self.sizes[index] = self._define(writer, self._name(writer.sizeRef(index)))
            stride = writer.strideRef(tc, index)
            if writer.isConstUnitStride(stride):
                self.symbols[stride] = 1  # the kernel's ".set constStride.., 1"
            else:
                self.strides[index] = self._define(writer, self._name(stride))
        tP = {"tensorChar": tc, "isA": tc == "A", "ia": problemType["IndexAssignments" + tc],
              "tileIdx": problemType["Index01" + tc], "bpeGR": elementBytes}
        with writer.allocTmpSgpr(2, tag="end") as end:
            self.end = end.idx
            held = _in_use(writer.sgprPool)
            self.lines = str(writer.flatReadEnd({"ProblemType": problemType}, tP, end.idx)).splitlines()
            assert _in_use(writer.sgprPool) == held, "flatReadEnd kept a scratch register"
        self.inputs = {self.address, self.address + 1, *self.sizes.values(), *self.groups.values(),
                       *self.strides.values()}

    @staticmethod
    def _name(operand):
        return re.fullmatch(r"s\[(\w+)\]", str(operand)).group(1)

    def _define(self, writer, name):
        self.symbols[name] = writer.sgprPool.checkOut(1, name)
        return self.symbols[name]

    def run(self, req, batch=0):
        sgprs = {self.address: BASE & U32, self.address + 1: BASE >> 32}
        for index, size, stride in _dimensions(self.problemType, self.tc, req):
            if index in self.groups:
                sgprs[self.groups[index]] = batch
            else:
                sgprs[self.sizes[index]] = size
            if index in self.strides:
                sgprs[self.strides[index]] = stride
            else:
                assert stride == 1
        lane = _run(self.lines, self.symbols, sgprs)
        assert {r: lane.reg["s"][r] for r in sgprs} == sgprs, "the sequence changed an input register"
        return lane


def _sequence_end(layout, tc, elementBytes, req, batch=0, **problem):
    sequence = _Sequence(_problem_type(layout, **problem), tc, elementBytes)
    return sequence.run(req, batch).pair("s", sequence.end)


# Two 2 x 1 matrices with one element of padding between them (batch stride 3).
_PADDED = Request(m=2, n=2, k=1, batches=2, lda=2, ldb=2, strideA=3, strideB=3)


def _requests():
    """Requests whose operands end below 2^64 bytes on every layout, so no exact end wraps."""
    unset = Request(m=8, n=1, k=17, batches=1, lda=8, ldb=17, strideA=0, strideB=0)
    packed = unset._replace(n=3, strideA=136, strideB=51)
    requests = [
        unset,
        unset._replace(strideA=U32, strideB=U32),
        unset._replace(k=536_870_913, ldb=536_870_913, strideA=8, strideB=536_870_913),
        packed._replace(batches=2),
        packed._replace(batches=3, strideA=1136, strideB=1051),
        packed._replace(batches=3, strideA=0, strideB=0),
        packed._replace(batches=3, strideA=5, strideB=7),
        _PADDED,
        Request(m=8, n=1 << 20, k=1 << 20, batches=1, lda=U32, ldb=U32, strideA=7, strideB=9),
        Request(m=64, n=64, k=33, batches=1, lda=1 << 20, ldb=1 << 20, strideA=1 << 26, strideB=1 << 26),
        Request(m=1, n=1, k=1, batches=1, lda=0, ldb=0, strideA=U32, strideB=U32, first=5),
        Request(m=U32, n=U32, k=U32, batches=1, lda=1 << 20, ldb=3, strideA=1, strideB=2, first=3),
        Request(m=5, n=7, k=9, batches=4, lda=1 << 20, ldb=1 << 21, strideA=U32, strideB=U32 - 1, first=2),
    ]
    rng = random.Random(0x2A2)
    for _ in range(60):
        sizeBits = rng.randint(1, 32)
        strideBits = rng.randint(0, min(32, 56 - sizeBits))
        m, n, k = (rng.getrandbits(sizeBits) or 1 for _ in range(3))
        batches = rng.choice([1, 1, 2, 3, 4])
        # One batch gets whatever the register happens to hold, several get an exact stride.
        strideA, strideB = (rng.getrandbits(32 if batches == 1 else rng.randint(0, 32)) for _ in range(2))
        requests.append(Request(m=m, n=n, k=k, batches=batches, lda=rng.getrandbits(strideBits),
                                ldb=rng.getrandbits(strideBits), strideA=strideA, strideB=strideB,
                                first=rng.randint(1, 7)))
    return requests


@pytest.mark.parametrize("tc", ["A", "B"])
@pytest.mark.parametrize("initialStrides", [False, True], ids=["unit-stride", "initial-strides"])
@pytest.mark.parametrize("batched", [True, False], ids=["batched", "not-batched"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_sequence_ends_one_past_the_last_element_of_the_work_groups_matrix(layout, batched, initialStrides, tc):
    problemType = _problem_type(layout, batched, initialStrides)
    wrong = []
    for elementBytes in (4, 8, 16):
        sequence = _Sequence(problemType, tc, elementBytes)
        for req in _requests():
            for batch in _batches(problemType, req):
                lane = sequence.run(req, batch)
                want = BASE + elementBytes * _end(problemType, tc, req, batch)
                got = lane.pair("s", sequence.end)
                if got != want:
                    wrong.append(f"{elementBytes} bytes, {req}, batch {batch}: "
                                 f"got base+{got - BASE}, want base+{want - BASE}")
        # The sequence may write the destination pair and two scratch registers, none an input.
        scratch = lane.written["s"] - {sequence.end, sequence.end + 1}
        assert len(scratch) == 2 and not scratch & sequence.inputs
        assert not lane.written["v"]
    assert not wrong, f"{len(wrong)} wrong, first: " + "; ".join(wrong[:3])


# Each id maps to (layout, operand, element bytes, request, batch of the work group,
# bytes from the operand's address to the end).
_UNSET = Request(m=8, n=1, k=17, batches=1, lda=8, ldb=17, strideA=0, strideB=0)
_WIDE = _UNSET._replace(k=1 << 20, lda=U32, strideA=U32 - 1)
_K_LED = Request(m=64, n=64, k=33, batches=1, lda=1 << 20, ldb=1 << 20, strideA=1 << 26, strideB=1 << 26)
CASES = {
    # hipblasLtMatmul leaves the batch stride of a single batch unset, that is 0.
    "unset-batch-stride": ("NN", "A", 8, _UNSET, 0, 8 * (8 + 16 * 8)),
    "unset-batch-stride-B": ("NN", "B", 8, _UNSET, 0, 8 * 17),
    # lda * K = 2^32 + 8 elements, so the batch stride register holds 8.
    "truncated-batch-stride": ("NN", "A", 8, _UNSET._replace(k=536_870_913, ldb=536_870_913, strideA=8), 0,
                               (32 << 30) + 64),
    "garbage-batch-stride": ("NN", "A", 8, _UNSET._replace(strideA=U32, strideB=U32), 0, 8 * (8 + 16 * 8)),
    # A leading dimension far above the rows. The end is past 2^52 bytes, and it is the
    # last element's, not leading dimension * columns.
    "wide-leading-dimension-fp32": ("NN", "A", 4, _WIDE, 0, 4 * (8 + ((1 << 20) - 1) * U32)),
    "wide-leading-dimension-fp64": ("NN", "A", 8, _WIDE, 0, 8 * (8 + ((1 << 20) - 1) * U32)),
    "wide-leading-dimension-16-bytes": ("NN", "A", 16, _WIDE, 0, 16 * (8 + ((1 << 20) - 1) * U32)),
    # K leads the operand and the leading dimension exceeds K, so rows K.. of the last column
    # lie inside leading dimension * columns but past the last element.
    "k-led-plain-B": ("NN", "B", 8, _K_LED, 0, 8 * ((64 - 1) * (1 << 20) + 33)),
    "k-led-transposed-A": ("TT", "A", 8, _K_LED, 0, 8 * ((64 - 1) * (1 << 20) + 33)),
}
# Several batches. The matrix of batch b starts b strides in and is 136 elements long. The
# stride is exact and is the matrix extent (packed), larger (spaced), or 0 (every batch at
# the same address).
CASES.update({
    f"three-batches-{name}-batch-{batch}": (
        "NN", "A", 8, _UNSET._replace(batches=3, strideA=stride), batch, 8 * (batch * stride + 136))
    for name, stride in (("packed", 136), ("spaced", 1136), ("broadcast", 0)) for batch in range(3)
})
# One element of padding between two 2 x 1 matrices, for an operand its tile index leads.
# The matrix of batch 0 ends 2 elements in, though the tensor is 5 elements long.
CASES.update({
    f"padded-batches-{tc}-batch-{batch}": (layout, tc, 4, _PADDED, batch, 4 * (batch * 3 + 2))
    for layout, tc in (("NN", "A"), ("NT", "B")) for batch in range(2)
})


@pytest.mark.parametrize("case", sorted(CASES))
def test_sequence_end_of_a_request(case):
    layout, tc, elementBytes, req, batch, want = CASES[case]
    assert want == elementBytes * _end(_problem_type(layout), tc, req, batch)
    assert _sequence_end(layout, tc, elementBytes, req, batch) - BASE == want


def test_wide_leading_dimension_ends_past_2_to_the_52():
    wide = [case[-1] for name, case in CASES.items() if name.startswith("wide-leading-dimension")]
    assert len(wide) == 3 and min(wide) > 1 << 52


def test_guard_masks_the_rows_past_k_of_the_last_column():
    """fp64 NN with M = N = 64, K = 33 and ldb = 2^20. B(row, column) is at row + column * ldb."""
    end = _sequence_end("NN", "B", 8, _K_LED)

    def address(row, column):
        return BASE + 8 * (row + column * _K_LED.ldb)

    assert address(32, 63) < end  # the last element is read
    assert address(33, 63) >= end and address(34, 63) >= end  # the tail's slices at or past K are not
    assert address(34, 62) < end  # inside the matrix, so read and then discarded by the tail's K mask


def _wide_tail_loads(rows, k, ld, batchStride, batch, depthU, width):
    """(slice, offset in elements of its first element) of each load the tail loop issues in
    the work group of ``batch``, for an operand its tile index leads.

    The tail loads the whole DepthU slab that holds the slices after the last full slab,
    ``width`` elements along the tile dimension per load. graShift moves a load back to end
    at the last row, which takes ``width`` rows. With fewer, its unsigned ``rows - width``
    wraps and the loads run past the rows. Selection keeps such a request from the kernel
    (test_selection_requires_the_rows_of_a_wide_load).
    """
    assert rows >= width, "a request the kernel is not selected for"
    slab = k // depthU * depthU
    firstRows = sorted({min(row, rows - width) for row in range(0, rows, width)})
    return [(l, batch * batchStride + row + l * ld) for l in range(slab, slab + depthU) for row in firstRows]


@pytest.mark.parametrize("req, depthU, width", [
    pytest.param(_PADDED, 4, 2, id="padded-batches"),
    pytest.param(_UNSET._replace(n=8, batches=3, lda=8, ldb=8, strideA=136, strideB=136), 16, 4, id="packed"),
    pytest.param(_UNSET._replace(n=8, batches=3, lda=11, ldb=11, strideA=191, strideB=191), 16, 4, id="spaced"),
    pytest.param(_UNSET._replace(n=8, batches=3, lda=8, ldb=8, strideA=0, strideB=0), 16, 2, id="broadcast"),
    pytest.param(_UNSET._replace(n=8, batches=3, lda=8, ldb=8, strideA=64, strideB=64), 16, 4, id="overlapping"),
])
@pytest.mark.parametrize("layout, tc", [("NN", "A"), ("NT", "B")], ids=["plain-A", "transposed-B"])
def test_a_wide_tail_load_starts_past_the_end_or_ends_below_it(layout, tc, req, depthU, width):
    """With a leading dimension of at least the rows and rows of at least the load width, in
    every batch a load of a slice below K lies below the end, and a load of a slice at or past
    K starts at or past it."""
    problemType = _problem_type(layout)
    (tileIndex, rows, _), (_, k, ld), (_, _, batchStride) = _dimensions(problemType, tc, req)
    assert tileIndex == problemType["Index01" + tc] and k == req.k and ld >= rows
    sequence = _Sequence(problemType, tc, 4)
    for batch in range(req.batches):
        end, rest = divmod(sequence.run(req, batch).pair("s", sequence.end) - BASE, 4)
        assert rest == 0
        for l, start in _wide_tail_loads(rows, k, ld, batchStride, batch, depthU, width):
            if l < k:
                assert start + width <= end, f"batch {batch}, slice {l}: a read the result needs is masked"
            else:
                assert start >= end, f"batch {batch}, slice {l}: read at element {start}, the matrix ends at {end}"


# ---------------------------------------------------------------------------
# The guard of whole kernels
# ---------------------------------------------------------------------------

KERNEL_LAYOUTS = ("NN", "TT")  # between them, every index order of A and of B


def _flat_params(iim, layout):
    """A flat-load fp64 gfx950 kernel with a tail loop."""
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa, mi = gfxToIsa("gfx950"), [16, 16, 4, 1, 1, 2, 2, 2, 2]
    transposeA, transposeB = LAYOUTS[layout]
    problemType = {
        "OperationType": "GEMM", "DataType": "d", "DestDataType": "d", "ComputeDataType": "d",
        "HighPrecisionAccumulate": False, "TransposeA": transposeA, "TransposeB": transposeB,
        "UseBeta": True, "Batched": True, "UseBias": 0,
    }
    params = {
        "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": [16, 16, 1],
        "WavefrontSize": 64, "DepthU": 16, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1,
        "1LDSBuffer": 0, "GlobalSplitU": 1, "BufferLoad": False, "SourceSwap": False,
    }
    params.update(matrixInstructionToMIParameters(mi, isa, params["WavefrontSize"], problemType,
                                                  params["WorkGroup"], iim))
    return params


@pytest.fixture(scope="module")
def flat_kernels(gp_gfx950, gfx950_iim, assembler):
    """The emitted kernels, as a dict of layout to (solution, assembly text)."""
    from emit_test_helpers import emit_asm

    kernels = {}
    for layout in KERNEL_LAYOUTS:
        sol, asm = emit_asm(gfx950_iim, assembler, _flat_params(gfx950_iim, layout))
        assert asm is not None, f"the {layout} kernel was rejected"
        assert not sol["BufferLoad"] and not sol["NoTailLoop"]
        kernels[layout] = (sol, asm)
    return kernels


def _guard(asm, tc):
    """Operand tc's tail-loop guard in a kernel's text. Returns the ``.set`` symbols in force,
    the lines that compute the end, the first VGPR of the pair the reads are compared with,
    and the first SGPR of the pair EXEC is restored from after each read."""
    lines = asm.splitlines()
    start = lines.index(f"/* Tail global read {tc} */")
    symbols = {}
    for line in lines[:start]:
        match = _SET.match(line.split("//")[0].strip())
        if not match:
            continue
        try:
            symbols[match.group(1)] = _Lane(symbols, {}).number(match.group(2))
        except KeyError:  # UNDEF, or built on a name that is
            symbols.pop(match.group(1), None)
    compare = re.compile(rf"v_cmpx_lt_u64 vcc, v\[vgprGlobalReadAddr{tc}\+\d+:[^\]]+\], v\[(\d+):(\d+)\]")
    compares = [(i, compare.match(line)) for i, line in enumerate(lines)]
    compares = [(i, match) for i, match in compares if match]
    assert compares, f"no guarded tail read of {tc}"
    first, match = compares[0]
    assert first > start and int(match.group(2)) == int(match.group(1)) + 1
    # Every tail read of the operand is compared with the same end.
    assert {m.group(1) for _, m in compares} == {match.group(1)}
    restore = re.match(r"s_or_saveexec_b64 vcc, s\[(\d+):\d+\]", lines[first + 2])
    assert restore, lines[first + 2]
    return symbols, lines[start + 1:first], int(match.group(1)), int(restore.group(1))


def _kernel_guard(problemType, asm, tc, req, batch):
    """Run the guard of operand tc for a request, in the work group of ``batch``, and return
    the lane and the first VGPR of the end."""
    symbols, lines, end, restore = _guard(asm, tc)
    sgprs = {symbols["sgprSizesSum"]: req.k}
    for i, size in enumerate((req.m, req.n, req.batches)):
        sgprs[symbols["sgprSizesFree"] + i] = size
    for i, word in enumerate((BASE & U32, BASE >> 32)):
        sgprs[symbols["sgprAddress" + tc] + i] = word
    for index in problemType["IndicesBatch"]:
        sgprs[symbols["sgprWorkGroup%u" % index]] = batch
    # The host passes the strides of dimensions 1.. (0.. with UseInitialStridesAB).
    skipped = 0 if problemType["UseInitialStridesAB"] else 1
    for i, (_, _, stride) in enumerate(_dimensions(problemType, tc, req)[skipped:]):
        sgprs[symbols["sgprStrides" + tc] + i] = stride
    lane = _run(lines, symbols, sgprs)
    assert {r: lane.reg["s"][r] for r in sgprs} == sgprs, "the guard changed a kernel argument"
    assert lane.pair("s", restore) == U64, "EXEC would not be restored to all lanes"
    return lane, end


def _kernel_end(problemType, asm, tc, req, batch):
    """The end the kernel's guard compares operand tc's tail reads with."""
    lane, end = _kernel_guard(problemType, asm, tc, req, batch)
    return lane.pair("v", end)


@pytest.mark.parametrize("tc", ["A", "B"])
@pytest.mark.parametrize("layout", KERNEL_LAYOUTS)
def test_kernel_guard_ends_one_past_the_last_element_of_the_work_groups_matrix(flat_kernels, layout, tc):
    solution, asm = flat_kernels[layout]
    problemType = solution["ProblemType"]
    wrong = []
    for req in _requests():
        if req.first != 1:
            continue  # the kernel's problem type has unit first strides
        for batch in _batches(problemType, req):
            want = BASE + 8 * _end(problemType, tc, req, batch)
            got = _kernel_end(problemType, asm, tc, req, batch)
            if got != want:
                wrong.append(f"{req}, batch {batch}: got base+{got - BASE}, want base+{want - BASE}")
    assert not wrong, f"{len(wrong)} wrong, first: " + "; ".join(wrong[:3])


@pytest.mark.parametrize("case", sorted(name for name, (layout, _, elementBytes, _, _, _) in CASES.items()
                                        if layout in KERNEL_LAYOUTS and elementBytes == 8))
def test_kernel_guard_end_of_a_request(flat_kernels, case):
    layout, tc, _, req, batch, want = CASES[case]
    solution, asm = flat_kernels[layout]
    assert _kernel_end(solution["ProblemType"], asm, tc, req, batch) - BASE == want


@pytest.mark.parametrize("tc", ["A", "B"])
@pytest.mark.parametrize("layout", KERNEL_LAYOUTS)
def test_kernel_guard_takes_the_batch_of_its_work_group(flat_kernels, layout, tc):
    """The guard multiplies the batch stride by the work group's batch index, as the read
    addresses do, and does not read the batch count."""
    solution, asm = flat_kernels[layout]
    problemType = solution["ProblemType"]
    symbols, lines, _, _ = _guard(asm, tc)
    batchCount = symbols["sgprSizesFree"] + 2
    batchStride = ("s", symbols["sgprStrides" + tc] + 1, 1)
    workGroup = ("s", symbols["sgprWorkGroup2"], 1)
    lane, _ = _kernel_guard(problemType, asm, tc, _PADDED, 1)
    assert batchCount not in lane.read_from["s"], "the guard reads the batch count"
    parser = _Lane(symbols, {})
    byBatchStride = []
    for line in lines:
        code = line.split("//")[0].strip()
        if re.match(r"[sv]_mul", code):
            sources = [parser.operand(text.strip()) for text in code.partition(" ")[2].split(",")][1:]
            if batchStride in sources:
                byBatchStride.append(sources)
    assert byBatchStride and all(workGroup in sources for sources in byBatchStride)


@pytest.mark.parametrize("tc", ["A", "B"])
@pytest.mark.parametrize("layout", KERNEL_LAYOUTS)
def test_selection_requires_the_rows_of_a_wide_load(flat_kernels, layout, tc):
    """A load of an operand that its tile index leads is as wide as the kernel's read vector, and
    graShift clamps its first row to the unsigned ``rows - width``. With fewer rows than the
    width nothing is clamped and the loads leave the matrix. The library keeps such a request
    from the kernel. LeadingFree0SizesGreaterOrEqual (M, for A) and
    LeadingFree1SizesGreaterOrEqual (N, for B) hold the read vector width of an operand its
    tile index leads, else 1."""
    from tensilelite.Common import INDEX_CHARS
    from tensilelite.Contractions import ProblemPredicate, ProblemType as LibraryProblemType

    solution, asm = flat_kernels[layout]
    problemType = solution["ProblemType"]
    width = solution["GlobalReadVectorWidth" + tc] if problemType["TLU" + tc] else 1
    # The kernel's tail loads are that wide, so the address moves on by as many elements.
    address = rf"v\[vgprGlobalReadAddr{tc}\+0\+0\]"
    step = re.search(rf"^v_add_co_u32 {address}, vcc, {address}, (\d+)",
                     asm.split(f"/* Tail global read {tc} */")[1], re.M)
    assert int(step.group(1)) == 8 * width
    # Its shift clamps the tile offset to the rows minus that width.
    tile = INDEX_CHARS[problemType["Index01" + tc]]
    assert re.search(rf"^s_sub_u32 s\d+, s\[sgprSize{tile}\], {width}\s+// edge = ", asm, re.M)
    # The library selects the kernel only for at least that many rows.
    predicates = ProblemPredicate.CompoundPredicates(
        getattr(solution, "_state", solution), LibraryProblemType.FromOriginalState(problemType.state))
    minimum = {predicate.tag: predicate.value for predicate in predicates}
    assert minimum["LeadingFree%uSizesGreaterOrEqual" % "AB".index(tc)] == width
    assert width > 1 or not problemType["TLU" + tc]
