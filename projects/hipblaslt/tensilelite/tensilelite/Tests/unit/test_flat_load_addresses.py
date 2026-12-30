# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The addresses a kernel without buffer loads reads, traced on the CPU.

A kernel with ``BufferLoad: False`` serves operands whose byte offsets pass 4 GiB. Most tests
emit such a kernel for gfx950 and trace every wave of every work-group of a request twice
(flat_load_trace), once with a small reference layout that has room behind its rows and
columns and once with the layout under test. The oracle is flat_load_request's, and that
module states what it requires.

A difference is a wrong address, a wrong lane mask or another path through the kernel. The
other address tests check one layout alone, a whole launch of it or, for the matrix of almost
2^32 rows, its last work-group. The diagnostic tests check the tracer and the form of the
generated code. They are separate from the address assertions.
"""

import contextlib
import io
from itertools import product

import pytest

from emit_test_helpers import emit_asm
from flat_load_request import (Gemm, Matrix, differential, kernel_arguments, launch_problem, launch_traces, split,
                               trace, wave_elements, work_groups)
from flat_load_trace import Kernel

pytestmark = pytest.mark.unit

# Each name maps to what differs from fp64, DepthU 32, not transposed, automatic split.
_KERNELS = {
    "fp64 NN": {},
    "fp64 TN": {"transpose_a": True},
    "fp64 NT": {"transpose_b": True},
    "fp64 TT": {"transpose_a": True, "transpose_b": True},
    "fp32 NN, split 1": {"data_type": "s", "depth_u": 16, "GlobalSplitU": 1},
    "fp64 NN, DepthU 16": {"depth_u": 16},
    "fp64 NN, split 4": {"GlobalSplitU": 4},
    "fp64 NN, coalesced split": {"GlobalSplitU": 4, "GlobalSplitUCoalesced": True},
    "fp64 NN, persistent": {"StreamK": 3},
}
# Kernels the flat path does not serve, each with the message Solution prints when it refuses one.
_REFUSABLE = {
    "fp64 NN, coalesced split": "BufferLoad=0 does not support GlobalSplitUCoalesced",
    "fp64 NN, persistent": "BufferLoad=0 does not support a persistent TileProcessingStrategy",
}
_A, _B, _C, _D, _WORKSPACE = 0x100000001000, 0x500000002000, 0x900000003000, 0xD00000004000, 0xF00000005000


def _parameters(iim, data_type="d", depth_u=32, transpose_a=False, transpose_b=False, **more):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

    isa, mi = gfxToIsa("gfx950"), [16, 16, 4, 1, 1, 2, 2, 2, 2]
    problem = {
        "OperationType": "GEMM", "DataType": data_type, "DestDataType": data_type, "ComputeDataType": data_type,
        "HighPrecisionAccumulate": False, "TransposeA": transpose_a, "TransposeB": transpose_b, "UseBeta": True,
        "Batched": True, "UseBias": 0,
    }
    parameters = {
        "ProblemType": problem, "ISA": isa, "MatrixInstruction": mi, "WorkGroup": [16, 16, 1], "WavefrontSize": 64,
        "DepthU": depth_u, "KernelLanguage": "Assembly", "PrefetchGlobalRead": 1, "1LDSBuffer": 0,
        "GlobalSplitU": -1, "BufferLoad": False, "SourceSwap": False,
    }
    parameters.update(more)
    parameters.update(matrixInstructionToMIParameters(mi, isa, 64, problem, parameters["WorkGroup"], iim))
    return parameters


@pytest.fixture(scope="module")
def emitted(gp_gfx950, gfx950_iim, assembler):
    """Return (solution, kernel) for a name, each kernel emitted once. The kernel is None when
    Solution refuses the parameters, and ``refusals[name]`` is then what Solution printed."""
    cache = {}

    def emit(name):
        if name not in cache:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                solution, text = emit_asm(gfx950_iim, assembler, _parameters(gfx950_iim, **_KERNELS[name]))
            assert text is not None or name in _REFUSABLE, "Solution refuses %s: %s" % (name, printed.getvalue())
            cache[name] = solution, None if text is None else Kernel(text)
            emit.refusals[name] = printed.getvalue()
        return cache[name]

    emit.refusals = {}
    return emit


def _gemm(name, m, n, k, lda=None, ldb=None, stride_a=None, stride_b=None, room=0, **more):
    """The request (m, n, k) for the kernel ``name``. By default the leading dimensions equal the
    rows and the batches are packed. ``room`` adds spare rows and columns to A and B, so that
    what lies behind the rows of a column is not an element of the next column and what lies
    behind a matrix is not an element of the next batch."""
    transpose_a, transpose_b = (_KERNELS[name].get(key, False) for key in ("transpose_a", "transpose_b"))
    (rows_a, columns_a), (rows_b, columns_b) = ((k, m) if transpose_a else (m, k)), ((n, k) if transpose_b else (k, n))
    lda, ldb = lda or rows_a + room, ldb or rows_b + room
    return Gemm(m, n, k,
                Matrix(_A, lda, lda * (columns_a + room) if stride_a is None else stride_a),
                Matrix(_B, ldb, ldb * (columns_b + room) if stride_b is None else stride_b),
                Matrix(_C, m, m * n), Matrix(_D, m, m * n),
                transpose_a=transpose_a, transpose_b=transpose_b, workspace=_WORKSPACE, **more)


def _reference(name, m, n, k, **more):
    """The reference layout of a request. It is small, with a tile of room behind the rows and
    the columns of A and B, so that each of its addresses names one (batch, column, row)."""
    return _gemm(name, m, n, k, room=64, **more)


def _assert_same_reads(emitted, name, tested, **options):
    """Assert that every wave of every work-group reads with ``tested`` what it reads with the
    reference layout of the same request. No wave may leave its matrices, and the lanes that are
    on in the reference launch must read every element of A and of B, the tail included. Returns
    the reference layout and the traces of its launch."""
    solution, kernel = emitted(name)
    reference = _reference(name, tested.m, tested.n, tested.k, batches=tested.batches, split=tested.split)
    assert work_groups(solution, reference) == work_groups(solution, tested)
    traces = {}
    for group, wave in product(range(work_groups(solution, reference)), range(kernel.waves)):
        problem, (traces[group, wave], _) = differential(kernel, solution, reference, tested, group, wave, **options)
        assert problem is None, "work-group %d, wave %d: %s" % (group, wave, problem)
    problem = launch_problem(kernel, solution, reference, traces)
    assert problem is None, "the reference launch: %s" % problem
    return reference, traces


def _assert_launch_reads_every_element(emitted, name, gemm):
    """Assert that the launch of ``gemm`` has no problem (``launch_problem``). Returns its traces."""
    solution, kernel = emitted(name)
    traces = launch_traces(kernel, solution, gemm)
    problem = launch_problem(kernel, solution, gemm, traces)
    assert problem is None, problem
    return traces


def _slabs(emitted, name, gemm, traces):
    """The slabs of K in which each work-group of the launch of ``gemm`` reads elements of A, sorted."""
    solution, kernel = emitted(name)
    index = 2 if gemm.transpose_a else 1   # the K index of an element (batch, column, row) of A
    return sorted(sorted({element[index] // solution["DepthU"] for wave in range(kernel.waves)
                          for element in wave_elements(kernel, gemm, traces[group, wave])["A"]})
                  for group in range(work_groups(solution, gemm)))


# ---- The start address -------------------------------------------------------------------------

@pytest.mark.parametrize("ld", [(1 << 28) + 5, (1 << 32) - 1])
def test_first_slab_of_every_wave(emitted, ld):
    """The first address of every lane is the product of offset and stride in 64 bits.

    K is one slab, which the prefetch reads, so no step is used. A leading dimension of
    2^28 + 5 puts a little over 2 GiB between columns, and 2^32 - 1 is the largest the host admits.
    """
    _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 64, 64, 32, lda=ld, ldb=ld))


def test_edge_tiles_shift_their_pointer(emitted):
    """Every work-group reads inside the matrix, at the elements it reads with small leading dimensions.

    M = N = 70 gives 2 x 2 tiles, the last of each dimension 6 wide, so the edge tiles shift
    their pointer.
    """
    _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 70, 70, 32, lda=(1 << 28) + 5, ldb=(1 << 28) + 5))


@pytest.mark.parametrize("k", [64, 65])
def test_two_batches(emitted, k):
    """The batch offset is a 64-bit product.

    With lda = 2^23 the second batch of A starts 2^23 * K elements (4 GiB and more) behind the
    first. With K = 65 the tail loop of each batch reads column 64 of its own A and row 64 of its
    own B, and nothing of the other batch.
    """
    _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 64, 64, k, batches=2, lda=1 << 23))


def test_last_tile_of_a_matrix_of_almost_2_to_the_32_rows(emitted):
    """The row offset of a lane is work-group * 64 + its offset in the tile, in 32 bits.

    M = 2^32 - 1 has 2^26 tiles, the last one 63 rows high. The last work-group reads rows
    2^32 - 64 to 2^32 - 2 of the 32 columns of A, and all of B. The largest leading dimension the
    host admits leaves no room for a reference layout. One slab without a tail reads no padding,
    so the elements are counted in this one layout.

    The host cannot launch this request, whose 2^34 work-items do not fit its launch dimensions.
    The test is about the arithmetic of the kernel.
    """
    m = (1 << 32) - 1
    gemm = _gemm("fp64 NN", m, 64, 32)
    solution, kernel = emitted("fp64 NN")
    last = work_groups(solution, gemm) - 1
    assert last == (1 << 26) - 1
    counts = [wave_elements(kernel, gemm, trace(kernel, solution, gemm, last, wave)) for wave in range(kernel.waves)]
    assert set().union(*(wave["A"] for wave in counts)) == set(product([0], range(32), range(m - 63, m)))
    assert sum((wave["B"] for wave in counts), start=type(counts[0]["B"])()) == dict.fromkeys(
        product([0], range(64), range(32)), 1)


def test_pointer_array_batch(emitted):
    """Each work-group reads the matrix that the pointer of its batch names, at the elements the
    strided reference batch reads.

    The three batches are arrays of matrix pointers (argument type 3). The matrices of an operand
    lie 2^28 + 64 bytes times 0, 2 and 5 behind the first, which no batch stride describes, and
    the strides the request states are those of packed batches. A kernel that adds a strided
    offset to the first pointer reads elsewhere. The batch offset of A is 2^32 + 0x1800 bytes and
    that of B twice as much, so each operand needs its own offset, both halves of it, and the
    lower half carries for the first batch and not for the others.
    """
    tested = _gemm("fp64 NN", 64, 64, 65, batches=3, pointer_arrays=0x7E0000000000, pointer_gap=(1 << 28) + 64,
                   batch_offset=(1 << 32) + 0x1800)
    assert (tested.offset("A"), tested.offset("B")) == ((1 << 32) + 0x1800, (1 << 33) + 0x3000)
    _assert_same_reads(emitted, "fp64 NN", tested, lines=False)


# ---- The loop step -----------------------------------------------------------------------------

@pytest.mark.parametrize("lda", [(1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1 << 32) - 1])
def test_plain_a_steps_by_its_leading_dimension(emitted, lda):
    """The second slab of A is read one step behind the first, also when the step does not fit 32 bits.

    The step of A is lda * DepthU * 8 bytes. That is 2^32 - 256 for lda = 2^24 - 1, 2^32 for
    2^24, 2^32 + 256 for 2^24 + 1 and 2^40 - 256 for 2^32 - 1.
    """
    _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 64, 64, 64, lda=lda))


def test_plain_b_steps_by_bytes(emitted):
    """K leads a plain B, so its step is DepthU * 8 bytes whatever ldb is."""
    _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 64, 64, 64, ldb=(1 << 28) + 5))


@pytest.mark.parametrize("name, lds", [("fp64 TN", ("lda", "ldb")), ("fp64 TT", ("lda",))])
def test_transposed_a_steps_by_bytes(emitted, name, lds):
    """An operand that K leads (a transposed A, a plain B) steps by DepthU * 8 bytes whatever its
    leading dimension is.

    The leading dimensions of those operands are 2^28 + 5 and the other is tight.
    """
    _assert_same_reads(emitted, name, _gemm(name, 64, 64, 64, **dict.fromkeys(lds, (1 << 28) + 5)))


@pytest.mark.parametrize("name, operand", [("fp64 NT", "A"), ("fp64 NT", "B"), ("fp64 TT", "B")])
def test_transposed_b_steps_by_its_leading_dimension(emitted, name, operand):
    """An operand that a free size leads (a plain A, a transposed B) steps by its leading
    dimension * DepthU * 8 bytes.

    With a leading dimension of 2^24 + 1 that is 2^32 + 256 bytes.
    """
    _assert_same_reads(emitted, name, _gemm(name, 64, 64, 64, **{"ld" + operand.lower(): (1 << 24) + 1}))


def test_single_precision_step(emitted):
    """The step of A in fp32 with DepthU 16 is lda * 16 * 4 bytes, which is 2^32 + 64 for
    lda = 2^26 + 1.
    """
    name = "fp32 NN, split 1"
    _assert_same_reads(emitted, name, _gemm(name, 64, 64, 32, lda=(1 << 26) + 1))


def test_last_work_group_steps(emitted):
    """The edge tile, whose pointer is shifted, steps like the first tile."""
    _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 70, 70, 64, lda=(1 << 24) + 1))


# ---- The split ---------------------------------------------------------------------------------

@pytest.mark.parametrize("lda", [(1 << 22) - 1, 1 << 22])
def test_automatic_split_multiplies_the_step(emitted, lda):
    """Each of the four work-groups of the automatic split reads its three slabs four slabs apart.

    On 64 compute units the host splits the 12 slabs of K = 384 over 4 work-groups. The step is
    lda * 4 * DepthU * 8 bytes, which is 2^32 - 1024 for lda = 2^22 - 1 and 2^32 for 2^22.
    """
    tested = _gemm("fp64 NN", 64, 64, 384, lda=lda)
    assert split(emitted("fp64 NN")[0], tested) == 4
    reference, traces = _assert_same_reads(emitted, "fp64 NN", tested)
    assert _slabs(emitted, "fp64 NN", reference, traces) == [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]]


@pytest.mark.parametrize("lda", [(1 << 22) - 1, 1 << 22])
def test_callers_split_multiplies_the_step(emitted, lda):
    """A caller's split (GemmTuning splitK) multiplies the step as the automatic one does.

    The caller's 4 takes the place of the automatic 2 for K = 256, which leaves two slabs for
    each work-group. The step is lda * 4 * DepthU * 8 bytes, which is 2^32 - 1024 for
    lda = 2^22 - 1 and 2^32 for 2^22.
    """
    solution = emitted("fp64 NN")[0]
    tested = _gemm("fp64 NN", 64, 64, 256, split=4, lda=lda)
    assert split(solution, _gemm("fp64 NN", 64, 64, 256)) == 2
    assert (split(solution, tested), work_groups(solution, tested)) == (4, 4)
    reference, traces = _assert_same_reads(emitted, "fp64 NN", tested)
    assert _slabs(emitted, "fp64 NN", reference, traces) == [[0, 4], [1, 5], [2, 6], [3, 7]]


def test_fixed_split_multiplies_the_step(emitted):
    """The host passes the kernel's own split of 4, so the step is lda * 4 * DepthU * 8 bytes, which
    is 2^32 for lda = 2^22.
    """
    name = "fp64 NN, split 4"
    tested = _gemm(name, 64, 64, 256, lda=1 << 22)
    assert split(emitted(name)[0], tested) == 4
    reference, traces = _assert_same_reads(emitted, name, tested)
    assert _slabs(emitted, name, reference, traces) == [[0, 4], [1, 5], [2, 6], [3, 7]]


def test_split_remainder_and_tail(emitted):
    """With a remainder, the work-groups of a split read different numbers of slabs and one of them
    reads the tail.

    K = 197 is six slabs and a tail of five over a caller's split of 4. Two work-groups read two
    slabs and two read one. The first of those two also reads the tail. With lda = 2^20 no step
    and no batch stride passes 2^32.
    """
    reference, traces = _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 64, 64, 197, split=4, lda=1 << 20))
    assert _slabs(emitted, "fp64 NN", reference, traces) == [[0, 4], [1, 5], [2, 6], [3]]


def test_fewer_slabs_than_parts_of_the_split(emitted):
    """With fewer slabs than parts of the split, the work-groups without a slab read nothing.

    K = 64 is two slabs for the four work-groups of a caller's split of 4. Two read a slab each
    and two read nothing. None reads behind K. Solution selection requires a K of at least 32 for
    each part of a split, so only a launch that skips it gives a kernel this request.
    """
    reference, traces = _assert_same_reads(emitted, "fp64 NN", _gemm("fp64 NN", 64, 64, 64, split=4, lda=1 << 20))
    assert _slabs(emitted, "fp64 NN", reference, traces) == [[], [], [0], [1]]


# ---- The tail loop -----------------------------------------------------------------------------

@pytest.mark.parametrize("name, lds", [("fp64 NN", ("lda",)), ("fp64 NT", ("lda", "ldb")), ("fp64 TT", ("ldb",))])
def test_tail_loop_of_an_operand_a_free_size_leads(emitted, name, lds):
    """The tail loop reads the last column of an operand that a free size leads (a plain A, a
    transposed B) and masks the columns behind it.

    K = 33 is one slab and a tail of one. The leading dimensions of those operands are 2^20 and
    the other is tight, so every offset and the batch stride 2^20 * 33 fit 32 bits.
    """
    _assert_same_reads(emitted, name, _gemm(name, 64, 64, 33, **dict.fromkeys(lds, 1 << 20)))


@pytest.mark.parametrize("name, operand", [("fp64 NN", "B"), ("fp64 TN", "A")])
def test_tail_loop_stays_inside_an_operand_the_summation_leads(emitted, name, operand):
    """In an operand that K leads (a plain B, a transposed A), the tail loop reads a whole slab of
    32 rows from row 32 on.

    With K = 33 and a leading dimension of 64, 31 rows more than K, there is no element of the
    operand behind row 32 of the last column, so those lanes are off. No size is near 32 bits.
    """
    _assert_same_reads(emitted, name, _gemm(name, 64, 64, 33, **{"ld" + operand.lower(): 64}))


@pytest.mark.parametrize("name, m, n, k, batches, padding", [
    ("fp64 NN", 2, 1, 1, 2, 1),               # a 2 x 1 A, whose tail loads are two elements wide
    ("fp64 NN", 64, 64, 33, 3, 3),
    ("fp64 TN", 64, 64, 33, 2, 5),
    ("fp32 NN, split 1", 64, 64, 17, 3, 3),   # tail loads of A four elements wide
])
def test_tail_loop_of_a_batch_stays_inside_its_matrix(emitted, name, m, n, k, batches, padding):
    """Every tail load of a batch, all of its bytes, stays inside the matrix of that batch, and no
    load of an element is masked.

    The tail loop reads a whole slab. With tight leading dimensions the matrices of A and of B lie
    ``padding`` elements apart (batch stride = the elements of a matrix + padding), so behind the
    matrix of the work-group's own batch lie the padding and the next batch.
    """
    packed = _gemm(name, m, n, k, batches=batches)
    tested = _gemm(name, m, n, k, batches=batches, stride_a=packed.a.batch_stride + padding,
                   stride_b=packed.b.batch_stride + padding)
    _assert_same_reads(emitted, name, tested)


@pytest.mark.parametrize("name, k", [("fp64 NN", 33), ("fp32 NN, split 1", 17)])
def test_batches_at_one_address(emitted, name, k):
    """With a batch stride of 0 for A and B every batch reads the same two matrices, and the tail
    loop masks none of their elements.

    Each work-group reads, in the one matrix, the elements it reads of its own batch in the
    reference.
    """
    _assert_same_reads(emitted, name, _gemm(name, 64, 64, k, batches=3, stride_a=0, stride_b=0))


def test_tail_guard_with_a_batch_stride_past_32_bits(emitted):
    """The tail loop reads the same elements with the same lanes as the reference when the batch
    stride does not fit 32 bits.

    With lda = ldb = 2^28 the batch stride of A and of B is 2^34 elements, which reaches the
    kernel as 0 (the host passes strides as uint32). K leads both operands, so no loop step
    passes 2^32, which keeps the truncated batch stride apart from a wrong step.
    """
    tested = _gemm("fp64 TN", 64, 64, 33, lda=1 << 28, ldb=1 << 28)
    assert tested.a.batch_stride == tested.b.batch_stride == 1 << 34
    _assert_same_reads(emitted, "fp64 TN", tested)


def test_tail_guard_of_a_plain_a_past_32_bits(emitted):
    """The tail guard of a plain A holds when the batch stride reaches the kernel as its low 32 bits.

    K = 81 is five slabs and a tail of one in fp32 with DepthU 16. With lda = 2^26 - 64 the step
    of A, 2^32 - 4096 bytes, fits 32 bits, and the batch stride of A, lda * 81 elements, does not.
    """
    name = "fp32 NN, split 1"
    tested = _gemm(name, 64, 64, 81, lda=(1 << 26) - 64)
    assert tested.a.batch_stride >> 32 == 1
    _assert_same_reads(emitted, name, tested)


@pytest.mark.parametrize("name", ["fp64 NN, DepthU 16", "fp32 NN, split 1"])
def test_tail_guard_without_a_batch_stride(emitted, name):
    """One batch never uses its batch stride, so with strides of 0, as for a caller that never set
    them, the reads are those of any other layout.
    """
    _assert_same_reads(emitted, name, _gemm(name, 8, 1, 17, stride_a=0, stride_b=0))


# ---- A whole launch of one layout --------------------------------------------------------------

@pytest.mark.parametrize("round_robin", [False, True])
def test_the_parts_of_a_split_read_disjoint_slabs(emitted, round_robin):
    """The parts of a tile read disjoint slabs that together are all of K, the same K of A and of B.

    M = 128 and K = 197 with a caller's split of 4 are 2 tiles x 4 parts, six slabs and a tail of
    five, with and without the round-robin bit in the kernel argument. With one tile of N both
    mappings give each part of a tile one work-group. Every element of A is read once (one tile
    of N) and every element of B twice (two tiles of M).
    """
    gemm = _reference("fp64 NN", 128, 64, 197, split=4, split_round_robin=round_robin)
    solution, kernel = emitted("fp64 NN")
    info = next(argument for argument in kernel.arguments if argument.name == "kernel info0")
    packed = int.from_bytes(kernel_arguments(kernel, solution, gemm)[info.offset:info.offset + 4], "little")
    assert (packed & 0xFFF, packed >> 14 & 1) == (4, int(round_robin))
    traces = _assert_launch_reads_every_element(emitted, "fp64 NN", gemm)
    assert _slabs(emitted, "fp64 NN", gemm, traces) == [[0, 4], [0, 4], [1, 5], [1, 5], [2, 6], [2, 6], [3], [3]]


def test_the_coalesced_split_reads_every_element_once(emitted):
    """With GlobalSplitUCoalesced each part of the split takes consecutive slabs.

    Either Solution refuses the kernel, because the flat start offset of a split ignores the
    coalesced bit, or its parts read every element of A and of B once, each part a run of
    consecutive slabs.
    """
    name = "fp64 NN, coalesced split"
    if emitted(name)[1] is None:
        assert _REFUSABLE[name] in emitted.refusals[name]
    else:
        gemm = _reference(name, 64, 64, 197)
        traces = _assert_launch_reads_every_element(emitted, name, gemm)
        assert all(slabs == list(range(slabs[0], slabs[0] + len(slabs)))
                   for slabs in _slabs(emitted, name, gemm, traces) if slabs)


def test_two_batches_of_several_tiles_read_every_element(emitted):
    """Every element of A is read once per tile of N and every element of B once per tile of M.

    Each work-group reads A and B of the same batch, and the tail loop reads the last K index.
    M = 128, N = 192 and two batches are 2 x 3 x 2 work-groups, for which the automatic split is
    1 on 64 compute units.
    """
    gemm = _reference("fp64 TN", 128, 192, 97, batches=2)
    solution = emitted("fp64 TN")[0]
    assert (split(solution, gemm), work_groups(solution, gemm)) == (1, 12)
    _assert_launch_reads_every_element(emitted, "fp64 TN", gemm)


# ---- Diagnostics of the tracer and of the form of the generated code ----------------------------

def _reads(emitted, name, gemm, group, wave, **options):
    solution, kernel = emitted(name)
    wave_trace = trace(kernel, solution, gemm, group, wave, **options)
    return wave_trace, [(read.line, read.addresses, read.active) for read in wave_trace.reads]


def test_both_entries_of_the_kernel_agree(emitted):
    """A loader that preloads the first arguments into SGPRs enters behind the compatibility
    prologue. Its reads are those of the kernel's entry.
    """
    gemm = _gemm("fp64 NN", 200, 200, 65, lda=1 << 20)
    symbol, preload = (_reads(emitted, "fp64 NN", gemm, 13, 2, entry=entry)[1] for entry in ("symbol", "preload"))
    assert symbol == preload and sum(sum(active) for _, _, active in symbol) > 64


@pytest.mark.parametrize("size, k, callers_split, groups", [(200, 384, 0, 64), (192, 288, 3, 27)])
def test_the_trace_does_not_depend_on_how_the_reciprocal_rounds(emitted, size, k, callers_split, groups):
    """The lines a wave runs and the addresses it reads are the same whichever neighbour of 1/x the
    hardware returns.

    The kernel divides work-group ids and loop counts through reciprocals, and every work-group is
    traced. With 4 x 4 tiles and an automatic split of 4 every divisor is a power of two, whose
    reciprocal is exact. With 3 x 3 tiles and a caller's split of 3 the work-group id is divided
    by 27 and by 3, and the loop count and the mapped work-group by 3. No lane mask is written
    while a lane is off, so the trace does not rest on what such a mask holds for that lane.
    """
    gemm = _gemm("fp64 NN", size, size, k, split=callers_split, lda=1 << 20)
    solution = emitted("fp64 NN")[0]
    assert (split(solution, gemm), work_groups(solution, gemm)) == (callers_split or 4, groups)
    for group in range(groups):
        first, nearest = _reads(emitted, "fp64 NN", gemm, group, 1)
        assert first.masks_under_partial_exec == 0 and {"v_rcp_iflag_f32", "v_rcp_f64"} <= set(first.mnemonics)
        assert any(any(active) for _, _, active in nearest)
        for rounding in ("below", "above"):
            other, reads = _reads(emitted, "fp64 NN", gemm, group, 1, reciprocal=rounding)
            assert (other.lines, reads) == (first.lines, nearest), (group, rounding)


@pytest.mark.parametrize("name", [name for name in sorted(_KERNELS) if name not in _REFUSABLE])
def test_the_upper_half_of_a_sum_takes_the_carry_of_its_lower_half(emitted, name):
    """No instruction between v_add_co_u32 of the lower half of an address and v_addc_co_u32 of its
    upper half writes VCC.

    The kernel may schedule other instructions between the two. This is a diagnostic of the form
    of the generated code, separate from the address assertions, and a kernel that forms its sums
    another way needs another check. Every wave of every work-group is traced with edge tiles, for
    K = 2 * DepthU + 1 in one batch and in two (start addresses, a loop step, the tail loop, the
    batch offset). Where the kernel splits, K is also 12 * DepthU + 1 with a split of 4. fp64 NN
    also runs three batches by pointer.
    """
    solution, kernel = emitted(name)
    k = 2 * solution["DepthU"] + 1
    requests = [_gemm(name, 70, 70, k, split=1), _gemm(name, 70, 70, k, split=1, batches=2)]
    if solution["GlobalSplitU"] != 1 and solution["_GlobalAccumulation"] == "MultipleBuffer":
        requests.append(_gemm(name, 70, 70, 12 * solution["DepthU"] + 1, split=4))
    if name == "fp64 NN":
        requests.append(_gemm(name, 70, 70, k, split=1, batches=3, pointer_arrays=0x7E0000000000,
                              pointer_gap=(1 << 28) + 64, batch_offset=256))
    for gemm in requests:
        for wave_trace in launch_traces(kernel, solution, gemm).values():
            assert wave_trace.mnemonics["v_addc_co_u32"] and wave_trace.stray_carries == []


@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_a_kernel_defines_every_register_it_names(emitted, name):
    """A register operand names its register through ``.set`` symbols, and the assembler refuses
    one that is not defined where it is used. The coalesced kernel is either refused by Solution,
    with the message in ``_REFUSABLE``, or defines what it names. The persistent kernel must be
    refused, because no test here can check a persistent launch."""
    kernel = emitted(name)[1]
    if kernel is None:
        assert _REFUSABLE[name] in emitted.refusals[name]
    else:
        assert name != "fp64 NN, persistent" and kernel.undefined == []
