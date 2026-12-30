# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The oracles of flat_load_request on the reads of a model kernel, without a generated one.

The model reads what GEMM needs and no more. It has tiles of 4 x 4, slabs of 4, fp64, nothing
transposed and one wave of 16 lanes for each work-group. Most tests doctor those reads the way
a wrong kernel would and require an oracle to refuse them. The others show what the oracles
accept and what they require of a request and of a kernel's interface.
"""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

import flat_load_request as request
from flat_load_request import Gemm, Matrix
from flat_load_trace import Argument, Read, Trace

pytestmark = pytest.mark.unit

_SOLUTION = {"MacroTile0": 4, "MacroTile1": 4, "DepthU": 4, "GlobalSplitU": 1}
_KERNEL = SimpleNamespace(waves=1, arguments=[Argument("A", 0, 8, "global_buffer", "f64"),
                                              Argument("B", 8, 8, "global_buffer", "f64")])
_A, _B = 0x100000000000, 0x500000000000


def _gemm(m, n, k, lda=None, ldb=None, **more):
    """A request with a slab of room behind the columns of A and of B and, unless a leading
    dimension is given, behind their rows."""
    lda, ldb = lda or m + 4, ldb or k + 4
    return Gemm(m, n, k, Matrix(_A, lda, lda * (k + 4)), Matrix(_B, ldb, ldb * (n + 4)),
                Matrix(0, m, m * n), Matrix(0, m, m * n), **more)


def _loads(gemm, group):
    """The loads of a work-group of the model, each (operand, [((batch, column, row), on) per lane]).

    There is a slab of A and a slab of B for each slab of K of its part of the split. A lane
    behind K is off.
    """
    tiles_m, tiles_n, parts = gemm.m // 4, gemm.n // 4, max(1, gemm.split)
    batch, rest = divmod(group, tiles_m * tiles_n * parts)
    part, tile = divmod(rest, tiles_m * tiles_n)
    j, i = divmod(tile, tiles_m)
    loads = []
    for slab in range(part, -(-gemm.k // 4), parts):
        lanes = [(4 * slab + c, r) for c in range(4) for r in range(4)]
        loads.append(("A", [((batch, k, 4 * i + r), k < gemm.k) for k, r in lanes]))
        loads.append(("B", [((batch, 4 * j + r, k), k < gemm.k) for k, r in lanes]))
    return loads


def _launch(gemm, doctor=lambda group, loads: loads, where=None):
    """The traces of the model for ``gemm``, keyed by (work-group, wave). ``doctor`` changes the
    loads of a work-group. ``where`` gives the address of an element in place of the layout of
    ``gemm``."""
    where = where or (lambda tensor, element: request.address(gemm, tensor, element, 8))
    traces = {}
    for group in range(request.work_groups(_SOLUTION, gemm)):
        reads = [Read(index, 10 + "AB".index(tensor), "global_load_dwordx2 (model)", tensor,
                      tuple(where(tensor, element) for element, _ in lanes), 8, tuple(on for _, on in lanes))
                 for index, (tensor, lanes) in enumerate(doctor(group, _loads(gemm, group)))]
        traces[group, 0] = Trace(reads=reads, lines=[read.line for read in reads])
    return traces


def _counts(gemm, traces):
    """How often the launch reads each element, with no other check."""
    total = {"A": Counter(), "B": Counter()}
    for wave in traces.values():
        for tensor, elements in request.wave_elements(_KERNEL, gemm, wave).items():
            total[tensor].update(elements)
    return total


def _problem(gemm, traces):
    return request.launch_problem(_KERNEL, _SOLUTION, gemm, traces)


@pytest.mark.parametrize("m, n, k, more", [
    (4, 4, 8, {}),
    (8, 4, 9, {}),                            # two tiles of M, a tail of one
    (8, 12, 5, {"batches": 2}),
    (4, 8, 18, {"split": 2}),                 # four slabs and a tail over two parts
    (8, 4, 13, {"split": 3, "batches": 2}),
    (4, 4, 4, {"split": 2}),                  # fewer slabs than parts, so a work-group reads nothing
])
def test_the_reads_of_the_model_have_no_problem(m, n, k, more):
    """The model's launch reads every element as often as GEMM needs it. It reads the same
    elements with a tight ldb and with lda = 2^29 + 1, which puts every column of A but the first
    more than 4 GiB behind the base."""
    reference = _gemm(m, n, k, **more)
    traces = _launch(reference)
    assert _problem(reference, traces) is None
    tested = _gemm(m, n, k, lda=(1 << 29) + 1, ldb=k, **more)
    launched = _launch(tested)
    for key, tested_trace in launched.items():
        assert request.first_difference(_KERNEL, reference, traces[key], tested, tested_trace) is None
        assert request.outside_matrix(_KERNEL, tested, tested_trace) is None
    assert any(start - _A > 1 << 32 for wave in launched.values() for read in wave.reads if read.tensor == "A"
               for start, on in zip(read.addresses, read.active) if on)


# ---- A wrong address ---------------------------------------------------------------------------

def test_padding_read_in_place_of_an_element_is_refused():
    """A wrong kernel steps A by a slab of the reference layout, whatever the tested leading
    dimension is. With K = 8 and lda = 2^24 under test, its second slab is rows 32 to 35 of
    columns 0 to 3, which are padding inside the matrix, so the bounds hold. Read as
    (batch, column, row) of the tested layout and looked up in the reference layout, those
    addresses are the ones the reference reads, so a lookup in that direction finds no
    difference. The oracle looks the reference's elements up in the tested layout, where they are
    not at those addresses."""
    reference, tested = _gemm(4, 4, 8), _gemm(4, 4, 8, lda=1 << 24)
    honest = _launch(reference)[0, 0]

    def packed_step(tensor, element):
        batch, column, row = element
        if tensor == "B":
            return request.address(tested, tensor, element, 8)
        return request.address(tested, "A", (batch, column % 4, row), 8) + column // 4 * 8 * 4 * reference.a.ld

    doctored = _launch(tested, where=packed_step)[0, 0]
    assert request.outside_matrix(_KERNEL, tested, doctored) is None
    assert request.first_difference(_KERNEL, reference, honest, tested, _launch(tested)[0, 0]) is None
    problem = request.first_difference(_KERNEL, reference, honest, tested, doctored)
    assert problem is not None and "(batch, column, row) = (0, 4, 0)" in problem


def test_a_reference_without_room_is_refused():
    """A reference whose rows are packed cannot tell padding behind the rows of a column from the
    elements of the next column. Nothing keeps the matrices of a pointer-array batch apart, so it
    is no reference either."""
    with pytest.raises(ValueError, match="needs room"):
        request.differential(_KERNEL, _SOLUTION, _gemm(4, 4, 8, lda=4), _gemm(4, 4, 8))
    overlapping = _gemm(4, 4, 8, batches=2, pointer_arrays=0x7E0000000000, pointer_gap=8)
    with pytest.raises(ValueError, match="needs room"):
        request.differential(_KERNEL, _SOLUTION, overlapping, _gemm(4, 4, 8, batches=2))


def test_a_reference_load_that_crosses_into_the_next_column_is_refused():
    """With lda = 9 a load of two elements at row 8 of column 0 reads padding and then row 0 of
    column 1, which no other load reads, so the reference launch reads every element once. With
    lda = 10 the load at that (batch, column, row) reads padding alone, and row 0 of column 1 is
    not read."""
    reference, tested = _gemm(4, 4, 4, lda=9), _gemm(4, 4, 4, lda=10)

    def doctored(gemm):
        honest = _launch(gemm)[0, 0]
        first = honest.reads[0]
        masked = replace(first, active=tuple(on and lane != 4 for lane, on in enumerate(first.active)))
        wide = Read(len(honest.reads), 12, "global_load_dwordx4 (model)", "A", (_A + 64,) * 16, 16,
                    (True,) + (False,) * 15)
        return Trace(reads=[masked] + honest.reads[1:] + [wide], lines=honest.lines + [12])

    assert _problem(reference, {(0, 0): doctored(reference)}) is None
    problem = request.first_difference(_KERNEL, reference, doctored(reference), tested, doctored(tested))
    assert problem is not None and "crosses into the next column" in problem


def test_half_of_an_element_is_refused():
    """Every load is 4 bytes wide at the address of its fp64 element, so it reads half of it."""
    reference = _gemm(4, 4, 8)
    halved = {key: Trace(reads=[replace(read, nbytes=4) for read in wave.reads], lines=wave.lines)
              for key, wave in _launch(reference).items()}
    assert "not whole elements" in request.outside_matrix(_KERNEL, reference, halved[0, 0])
    assert "not whole elements" in _problem(reference, halved)


def _padding_lane_on(group, loads):
    """Turn on the lane that holds row 5 of column 0 of B, which is padding for K = 5."""
    return [(tensor, [(element, on or (tensor, element) == ("B", (0, 0, 5))) for element, on in lanes])
            for tensor, lanes in loads]


def test_a_lane_that_reads_padding_reads_a_whole_element_of_it():
    """K = 5 is a slab and a tail of one. A lane of the tail slab behind K may be on and read
    padding inside the matrix. An address between two elements is refused."""
    reference = _gemm(4, 4, 5)

    def between(tensor, element):
        return request.address(reference, tensor, element, 8) + 4 * ((tensor, element) == ("B", (0, 0, 5)))

    assert _problem(reference, _launch(reference, _padding_lane_on)) is None
    assert "not whole elements" in _problem(reference, _launch(reference, _padding_lane_on, between))


# ---- A wrong lane mask -------------------------------------------------------------------------

def test_a_lane_that_is_on_where_the_reference_is_off_is_refused():
    """The reference lane is off and holds the address of an element, and the tested lane reads
    that element. The addresses agree and the masks do not."""
    reference, tested = _gemm(4, 4, 8), _gemm(4, 4, 8, lda=1 << 24)
    honest = _launch(reference)[0, 0]
    masked = replace(honest.reads[0], active=(False,) + honest.reads[0].active[1:])
    expected = Trace(reads=[masked] + honest.reads[1:], lines=honest.lines)
    problem = request.first_difference(_KERNEL, reference, expected, tested, _launch(tested)[0, 0])
    assert problem is not None and "operand A, lane 0" in problem


def test_a_lane_that_is_off_where_the_reference_reads_an_element_is_refused():
    reference, tested = _gemm(4, 4, 8), _gemm(4, 4, 8, lda=1 << 24)
    read = _launch(tested)[0, 0]
    masked = replace(read.reads[1], active=read.reads[1].active[:-1] + (False,))
    doctored = Trace(reads=read.reads[:1] + [masked] + read.reads[2:], lines=read.lines)
    problem = request.first_difference(_KERNEL, reference, _launch(reference)[0, 0], tested, doctored)
    assert problem is not None and "operand B, lane 15" in problem


def test_a_reference_lane_that_reads_padding_may_be_off_in_the_tested_wave():
    """In the tail slab of K = 5 a reference lane reads row 5 of B, which is padding in a layout
    with room behind the rows. The tested ldb is 5, where that address is an element of the next
    column, and the tested lane is off."""
    reference, tested = _gemm(4, 4, 5), _gemm(4, 4, 5, ldb=5)
    padded = _launch(reference, _padding_lane_on)[0, 0]
    assert request.first_difference(_KERNEL, reference, padded, tested, _launch(tested)[0, 0]) is None


def test_a_launch_that_masks_every_lane_is_refused():
    """Two waves that mask every lane agree with each other. The launch reads no element."""
    reference = _gemm(4, 4, 8)

    def off(group, loads):
        return [(tensor, [(element, False) for element, _ in lanes]) for tensor, lanes in loads]

    traces = _launch(reference, off)
    assert request.first_difference(_KERNEL, reference, traces[0, 0], reference, traces[0, 0]) is None
    assert "A (batch, column, row) = (0, 0, 0) is read 0 times, not 1" in _problem(reference, traces)


def test_a_launch_without_the_tail_is_refused():
    """K = 5 is a slab and a tail of one. A kernel that leaves the tail out does so in every layout."""
    reference = _gemm(4, 4, 5)
    assert _problem(reference, _launch(reference)) is None
    traces = _launch(reference, lambda group, loads: loads[:2])
    assert "A (batch, column, row) = (0, 4, 0) is read 0 times, not 1" in _problem(reference, traces)


def test_an_empty_launch_is_refused():
    """Two traces without a read agree with each other."""
    reference = _gemm(4, 4, 8)
    assert request.first_difference(_KERNEL, reference, Trace(), reference, Trace()) is None
    assert "is read 0 times, not 1" in _problem(reference, {(0, 0): Trace()})


def test_an_element_read_once_too_often_is_refused():
    reference = _gemm(4, 4, 8)
    traces = _launch(reference, lambda group, loads: loads + loads[:1])
    assert "A (batch, column, row) = (0, 0, 0) is read 2 times, not 1" in _problem(reference, traces)


# ---- The wrong batch, part of the split or tile ------------------------------------------------

def test_operands_of_two_batches_in_one_work_group_are_refused():
    """With two batches, each work-group reads A of its batch and B of the other. Every element
    is still read as often as GEMM needs it."""
    reference = _gemm(4, 4, 8, batches=2)

    def swapped(group, loads):
        return [(tensor, [((1 - batch if tensor == "B" else batch, column, row), on)
                          for (batch, column, row), on in lanes]) for tensor, lanes in loads]

    honest, traces = _launch(reference), _launch(reference, swapped)
    assert _problem(reference, honest) is None and _counts(reference, traces) == _counts(reference, honest)
    assert "work-group 0 reads A of batch [0] and B of batch [1]" in _problem(reference, traces)


def test_slabs_of_another_part_of_the_split_are_refused():
    """With a split of 2 over four slabs, each part reads its own slabs of A and the other
    part's of B. Every element is still read once."""
    reference = _gemm(4, 4, 16, split=2)

    def swapped(group, loads):
        return [(tensor, [((batch, column, row ^ 4 if tensor == "B" else row), on)
                          for (batch, column, row), on in lanes]) for tensor, lanes in loads]

    honest, traces = _launch(reference), _launch(reference, swapped)
    assert _problem(reference, honest) is None and _counts(reference, traces) == _counts(reference, honest)
    assert "work-group 0 reads the K indices 0 to 11 (8) of A and 4 to 15 (8) of B" in _problem(reference, traces)


def test_operands_of_two_tiles_in_one_work_group_are_refused():
    """With 2 x 2 tiles, two work-groups exchange their tiles of B. Every element is still read as
    often as GEMM needs it, and two tiles of the product have no work-group that reads both
    their rows of A and their columns of B."""
    reference = _gemm(8, 8, 4)

    def exchanged(group, loads):
        theirs = _loads(reference, {1: 2, 2: 1}.get(group, group))
        return [mine if mine[0] == "A" else other for mine, other in zip(loads, theirs)]

    honest, traces = _launch(reference), _launch(reference, exchanged)
    assert _problem(reference, honest) is None and _counts(reference, traces) == _counts(reference, honest)
    assert "(batch, i, j) = (0, 0, 4)" in _problem(reference, traces)


def test_a_load_outside_the_matrix_is_not_left_out_of_the_count():
    """The lane of the last element of A reads at the first byte behind the matrix, and
    ``wave_elements`` raises for that load."""
    reference = _gemm(4, 4, 8)
    behind = request.address(reference, "A", (0, 0, 0), 8) + 8 * request.matrix_elements(reference, "A")

    def where(tensor, element):
        return behind if (tensor, element) == ("A", (0, 7, 3)) else request.address(reference, tensor, element, 8)

    traces = _launch(reference, where=where)
    with pytest.raises(AssertionError, match="its matrix is"):
        request.wave_elements(_KERNEL, reference, traces[0, 0])
    assert "its matrix is" in _problem(reference, traces)


# ---- The argument block ------------------------------------------------------------------------

# The arguments of an fp64 kernel where the host puts them, each (name, offset, bytes).
_HOST_FP64 = [
    ("Gemm info", 0, 4), ("kernel info0", 4, 4), ("kernel info1", 8, 4), ("numWG", 12, 4),
    ("SizesFree0", 16, 4), ("SizesFree1", 20, 4), ("SizesFree2", 24, 4), ("SizesSum0", 28, 4),
    ("A", 32, 8), ("B", 40, 8), ("strideA0", 48, 4), ("strideA1", 52, 4), ("strideB0", 56, 4), ("strideB1", 60, 4),
    ("alpha", 64, 8), ("beta", 72, 8), ("D", 80, 8), ("C", 88, 8),
    ("strideD0", 96, 4), ("strideD1", 100, 4), ("strideC0", 104, 4), ("strideC1", 108, 4),
    ("batchOffsetD", 112, 8), ("batchOffsetC", 120, 8), ("batchOffsetA", 128, 8), ("batchOffsetB", 136, 8),
]


def _interface(layout, kernarg_size=144):
    """A kernel whose metadata states ``layout``, a list of (name, offset, bytes)."""
    return SimpleNamespace(kernarg_size=kernarg_size, arguments=[
        Argument(name, offset, size, "global_buffer" if name in ("A", "B", "C", "D") else "by_value", "f64")
        for name, offset, size in layout])


def test_a_kernel_must_read_its_arguments_where_the_host_puts_them():
    """The host appends A at byte 32 and B at byte 40, whatever the kernel's metadata says. A kernel
    that states them the other way round and loads them accordingly reads B for A."""
    assert request.argument_layout_problem(_interface(_HOST_FP64)) is None
    exchanged = [(name, {"A": 40, "B": 32}.get(name, offset), size) for name, offset, size in _HOST_FP64]
    assert "reads A as 8 bytes at 40" in request.argument_layout_problem(_interface(exchanged))
    renamed = [({"A": "B", "B": "A"}.get(name, name), offset, size) for name, offset, size in _HOST_FP64]
    assert "the host appends" in request.argument_layout_problem(_interface(renamed))
    assert "argument block has 152 bytes" in request.argument_layout_problem(_interface(_HOST_FP64, 152))
    assert "the host appends" in request.argument_layout_problem(_interface(_HOST_FP64[:-1], 136))
