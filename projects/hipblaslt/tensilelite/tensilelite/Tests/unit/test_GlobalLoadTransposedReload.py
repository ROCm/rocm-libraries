# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A kernel with a transposed global load can be derived again from its own derived state.

``Solution.setGlobalLoadTileDimClassic`` works on a transposed load (``enableGLTrA/B``) with
its two totals exchanged and leaves ``NumLoadsCoalesced`` and ``NumLoadsPerpendicular``
exchanged back. A solutions file and a logic file hold that derived state, and reading one
derives it again. Started from the derived ``NumLoadsCoalesced`` alone, that derivation
would exchange counts that divide both ways and reject the others. The kernel the benchmark
derived would not survive its own solutions file, and a logic file that holds it would not
load.

So a derivation keeps the value it is given (``NumLoadsCoalescedGivenA/B``) and a derived
state is derived from it. A state from an older file has nothing kept, and its written count
is read as the given one.

The inputs of the function-level cases are those of kernels derived for gfx1201 (wave size
32, a 16x16x16 matrix instruction, GlobalReadVectorWidth 8).
"""

import copy

import pytest

from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

COUNTS = ("NumLoadsCoalesced", "NumLoadsPerpendicular", "LSC", "LSP")
GIVEN = "NumLoadsCoalescedGiven"


def _state(
    tc,
    *,
    threads,
    wave_tile,
    macro_tile,
    loads,
    split_u=1,
    transposed=True,
    coalesced=1,
    generalized=False,
):
    """What ``setGlobalLoadTileDimClassic`` reads of a DirectToVgpr operand ``tc``, as a
    derivation from parameters has it, with no load count derived yet."""
    return {
        "Valid": True,
        "WaveSeparateGlobalRead" + tc: 0,
        "NumThreads": threads,
        "WavefrontSize": 32,
        "enableGLTr" + tc: 1 if transposed else 0,
        "NumLoadsCoalesced" + tc: coalesced,
        "DirectToVgpr" + tc: True,
        "ProblemType": {"TLU" + tc: True},
        "MIWaveTile" + tc: wave_tile,
        "GlobalReadVectorWidth" + tc: 8,
        "MatrixInstK": 16,
        "LocalSplitU": split_u,
        "MIInputPerThread": 8,
        "NumLoads" + tc: loads,
        "UseGeneralizedNLCOne" + tc: generalized,
        "MacroTile" + tc: macro_tile,
    }


def _derive(state, tc, totals, show=False):
    """One derivation of the load counts. ``totals`` are the vectors along the coalesced
    axis, the elements along the other one and DepthU."""
    vectors, elements, depth_u = totals
    return Solution.setGlobalLoadTileDimClassic(
        state, tc, state["NumLoads" + tc], vectors, elements, depth_u, show
    )


def _counts(state, tc):
    return tuple(state[name + tc] for name in COUNTS)


def _stored(state):
    """The state as a file holds it, for a reader to derive again."""
    return copy.deepcopy(state)


def _stored_before(state, tc):
    """The state as an older file holds it, without the given value."""
    older = copy.deepcopy(state)
    older.pop(GIVEN + tc, None)
    return older


# id, operand, state, (vectors coalesced, elements perpendicular, DepthU),
# (NumLoadsCoalesced, NumLoadsPerpendicular, LSC, LSP) of the first derivation.
# Without the kept value, deriving the derived state again rejects each with the message beside it.
REJECTED = [
    # "A: totalVectorsCoalesced 32 % numLoadsPara 3 != 0"
    (
        "f16-NN-A-wave-tile-3",
        "A",
        dict(threads=256, wave_tile=3, macro_tile=96, loads=6),
        (48, 32, 32),
        (3, 2, 32, 16),
    ),
    # "A: totalElementsPerp 32 % numLoadsPerp 3 != 0"
    (
        "f16-NN-A-wave-group-8x1",
        "A",
        dict(threads=256, wave_tile=2, macro_tile=256, loads=6),
        (32, 48, 48),
        (2, 3, 128, 16),
    ),
    # "B: totalElementsPerp 16 % numLoadsPerp 3 != 0"
    (
        "f16-NT-B-local-split-2",
        "B",
        dict(threads=256, wave_tile=2, macro_tile=128, loads=6, split_u=2),
        (16, 96, 96),
        (2, 3, 64, 32),
    ),
    # "B: totalVectorsCoalesced 32 % numLoadsPara 3 != 0"
    (
        "f16-TT-B-wave-tile-3",
        "B",
        dict(threads=256, wave_tile=3, macro_tile=192, loads=6),
        (48, 32, 32),
        (3, 2, 64, 16),
    ),
    # 8-bit input, "A: totalVectorsCoalesced 32 % numLoadsPara 3 != 0"
    (
        "i8-NN-A-wave-tile-3",
        "A",
        dict(threads=128, wave_tile=3, macro_tile=96, loads=6),
        (24, 32, 32),
        (3, 2, 32, 16),
    ),
    # 8-bit input, "B: totalElementsPerp 8 % numLoadsPerp 16 != 0"
    (
        "i8-TT-B-depth-256",
        "B",
        dict(threads=64, wave_tile=2, macro_tile=64, loads=32),
        (8, 256, 256),
        (2, 16, 32, 16),
    ),
]
# f16 NN, MIWaveTile [2, 1], MIWaveGroup [1, 4], DepthU 64 gives 2 x 4 loads, and 4 x 2 divides too.
BOTH_WAYS = (dict(threads=128, wave_tile=2, macro_tile=32, loads=8), (16, 64, 64))


@pytest.mark.parametrize(
    "tc,fields,totals,expected",
    [case[1:] for case in REJECTED],
    ids=[case[0] for case in REJECTED],
)
def test_a_derived_transposed_load_derives_again(tc, fields, totals, expected):
    state = _state(tc, **fields)
    assert _derive(state, tc, totals) is True
    assert _counts(state, tc) == expected

    for _ in range(2):
        state = _stored(state)
        assert _derive(state, tc, totals) is True
        assert state["Valid"] is True
        assert _counts(state, tc) == expected


def test_counts_that_divide_both_ways_derive_again():
    """Without the kept value they would be exchanged without a message, 2 x 4 into 4 x 2."""
    fields, totals = BOTH_WAYS
    state = _state("A", **fields)
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == (2, 4, 16, 16)

    for _ in range(2):
        state = _stored(state)
        assert _derive(state, "A", totals) is True
        assert _counts(state, "A") == (2, 4, 16, 16)


def test_a_count_searched_from_the_top_derives_again():
    """Given -1 the search takes 6 x 1 along the depth and leaves a NumLoadsCoalesced of 1.
    From that 1 alone a second derivation would search from the bottom and give 2 x 3."""
    state = _state("A", threads=256, wave_tile=2, macro_tile=256, loads=6, coalesced=-1)
    assert _derive(state, "A", (32, 48, 48)) is True
    assert _counts(state, "A") == (1, 6, 256, 8)

    state = _stored(state)
    assert _derive(state, "A", (32, 48, 48)) is True
    assert _counts(state, "A") == (1, 6, 256, 8)


def test_an_explicit_count_derives_again():
    """A tuning file may set NumLoadsCoalesced itself. It is read in the exchanged space, so
    2 on f16-NN-A-wave-tile-3 gives 3 x 2. Derived again without the kept value, it is rejected."""
    state = _state("A", threads=256, wave_tile=3, macro_tile=96, loads=6, coalesced=2)
    assert _derive(state, "A", (48, 32, 32)) is True
    assert _counts(state, "A") == (3, 2, 32, 16)

    state = _stored(state)
    assert _derive(state, "A", (48, 32, 32)) is True
    assert _counts(state, "A") == (3, 2, 32, 16)


def test_an_explicit_count_below_the_search_start_derives_again():
    """12 loads given as 2 x 6, fewer along the depth than a search would start from."""
    state = _state("A", threads=256, wave_tile=3, macro_tile=96, loads=12, coalesced=2)
    assert _derive(state, "A", (48, 64, 64)) is True
    assert _counts(state, "A") == (6, 2, 16, 32)
    assert state[GIVEN + "A"] == [2, 6]

    state = _stored(state)
    assert _derive(state, "A", (48, 64, 64)) is True
    assert _counts(state, "A") == (6, 2, 16, 32)
    assert state[GIVEN + "A"] == [2, 6]


def test_the_kept_count_is_the_one_generalized_loads_leave():
    """Generalized loads set NumLoadsCoalesced to 1 after the exchange. That 1 is what the
    state holds, so that is the count kept beside the given 3."""
    fields = dict(threads=256, wave_tile=2, macro_tile=256, loads=6, coalesced=3, generalized=True)
    state = _state("A", **fields)
    assert _derive(state, "A", (32, 48, 48)) is True
    assert _counts(state, "A") == (1, 6, 256, 8)
    assert state[GIVEN + "A"] == [3, 1]

    state = _stored(state)
    assert _derive(state, "A", (32, 48, 48)) is True
    assert _counts(state, "A") == (1, 6, 256, 8)
    assert state[GIVEN + "A"] == [3, 1]


def test_the_given_value_is_kept_with_the_count_it_led_to():
    state = _state("A", threads=256, wave_tile=3, macro_tile=96, loads=6)
    assert _derive(state, "A", (48, 32, 32)) is True
    assert state[GIVEN + "A"] == [1, 3]

    state = _stored(state)
    assert _derive(state, "A", (48, 32, 32)) is True
    assert state[GIVEN + "A"] == [1, 3]


def test_a_count_changed_after_the_derivation_is_a_new_value():
    """Whoever sets another NumLoadsCoalesced on a derived state means it. 8 on the 2 x 4
    kernel (8 loads along the depth) gives 1 x 8, not the kept value's 2 x 4."""
    fields, totals = BOTH_WAYS
    state = _state("A", **fields)
    assert _derive(state, "A", totals) is True
    assert state[GIVEN + "A"] == [1, 2]

    state = _stored(state)
    state["NumLoadsCoalescedA"] = 8
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == (1, 8, 32, 8)
    assert state[GIVEN + "A"] == [8, 1]


@pytest.mark.parametrize(
    "kept",
    [[-2, 3], [0, 3], [1, 0], [1], [1, 3, 2], 1, {}, [1.0, 3], [True, 3]],
    ids=["negative", "zero", "written-zero", "short", "long", "number", "mapping", "float", "bool"],
)
def test_a_kept_value_that_cannot_be_one_is_rejected(kept, capsys):
    state = _state("A", threads=256, wave_tile=3, macro_tile=96, loads=6)
    assert _derive(state, "A", (48, 32, 32)) is True

    state = _stored(state)
    state[GIVEN + "A"] = kept
    assert _derive(state, "A", (48, 32, 32), show=True) is False
    assert state["Valid"] is False
    assert f"A: NumLoadsCoalescedGiven {kept} is not [given, written]" in capsys.readouterr().out


# ---- what the kept value leaves alone -------------------------------------------------------


def test_older_counts_that_divide_both_ways_are_read_as_before():
    """A state with derived counts and no kept value comes from an older file. Each
    derivation exchanges its counts, and nothing is kept for it. The shipped gfx1200 and
    gfx1201 logic depends on that. The solutions file of a benchmark and the logic file
    written from it are one derivation apart, so the logic holds such counts exchanged
    and a library build exchanges them back to the benchmarked kernel."""
    fields, totals = BOTH_WAYS
    state = _state("A", **fields)
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == (2, 4, 16, 16)

    state = _stored_before(state, "A")
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == (4, 2, 8, 32)
    assert GIVEN + "A" not in state

    state = _stored_before(state, "A")
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == (2, 4, 16, 16)
    assert GIVEN + "A" not in state


def test_older_counts_that_were_rejected_still_are(capsys):
    """Nothing says which given value led to such a state, so it is not read another way."""
    state = _state("A", threads=256, wave_tile=3, macro_tile=96, loads=6)
    assert _derive(state, "A", (48, 32, 32)) is True

    state = _stored_before(state, "A")
    assert _derive(state, "A", (48, 32, 32), show=True) is False
    assert state["Valid"] is False
    assert "A: totalVectorsCoalesced 32 % numLoadsPara 3 != 0" in capsys.readouterr().out


@pytest.mark.parametrize(
    "fields,totals,expected",
    [
        # MIWaveTile [2, 1], MIWaveGroup [1, 4], DepthU 32, where the two counts are equal.
        (dict(threads=128, wave_tile=2, macro_tile=32, loads=4), (16, 32, 32), (2, 2, 16, 16)),
        # MIWaveTile [1, 1], MIWaveGroup [1, 4], DepthU 32, with a NumLoadsCoalesced of 1.
        (dict(threads=128, wave_tile=1, macro_tile=16, loads=2), (8, 32, 32), (1, 2, 16, 16)),
    ],
    ids=["equal-counts", "count-of-1"],
)
@pytest.mark.parametrize("kept", [True, False], ids=["kept", "from-before"])
def test_counts_that_derived_again_still_do(kept, fields, totals, expected):
    state = _state("A", **fields)
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == expected

    state = _stored(state) if kept else _stored_before(state, "A")
    assert _derive(state, "A", totals) is True
    assert _counts(state, "A") == expected
    assert (GIVEN + "A" in state) is kept


def test_an_explicit_count_is_still_read_in_the_exchanged_space(capsys):
    # f16-NN-A-wave-tile-3 given 3 is read as 3 x 2 on the exchanged totals 32 and 48.
    state = _state("A", threads=256, wave_tile=3, macro_tile=96, loads=6, coalesced=3)
    assert _derive(state, "A", (48, 32, 32), show=True) is False
    assert state["Valid"] is False
    assert "A: totalVectorsCoalesced 32 % numLoadsPara 3 != 0" in capsys.readouterr().out


def test_a_load_that_is_not_transposed_keeps_nothing():
    fields = dict(threads=256, wave_tile=3, macro_tile=96, loads=6, transposed=False)
    state = _state("A", **fields)
    assert _derive(state, "A", (48, 32, 32)) is True
    assert _counts(state, "A") == (3, 2, 32, 16)
    assert GIVEN + "A" not in state

    state = _stored(state)
    assert _derive(state, "A", (48, 32, 32)) is True
    assert _counts(state, "A") == (3, 2, 32, 16)
    assert GIVEN + "A" not in state


# ---- the same through the benchmark's own path, on gfx1201 --------------------------------

F16 = {
    "OperationType": "GEMM",
    "DataType": "H",
    "DestDataType": "H",
    "ComputeDataType": "S",
    "HighPrecisionAccumulate": True,
    "UseBeta": True,
    "Batched": True,
}
I8 = {
    "OperationType": "GEMM",
    "DataType": "I8",
    "DestDataType": "I8",
    "ComputeDataType": "I",
    "HighPrecisionAccumulate": True,
    "UseBeta": True,
    "Batched": True,
}
# id, problem type, the assembler capability its transposed load needs, transposes, operand,
# fork parameters, the two counts the benchmark derives, and that operand's counts, LSC and
# LSP after one reading of an older solutions file (None if that reading rejects the kernel).
KERNELS = [
    (
        "f16-NN-A",
        F16,
        "HasGLTr16B128",
        (False, False),
        "A",
        {"MatrixInstruction": [16, 16, 16, 1, 1, 3, 1, 4, 2], "DepthU": 64, "1LDSBuffer": 1},
        (3, 4),
        None,
    ),
    (
        "f16-TT-B",
        F16,
        "HasGLTr16B128",
        (True, True),
        "B",
        {"MatrixInstruction": [16, 16, 16, 1, 1, 2, 2, 1, 4], "DepthU": 96, "1LDSBuffer": 0},
        (2, 6),
        None,
    ),
    (
        "i8-NN-A",
        I8,
        "HasGLTr8B64",
        (False, False),
        "A",
        {"MatrixInstruction": [16, 16, 16, 1, 1, 2, 4, 1, 4], "DepthU": 96, "1LDSBuffer": 0},
        (2, 6),
        None,
    ),
    (
        "f16-NN-A-divides-both-ways",
        F16,
        "HasGLTr16B128",
        (False, False),
        "A",
        {"MatrixInstruction": [16, 16, 16, 1, 1, 2, 1, 1, 4], "DepthU": 64, "1LDSBuffer": 0},
        (2, 4),
        (4, 2, 8, 32),
    ),
]


def _benchmarked(problem_type, capability, transposes, tc, fork):
    """The toolchain, the benchmark process and its one solution, derived from fork
    parameters as the benchmark stage derives it. Skips where the assembler has no such
    load."""
    from toolchain_test_helpers import shared_assembler, shared_isa_info_map_or_skip

    from tensilelite.BenchmarkBuild import runBuildStages
    from tensilelite.BenchmarkProblems import _candidateSolutionStages
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Types import makeDebugConfig

    capabilities = shared_isa_info_map_or_skip("gfx1201")
    if not capabilities[gfxToIsa("gfx1201")].asmCaps[capability]:
        pytest.skip(f"the assembler has no {capability} for gfx1201")
    assembler = shared_assembler()
    problem = dict(problem_type, TransposeA=transposes[0], TransposeB=transposes[1])
    fork = dict(fork, PrefetchGlobalRead=2, GlobalSplitU=-1, **{"DirectToVgpr" + tc: True})
    sizes = {
        "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
        "ForkParameters": [{name: [value]} for name, value in fork.items()],
        "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 128, 1, 128]}]}],
    }
    process = BenchmarkProcess(problem, sizes, False)
    step = process[0]
    permutations = list(constructForkPermutations(step.forkParams, step.paramGroups))
    stages = _candidateSolutionStages(
        process.problemType,
        step.constantParams,
        permutations,
        assembler,
        makeDebugConfig({}),
        capabilities,
    )
    solutions = runBuildStages([stages], 1)[0].result()
    assert len(solutions) == 1 and solutions[0]["Valid"]
    assert solutions[0]["enableGLTr" + tc]
    return assembler, capabilities, process, solutions


def _analysis_reads(path, process, solutions, assembler, capabilities):
    """The benchmark stage writes its solutions file and the analysis stage reads it. Every
    solution is derived again, and one that comes back invalid is dropped from the logic."""
    from tensilelite import LibraryIO
    from tensilelite.BenchmarkProblems import _indexAndWriteSolutions

    _indexAndWriteSolutions(solutions, str(path), process[0], False)
    _, read = LibraryIO.parseSolutionsFile(str(path), assembler, False, False, False, capabilities)
    assert len(read) == 1
    return read


def _library_creation_reads(path, process, solutions, assembler, capabilities):
    """The analysis stage writes the logic file and library creation reads it. Every
    solution is derived once more."""
    from tensilelite import LibraryIO

    logic = LibraryIO.createLibraryLogic(
        "gfx1201",
        "gfx1201",
        ["Device 0000"],
        "Prediction",
        (process.problemType, solutions, None, None, None, None, None, "DeviceEfficiency"),
    )
    LibraryIO.writeYAML(str(path), logic)
    read = LibraryIO.parseLibraryLogicData(
        LibraryIO.read(str(path)), str(path), assembler, False, False, False, capabilities, False
    )
    assert len(read.solutions) == 1
    return read.solutions


def _both(solution):
    state = solution.getAttributes()
    return {operand: _counts(state, operand) for operand in "AB"}


@pytest.mark.parametrize(
    "problem_type,capability,transposes,tc,fork,expected",
    [case[1:7] for case in KERNELS],
    ids=[case[0] for case in KERNELS],
)
def test_a_benchmarked_kernel_is_the_kernel_the_library_is_created_with(
    tmp_path, monkeypatch, problem_type, capability, transposes, tc, fork, expected
):
    """Tuning derives a kernel three times, in the benchmark, in the analysis stage reading
    the solutions file and in library creation reading the logic file. All three give one
    kernel."""
    from config_harness import _isolated_globals_with_isa
    from toolchain_test_helpers import shared_isa_info_map_or_skip

    from tensilelite import LibraryIO

    monkeypatch.setattr(LibraryIO, "getCUCount", lambda: 64)  # no rocminfo here
    with _isolated_globals_with_isa(shared_isa_info_map_or_skip("gfx1201")):
        assembler, capabilities, process, held = _benchmarked(
            problem_type, capability, transposes, tc, fork
        )
        first = _both(held[0])
        assert first[tc][:2] == expected
        assert held[0][GIVEN + tc] == [1, expected[0]]
        for read, file in (
            (_analysis_reads, "solutions.yaml"),
            (_library_creation_reads, "logic.yaml"),
        ):
            held = read(tmp_path / file, process, held, assembler, capabilities)
            assert held[0]["Valid"] is True
            assert held[0]["enableGLTr" + tc]
            assert _both(held[0]) == first
            assert held[0][GIVEN + tc] == [1, expected[0]]


@pytest.mark.parametrize(
    "problem_type,capability,transposes,tc,fork,expected,exchanged",
    [case[1:] for case in KERNELS],
    ids=[case[0] for case in KERNELS],
)
def test_files_from_before_are_read_as_before(
    tmp_path, monkeypatch, problem_type, capability, transposes, tc, fork, expected, exchanged
):
    """For an older solutions file, without the given value, the analysis stage rejects the
    kernel, or exchanges its counts and writes them to a logic file that library creation
    exchanges back."""
    from config_harness import _isolated_globals_with_isa
    from toolchain_test_helpers import shared_isa_info_map_or_skip

    from tensilelite import LibraryIO

    monkeypatch.setattr(LibraryIO, "getCUCount", lambda: 64)  # no rocminfo here
    with _isolated_globals_with_isa(shared_isa_info_map_or_skip("gfx1201")):
        assembler, capabilities, process, held = _benchmarked(
            problem_type, capability, transposes, tc, fork
        )
        first = _both(held[0])
        assert first[tc][:2] == expected
        for operand in "AB":
            held[0]._state.pop(GIVEN + operand, None)

        held = _analysis_reads(tmp_path / "solutions.yaml", process, held, assembler, capabilities)
        if exchanged is None:
            assert held[0]["Valid"] is False
            return
        assert held[0]["Valid"] is True
        assert _both(held[0]) == dict(first, **{tc: exchanged})
        assert GIVEN + tc not in held[0].getAttributes()

        held = _library_creation_reads(
            tmp_path / "logic.yaml", process, held, assembler, capabilities
        )
        assert held[0]["Valid"] is True
        assert _both(held[0]) == first
        assert GIVEN + tc not in held[0].getAttributes()
