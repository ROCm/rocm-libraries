# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cpu-only custom kernels tie at 1000 GFLOPS. Every tied kernel stays, and the
exact size that rocRoller would launch maps to that kernel."""

import array
from types import SimpleNamespace

import pytest

from tensilelite.LibraryLogic import (
    LogicAnalyzer,
    customKernelTile,
    isCustomKernelSolution,
    isRocRollerCapture,
    libraryDeviceNames,
    preferredExactCustomKernel,
)


class _Kernel:
    """Solution-shaped stub: fields live behind __getitem__, not attributes.

    LibraryLogic merges Tensile Solution objects, which store CustomKernelName
    in state and do not expose it as an attribute. The tile, workgroup mapping
    and operand types live where a real solution keeps them: the CustomKernel
    macrotile, an RR_WorkgroupMapping kernarg, and the ProblemType. The name is
    a label only.
    """

    def __init__(self, name, macrotile, wgm, typeA, typeB):
        args = [{"type": "address", "semantic": "AddressD"}]
        if wgm:
            args.append({"type": "int32", "semantic": "RR_WorkgroupMapping"})
        self._state = {
            "CustomKernelName": name,
            "CustomKernel": {"name": name, "macrotile": list(macrotile), "args": args},
            "ProblemType": {"DataTypeA": typeA, "DataTypeB": typeB},
        }

    def __getitem__(self, key):
        return self._state[key]

    def __setitem__(self, key, value):
        self._state[key] = value

    def __eq__(self, other):
        return isinstance(other, _Kernel) and self._state == other._state

    def __hash__(self):
        return hash(self._state["CustomKernelName"])


_TYPE_CHARS = {"FP6": "F6", "BF6": "B6", "FP8": "F8", "BF8": "B8", "FP4": "F4"}


def _names(*tiles):
    """One stub per (pair, tile): pair is "<A>_<B>_...", tile "MxNxK[_WGM]"."""
    prefix = "RR_GEMM_TN_{pair}_SA_BE8M0_32_SB_BE8M0_32_WGT_{tile}"
    out = []
    for pair, tile in tiles:
        wgm = tile.endswith("WGM")
        tile = tile[: -len("WGM")].rstrip("_") if wgm else tile
        typeA, typeB = (_TYPE_CHARS[t] for t in pair.split("_")[:2])
        out.append(
            _Kernel(
                prefix.format(pair=pair, tile=tile) + ("_WGM_" if wgm else ""),
                [int(x) for x in tile.split("x")],
                wgm,
                typeA,
                typeB,
            )
        )
    return out


def _analyzer(solutions, exactWinners=None, exactScores=None):
    analyzer = LogicAnalyzer.__new__(LogicAnalyzer)
    analyzer.solutions = solutions
    analyzer.exactWinners = dict(exactWinners or {})
    analyzer.exactScores = dict(exactScores or {})
    analyzer.exactProblemSizes = set(analyzer.exactWinners)
    analyzer.mustKeepSolutions = set()
    return analyzer


def test_small_f6_prefers_32x32_and_256_prefers_16x16():
    pair = "FP6_FP6_Float_Float_Float"
    solutions = _names(
        (pair, "16x16x128"),
        (pair, "16x32x128"),
        (pair, "32x16x128"),
        (pair, "32x32x64"),
    )
    assert preferredExactCustomKernel(64, 64, 128, solutions) is solutions[3]
    assert preferredExactCustomKernel(96, 128, 128, solutions) is solutions[3]
    assert preferredExactCustomKernel(256, 256, 256, solutions) is solutions[0]


def test_large_f6_and_f8_tiles():
    f6 = "FP6_FP6_Half_Half_Float"
    f6_solutions = _names(
        (f6, "32x32x64"),
        (f6, "128x128x128_WGM"),
        (f6, "256x256x128_WGM"),
    )
    assert preferredExactCustomKernel(64, 64, 128, f6_solutions) is f6_solutions[0]
    assert preferredExactCustomKernel(3072, 3072, 16384, f6_solutions) is f6_solutions[2]
    assert preferredExactCustomKernel(4096, 4096, 16384, f6_solutions) is f6_solutions[2]

    f8 = "FP8_FP4_Half_Half_Float"
    f8_solutions = _names(
        (f8, "32x32x64"),
        (f8, "128x128x128_WGM"),
        (f8, "256x256x128_WGM"),
    )
    assert preferredExactCustomKernel(64, 64, 128, f8_solutions) is f8_solutions[0]
    assert preferredExactCustomKernel(3072, 3072, 16384, f8_solutions) is f8_solutions[1]
    assert preferredExactCustomKernel(4096, 4096, 16384, f8_solutions) is f8_solutions[2]


def test_tied_custom_kernels_are_kept_and_exact_sizes_remap():
    f6 = "FP6_FP6_Half_Half_Float"
    solutions = _names(
        (f6, "128x128x128_WGM"),
        (f6, "256x256x128_WGM"),
        (f6, "32x32x64"),
    )
    size64 = (64, 64, 1, 128, 64, 64, 128, 128)
    analyzer = LogicAnalyzer.__new__(LogicAnalyzer)
    analyzer.solutions = solutions
    analyzer.exactWinners = {size64: [0, 1000.0]}
    analyzer.exactScores = {size64: {0: 1000.0, 1: 1000.0, 2: 1000.0}}
    analyzer.exactProblemSizes = {size64}
    analyzer.mustKeepSolutions = set()
    analyzer._retainTiedExactCustomKernels()

    assert analyzer.mustKeepSolutions == {0, 1, 2}
    assert analyzer.exactWinners[size64][0] == 2
    large = (3072, 3072, 1, 16384, 3072, 3072, 16384, 16384)
    huge = (4096, 4096, 1, 16384, 4096, 4096, 16384, 16384)
    assert analyzer.exactWinners[large][0] == 1
    assert analyzer.exactWinners[huge][0] == 1
    small = solutions[2]["CustomKernelSizePredicate"]
    big = solutions[1]["CustomKernelSizePredicate"]
    assert not any(pred["tag"] == "SizeLessThan" for pred in small + big)
    assert {"tag": "SizeGreaterThan", "index": 0, "value": 63} in small
    assert {"tag": "SizeGreaterThan", "index": 0, "value": 3071} in big


def test_gfx950_without_a_supported_id_adds_the_default_chip_id():
    generated = ["Device 75a3", "Device 75a2", "Device 75a0"]
    assert libraryDeviceNames("gfx950", ["Device 0049", "Device 0050"]) == generated
    assert libraryDeviceNames("gfx950", "fallback") == generated
    assert libraryDeviceNames("gfx950", None) == generated
    assert libraryDeviceNames("gfx950", ["Device 75a3", "Device 75a2"]) == [
        "Device 75a3",
        "Device 75a2",
    ]
    assert libraryDeviceNames("gfx942", ["Device 0049", "Device 0050"]) == [
        "Device 0049",
        "Device 0050",
    ]
    assert libraryDeviceNames("gfx950", "Device 75a3") == "Device 75a3"
    assert libraryDeviceNames("gfx950", ["Device 75a0"]) == ["Device 75a0"]


def test_every_other_gfx950_chip_id_falls_back_to_75a0():
    from tensilelite.Common.Architectures import GFX_CHIP_IDS, SUPPORTED_CHIP_ID_FALLBACKS

    for chipId in GFX_CHIP_IDS["gfx950"]:
        if chipId != "75a0":
            assert SUPPORTED_CHIP_ID_FALLBACKS["id=" + chipId] == ["id=75a0"], chipId


_WGM_ARG = {"type": "int32", "semantic": "RR_WorkgroupMapping"}


def test_custom_kernel_tile_sources():
    wgm = {"macrotile": [128, 128, 128], "args": [_WGM_ARG]}
    assert customKernelTile({"CustomKernel": wgm}) == (128, 128, 128, True)
    assert customKernelTile({"CustomKernel": {"macrotile": [64, 32, 128, 1]}}) == (
        64,
        32,
        128,
        False,
    )
    assert customKernelTile({"CustomKernel": {}}) is None
    assert customKernelTile({}) is None

    # Not subscriptable: fields fall back to attributes.
    plain = SimpleNamespace(
        CustomKernelName="RR_GEMM_TN_FP6_FP6_Float_Float_Float_WGT_32x32x64",
        CustomKernel={"macrotile": [32, 32, 64]},
    )
    assert customKernelTile(plain) == (32, 32, 64, False)
    assert isCustomKernelSolution(plain)
    assert isCustomKernelSolution({"CustomKernel": {"macrotile": [16, 16, 128]}})
    assert not isCustomKernelSolution({"CustomKernel": {}})
    assert not isCustomKernelSolution({"CustomKernel": {"name": "Cijk_A2AGemm", "generated": True}})
    assert not isCustomKernelSolution({})


def test_custom_kernel_tile_does_not_read_the_name():
    name = "RR_GEMM_TN_FP6_FP6_Half_Half_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_128x128x128_UR_2_WGM_"
    # A name alone carries no tile.
    assert customKernelTile({"CustomKernelName": name, "CustomKernel": {"name": name}}) is None
    # The macrotile and the kernargs decide, whatever the name says.
    assert customKernelTile(
        {"CustomKernelName": name, "CustomKernel": {"name": name, "macrotile": [32, 32, 64]}}
    ) == (32, 32, 64, False)
    plain = "RR_GEMM_TN_FP6_FP6_Half_Half_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_32x32x64_UR_2"
    assert customKernelTile(
        {"CustomKernel": {"name": plain, "macrotile": [256, 256, 128], "args": [_WGM_ARG]}}
    ) == (256, 256, 128, True)


@pytest.mark.parametrize(
    "problemType, sixBit",
    [
        ({"DataTypeA": "F6", "DataTypeB": "F6"}, True),
        ({"DataTypeA": "B6", "DataTypeB": "F6"}, True),
        ({"DataTypeA": "F6", "DataTypeB": "F8"}, False),
        ({"DataTypeA": "F8", "DataTypeB": "B6"}, False),
        ({"DataTypeA": "F4", "DataTypeB": "F4"}, False),
        # A custom.config can leave DataTypeA/B to DataType, as ProblemType does.
        ({"DataType": "B6"}, True),
        ({"DataType": "F8"}, False),
        ({}, False),
    ],
)
def test_six_bit_pair_reads_the_problem_type(problemType, sixBit):
    """3072 WGM launches 256x256 only for an FP6/BF6 pair on both operands."""
    solutions = _names(
        ("FP8_FP4_Half_Half_Float", "128x128x128_WGM"),
        ("FP8_FP4_Half_Half_Float", "256x256x128_WGM"),
    )
    for solution in solutions:
        solution["ProblemType"] = problemType
    expected = solutions[1] if sixBit else solutions[0]
    assert preferredExactCustomKernel(3072, 3072, 16384, solutions) is expected


def test_six_bit_pair_does_not_read_the_name():
    # Named FP6_FP6, typed FP8 x FP4: the ProblemType decides.
    solutions = _names(
        ("FP6_FP6_Half_Half_Float", "128x128x128_WGM"),
        ("FP6_FP6_Half_Half_Float", "256x256x128_WGM"),
    )
    for solution in solutions:
        solution["ProblemType"] = {"DataTypeA": "F8", "DataTypeB": "F4"}
    assert preferredExactCustomKernel(3072, 3072, 16384, solutions) is solutions[0]


def test_preferred_kernel_without_a_parsable_tile():
    untiled = {"CustomKernel": {}}
    tiled = _names(("FP6_FP6_Float_Float_Float", "32x32x64"))[0]
    assert preferredExactCustomKernel(64, 64, 128, []) is None
    assert preferredExactCustomKernel(64, 64, 128, [untiled]) is untiled
    assert preferredExactCustomKernel(64, 64, 128, [untiled, tiled]) is tiled


def test_wgm_fallbacks_when_the_preferred_tile_is_missing():
    f8 = "FP8_FP4_Half_Half_Float"
    only128 = _names((f8, "128x128x128_WGM"))
    only256 = _names((f8, "256x256x128_WGM"))
    # 4096 wants 256x256 and does not launch 128x128, so the largest tile left wins.
    assert preferredExactCustomKernel(4096, 4096, 16384, only128) is only128[0]
    # 1024 wants 128x128; 256x256 is next.
    assert preferredExactCustomKernel(1024, 1024, 16384, only256) is only256[0]


def test_non_wgm_fallbacks():
    f6 = "FP6_FP6_Float_Float_Float"
    rect = _names((f6, "16x32x128"), (f6, "32x16x128"))
    # Neither 32x32x64 nor 16x16x128: largest tile, then larger M.
    assert preferredExactCustomKernel(64, 64, 128, rect) is rect[1]
    mixed = _names((f6, "16x16x128"), (f6, "32x32x64"))
    # Small M with a large N is neither the small case nor the 256 case.
    assert preferredExactCustomKernel(64, 512, 128, mixed) is mixed[1]


def test_untied_exact_rows_are_left_alone():
    f6 = "FP6_FP6_Half_Half_Float"
    solutions = _names((f6, "32x32x64"), (f6, "128x128x128_WGM"))
    single = (64, 64, 1, 128, 64, 64, 128, 128)
    zero = (96, 96, 1, 128, 96, 96, 128, 128)
    clear = (128, 128, 1, 128, 128, 128, 128, 128)
    winners = {single: [0, 1000.0], zero: [0, 0.0], clear: [1, 1000.0]}
    analyzer = _analyzer(
        solutions,
        exactWinners=winners,
        exactScores={
            single: {0: 1000.0},
            zero: {0: 0.0, 1: 0.0},
            clear: {0: 900.0, 1: 1000.0},
        },
    )
    analyzer._retainTiedExactCustomKernels()

    assert analyzer.mustKeepSolutions == set()
    assert analyzer.exactWinners == winners
    assert all("CustomKernelSizePredicate" not in s._state for s in solutions)


def test_ties_without_wgm_kernels_add_no_large_sizes():
    f6 = "FP6_FP6_Float_Float_Float"
    solutions = _names((f6, "16x16x128"), (f6, "32x32x64"))
    size64 = (64, 64, 1, 128, 64, 64, 128, 128)
    size96 = (96, 96, 1, 128, 96, 96, 128, 128)
    short = (256, 256, 256)
    analyzer = _analyzer(
        solutions,
        exactWinners={size64: [0, 1000.0], size96: [0, 1000.0], short: [0, 1000.0]},
        exactScores={size64: {0: 1000.0, 1: 1000.0}, size96: {0: 1000.0}},
    )
    analyzer._retainTiedExactCustomKernels()

    assert analyzer.mustKeepSolutions == {0, 1}
    assert analyzer.exactWinners[size64][0] == 1
    # Only one kernel measured this row, so its measured winner stays.
    assert analyzer.exactWinners[size96][0] == 0
    assert analyzer.exactWinners[(64, 96, 1, 128, 64, 96, 128, 128)][0] == 1
    assert (3072, 3072, 1, 16384, 3072, 3072, 16384, 16384) not in analyzer.exactWinners
    assert (4096, 4096, 1, 16384, 4096, 4096, 16384, 16384) not in analyzer.exactWinners
    assert solutions[0]["CustomKernelSizePredicate"] == [
        {"tag": "SizeGreaterThan", "index": 0, "value": 95},
        {"tag": "SizeGreaterThan", "index": 1, "value": 95},
        {"tag": "SizeGreaterThan", "index": 3, "value": 127},
    ]


@pytest.mark.parametrize("problemType, kIndex", [({"NumIndicesC": 4}, 4), ({}, 3)])
def test_size_predicates_follow_the_k_index(problemType, kIndex):
    solutions = _names(("FP6_FP6_Float_Float_Float", "32x32x64"))
    zeroM = (0, 64, 1, 128, 0, 64, 128, 128)
    wideM = (128, 64, 1, 256, 128, 64, 256, 256)
    analyzer = _analyzer(
        solutions, exactWinners={zeroM: [0, 1000.0], wideM: [0, 1000.0]}
    )
    analyzer.problemType = problemType
    analyzer._assignCustomKernelSizePredicates()

    # M starts at 0, so it has no lower bound, and no index gets an upper one.
    assert solutions[0]["CustomKernelSizePredicate"] == [
        {"tag": "SizeGreaterThan", "index": 1, "value": 63},
        {"tag": "SizeGreaterThan", "index": kIndex, "value": 127},
    ]


def test_a_winner_from_zero_gets_no_size_predicate():
    solutions = _names(("FP6_FP6_Float_Float_Float", "32x32x64"))
    analyzer = _analyzer(solutions, exactWinners={(0, 0, 1, 0, 0, 0, 0, 0): [0, 1000.0]})
    analyzer._assignCustomKernelSizePredicates()

    assert "CustomKernelSizePredicate" not in solutions[0]._state


def test_least_important_solution_skips_must_keep_kernels():
    f6 = "FP6_FP6_Float_Float_Float"
    analyzer = _analyzer(_names((f6, "16x16x128"), (f6, "32x32x64")))
    analyzer.numSolutions = 2
    analyzer.numIndices = 4
    analyzer.problemIndicesForGlobalRange = []
    analyzer.solutionNames = ["16x16", "32x32"]

    assert analyzer.leastImportantSolution()[0] == 0
    analyzer.mustKeepSolutions = {0}
    assert analyzer.leastImportantSolution()[0] == 1


def test_must_keep_indices_follow_removed_solutions(monkeypatch):
    monkeypatch.setattr(
        "tensilelite.LibraryLogic.getSolutionNameMin",
        lambda solution, splitGSU: solution["CustomKernelName"],
    )
    f6 = "FP6_FP6_Half_Half_Float"
    solutions = _names((f6, "16x16x128"), (f6, "32x32x64"), (f6, "128x128x128_WGM"))
    for solution in solutions:
        solution["MacroTile0"] = 32
        solution["MacroTile1"] = 32
    size = (64, 64, 1, 128, 64, 64, 128, 128)
    analyzer = _analyzer(solutions, exactWinners={size: [2, 1000.0]})
    analyzer.splitGSU = False
    analyzer.numSolutions = 3
    analyzer.totalProblems = 1
    analyzer.data = array.array("f", [1.0, 2.0, 3.0])
    analyzer.mustKeepSolutions = {0, 2}

    analyzer.removeSolution(1)
    assert analyzer.mustKeepSolutions == {0, 1}
    assert analyzer.exactWinners[size][0] == 1
    assert list(analyzer.data) == [1.0, 3.0]

    analyzer.pruneSolutions({1})
    assert analyzer.mustKeepSolutions == {0}
    assert analyzer.exactWinners[size][0] == 0
    assert analyzer.solutions == [solutions[2]]
    assert list(analyzer.data) == [3.0]


def _pureMxSolutions(pair, withWgmSmall=False):
    """The checked-in pure-MX tile family: A and B the same MX type."""
    tiles = [(pair, "32x32x64"), (pair, "16x16x128")]
    if withWgmSmall:
        tiles.append((pair, "32x32x128_WGM"))
    tiles.append((pair, "256x128x128"))
    tiles.append((pair, "256x256x128_WGM"))
    return _names(*tiles)


def test_pure_mx_same_type_pair_walks_the_whole_ladder():
    # FP8_FP8 / BF8_BF8 / FP4_FP4 have no 6-bit operand, so _sixBitPair() is
    # False for the entire family.
    solutions = _pureMxSolutions("FP8_FP8_Half_Half_Float")
    small, mid, big, wgm = solutions

    assert preferredExactCustomKernel(64, 64, 128, solutions) is small
    assert preferredExactCustomKernel(128, 128, 128, solutions) is small
    assert preferredExactCustomKernel(256, 256, 256, solutions) is mid
    # 1040 = 16*65 and 528 = 16*33, so 256x128 does not divide it and MN is
    # below the big-tile bound either way.
    assert preferredExactCustomKernel(1040, 528, 1024, solutions) is mid
    assert preferredExactCustomKernel(2560, 16384, 2560, solutions) is big
    assert preferredExactCustomKernel(4096, 4096, 16384, solutions) is wgm


def test_big_plain_tile_needs_both_size_and_divisibility():
    solutions = _pureMxSolutions("BF8_BF8_Float_Float_Float")
    mid, big = solutions[1], solutions[2]

    # Big enough and 256x128 divides it.
    assert preferredExactCustomKernel(2560, 16384, 2560, solutions) is big
    assert preferredExactCustomKernel(1024, 1024, 2560, solutions) is big
    # Big enough but 256 does not divide M.
    assert preferredExactCustomKernel(1040, 1024, 2560, solutions) is mid
    # Divides, but MN is below the bound: 256x256x256 keeps 16x16x128.
    assert preferredExactCustomKernel(512, 512, 256, solutions) is mid


def test_small_mn_wgm_prefers_32x32x128():
    solutions = _pureMxSolutions("FP4_FP4_Half_Half_Float", withWgmSmall=True)
    wgmSmall, wgmBig = solutions[2], solutions[4]

    # K == _ROCROLLER_WGM_K turns workgroup mapping on; 512x512 is below the
    # 128x128 / 256x256 duopoly and has its own tile.
    assert preferredExactCustomKernel(512, 512, 4096, solutions) is wgmSmall
    # Just above the small-MN bound the duopoly takes over again.
    assert preferredExactCustomKernel(1024, 1024, 4096, solutions) is wgmBig
    # K below the threshold is not a WGM problem at all.
    assert preferredExactCustomKernel(512, 512, 2048, solutions) is solutions[1]


def test_pure_mx_3072_pins_to_256x256():
    """Regression pin.

    FP8xFP8 at 3072x3072x16384 lands on 256x256 only because the pure-MX family
    ships no 128x128 WGM kernel: want256 is False (not a six-bit pair, M and N
    are under 4096), so find(128, 128) is tried first and returns None. Adding a
    128x128 WGM kernel to this family would silently flip the pick. If this
    assert fails, that is what happened - decide deliberately, do not retune it.
    """
    pair = "FP8_FP8_Half_Half_Float"
    solutions = _pureMxSolutions(pair)
    assert preferredExactCustomKernel(3072, 3072, 16384, solutions) is solutions[3]

    withSmallWgm = _names(
        (pair, "32x32x64"),
        (pair, "128x128x128_WGM"),
        (pair, "256x256x128_WGM"),
    )
    assert preferredExactCustomKernel(3072, 3072, 16384, withSmallWgm) is withSmallWgm[1]


def test_pure_mx_adds_its_two_extra_exact_rows():
    solutions = _pureMxSolutions("FP4_FP4_Float_Float_Float", withWgmSmall=True)
    size64 = (64, 64, 1, 128, 64, 64, 128, 128)
    analyzer = _analyzer(
        solutions,
        exactWinners={size64: [0, 1000.0]},
        exactScores={size64: {idx: 1000.0 for idx in range(len(solutions))}},
    )
    analyzer._retainTiedExactCustomKernels()

    bigPlain = (2560, 16384, 1, 2560, 2560, 16384, 2560, 2560)
    wgmSmall = (512, 512, 1, 4096, 512, 512, 4096, 4096)
    assert analyzer.exactWinners[bigPlain][0] == 3    # 256x128x128
    assert analyzer.exactWinners[wgmSmall][0] == 2    # 32x32x128_WGM


def test_f6_library_does_not_grow_the_pure_mx_rows():
    f6 = "FP6_FP6_Half_Half_Float"
    solutions = _names((f6, "32x32x64"), (f6, "128x128x128_WGM"), (f6, "256x256x128_WGM"))
    size64 = (64, 64, 1, 128, 64, 64, 128, 128)
    analyzer = _analyzer(
        solutions,
        exactWinners={size64: [0, 1000.0]},
        exactScores={size64: {0: 1000.0, 1: 1000.0, 2: 1000.0}},
    )
    analyzer._retainTiedExactCustomKernels()

    assert (2560, 16384, 1, 2560, 2560, 16384, 2560, 2560) not in analyzer.exactWinners
    assert (512, 512, 1, 4096, 512, 512, 4096, 4096) not in analyzer.exactWinners


_CAPTURED_RR_KERNEL = (
    "RR_GEMM_TN_FP8_FP4_Half_Half_Float_SA_BE8M0_32_SB_BE8M0_32_WGT_256x128x128_UR_2_WGM_"
)


def test_a_rocroller_capture_gets_no_size_window():
    captured = _Kernel(_CAPTURED_RR_KERNEL, (256, 128, 128), True, "F8", "F4")
    stub = _names(("FP8_FP4_Half_Half_Float", "32x32x64"))[0]
    size = (1024, 1024, 1, 4096, 1024, 1024, 4096, 4096)
    analyzer = _analyzer([captured, stub], exactWinners={size: [0, 1000.0]})
    analyzer._assignCustomKernelSizePredicates()
    assert "CustomKernelSizePredicate" not in captured._state

    analyzer = _analyzer([captured, stub], exactWinners={size: [1, 1000.0]})
    analyzer._assignCustomKernelSizePredicates()
    assert stub["CustomKernelSizePredicate"][0] == {
        "tag": "SizeGreaterThan", "index": 0, "value": 1023
    }


_NON_MX_RR_KERNEL = (
    "RRGEMM_TN_half_half_half_half_float_WGTS64x64x64_WGS128x2_WGMXCC0_LABufferToLDS_"
    "LBBufferToLDS_SD1_LSABufferToVGPR_LSBBufferToVGPR_UNROLL0x0_SwizzleScale00_"
    "SwizzleTileSize0x0X0x0_PF4x1m1_M_98fd6c3c16c08d0e"
)


def test_a_capture_is_recognized_by_its_custom_config():
    assert isRocRollerCapture(_Kernel(_CAPTURED_RR_KERNEL, (256, 128, 128), True, "F8", "F4"))
    # Named like the family, but no checked-in custom.config declares it.
    assert not isRocRollerCapture(_names(("FP8_FP4_Half_Half_Float", "32x32x64"))[0])
    # A rocRoller capture without MX scales has no tile predicates to rely on.
    assert not isRocRollerCapture(_Kernel(_NON_MX_RR_KERNEL, (64, 64, 64), False, "H", "H"))
    generated = _Kernel(_CAPTURED_RR_KERNEL, (256, 128, 128), True, "F8", "F4")
    generated["CustomKernel"]["generated"] = True
    assert not isRocRollerCapture(generated)
