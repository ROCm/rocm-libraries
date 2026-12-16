# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Naming import (
    getKernelCompileKey,
    getKernelFileBase,
    getKernelNameMin,
    getKeyNoInternalArgs,
    getSolutionNameFull,
    getSolutionNameMin,
)
from tensilelite.create_library.run import (
    groupKernelRecords,
    passPostKernelInfoToLibrary,
    passPostKernelInfoToSolution,
)


class _Solution:
    def __init__(self, kernel):
        self._kernel = kernel
        self._state = {}

    def getKernels(self):
        return [self._kernel]


def _kernel():
    kernel = deepcopy(defaultSolution)
    kernel["ProblemType"] = {
        "OperationIdentifier": "Cijk_Ailk_Bjlk",
        "DataType": 0,
        "DestDataType": 0,
        "ComputeDataType": 0,
        "GroupedGemm": False,
        "UseBeta": False,
        "UseBias": 0,
    }
    kernel.update(
        {
            "KernelLanguage": "Assembly",
            "MacroTile0": 64,
            "MacroTile1": 32,
            "DepthU": 256,
            "MatrixInstM": 16,
            "MatrixInstN": 16,
            "MatrixInstB": 1,
            "MatrixInstruction": [16, 16, 1, 1],
            "MIWaveTile": [2, 2],
            "WorkGroup": [32, 4, 2],
            "ISA": (9, 5, 0),
            "TileProcessingStrategy": "StreamK",
            "WorkAssignment": "StaticGrid",
        }
    )
    return kernel


@pytest.mark.parametrize(
    "parameter,value,tag",
    [
        ("DebugStreamK", 1, "DSK1"),
        ("StreamKAtomic", 1, "SKA1"),
        ("MbskPrefetchMethod", 1, "MPM1"),
        ("DebugPersistentKernelLoopForever", True, "DPKLF1"),
        ("DebugDisableInstrMask", 5, "DDIM5"),
    ],
)
def test_code_changing_modes_have_distinct_names(parameter, value, tag):
    baseline = _kernel()
    variant = _kernel()
    variant[parameter] = value

    assert getKernelNameMin(baseline, False) != getKernelNameMin(variant, False)
    assert getKernelCompileKey(baseline, False) != getKernelCompileKey(variant, False)
    assert tag in getKernelNameMin(variant, False)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("DebugStreamK", 1),
        ("StreamKAtomic", 1),
        ("MbskPrefetchMethod", 1),
        ("DebugPersistentKernelLoopForever", True),
        ("DebugDisableInstrMask", 5),
    ],
)
def test_code_changing_modes_form_two_compile_groups(parameter, value):
    baseline = _kernel()
    variant = _kernel()
    variant[parameter] = value

    groups = groupKernelRecords([baseline, variant], False)

    assert len(groups) == 2
    assert groups[0].baseName != groups[1].baseName
    assert all(len(group.aliases) == 1 for group in groups)


def test_debug_disable_instr_mask_off_keeps_name():
    kernel = _kernel()
    assert "DDIM" not in getKernelNameMin(kernel, False)


def test_runtime_internal_args_share_one_compile_group():
    first = _kernel()
    second = _kernel()
    second["WorkGroupMapping"] = 8
    second["StaggerU"] = 32

    groups = groupKernelRecords([first, second], False)

    assert getKernelCompileKey(first, False) == getKernelCompileKey(second, False)
    assert len(groups) == 1
    assert groups[0].aliases == (first, second)


@pytest.mark.parametrize(
    "parameter,first,second",
    [
        ("NoReject", False, True),
        ("AssertAIGreaterThanEqual", -1, 4),
        # Shipped gfx90a Equality/GridBased records retain different legacy
        # ThreadTile values, while matrix instructions use MIWaveTile instead.
        ("ThreadTile", [1, 1], [1, 16]),
    ],
)
def test_validation_only_variants_share_one_compile_group(
    parameter, first, second
):
    kernels = [_kernel(), _kernel()]
    kernels[0][parameter] = first
    kernels[1][parameter] = second

    groups = groupKernelRecords(kernels, False)

    assert len(groups) == 1
    assert groups[0].aliases == tuple(kernels)


def test_wgmxcc_names_follow_codegen_categories():
    ordinary = [_kernel(), _kernel()]
    ordinary[0]["WorkGroupMappingXCC"] = 1
    ordinary[1]["WorkGroupMappingXCC"] = 8
    assert getKernelNameMin(ordinary[0], False) == getKernelNameMin(ordinary[1], False)

    skxcc = [_kernel(), _kernel()]
    for kernel, value in zip(skxcc, (1, 8)):
        kernel["WorkAssignment"] = "DynamicWorkQueue"
        kernel["PersistentXCCMapping"] = 1
        kernel["WorkGroupMappingXCC"] = value
    assert getKernelNameMin(skxcc[0], False) != getKernelNameMin(skxcc[1], False)
    assert getKernelCompileKey(skxcc[0], False) != getKernelCompileKey(skxcc[1], False)
    # WorkAssignment.usesRawQueueRank tests > 1; the exact fixed count is
    # supplied at runtime, so 2 and 8 follow the same generated branch.
    another_fixed = deepcopy(skxcc[1])
    another_fixed["WorkGroupMappingXCC"] = 2
    assert len(groupKernelRecords([skxcc[1], another_fixed], False)) == 1


def test_distinct_compile_keys_cannot_share_an_artifact(monkeypatch):
    import tensilelite.create_library.run as run

    kernels = [_kernel(), _kernel()]
    kernels[1]["ISA"] = (9, 4, 2)
    keys = iter(("first", "second"))
    monkeypatch.setattr(run, "getKernelCompileKey", lambda kernel, split: next(keys))
    monkeypatch.setattr(run, "getKernelNameMin", lambda kernel, split: "same")
    monkeypatch.setattr(run, "getKernelFileBase", lambda split, kernel: "same")

    with pytest.raises(RuntimeError, match="Distinct kernel compile keys"):
        run.groupKernelRecords(kernels, False)


def _register_allocation_warnings(capsys):
    return [
        line
        for line in capsys.readouterr().out.splitlines()
        if "StinkyTofuRegisterAllocation" in line
    ]


def test_register_allocation_configs_with_one_mode_share_a_kernel(capsys):
    # The name records only the mode, so these are one kernel, built with the
    # first config. classes=vs is the default, and the two spellings of the
    # scalar config are one warning.
    kernels = [_kernel(), _kernel(), _kernel()]
    kernels[0]["StinkyTofuRegisterAllocation"] = "2,classes=vs"
    kernels[1]["StinkyTofuRegisterAllocation"] = "2,classes=s"
    kernels[2]["StinkyTofuRegisterAllocation"] = "apply,classes=s"

    [group] = groupKernelRecords(kernels, False)

    assert group.representative is kernels[0]
    assert group.aliases == tuple(kernels)
    [warning] = _register_allocation_warnings(capsys)
    assert "'2,classes=s' is not built for 2 kernel(s)" in warning
    assert "an earlier kernel with 2," in warning


def test_spellings_of_one_register_allocation_config_are_not_merges(capsys):
    kernels = [_kernel(), _kernel()]
    kernels[0]["StinkyTofuRegisterAllocation"] = "apply"
    kernels[1]["StinkyTofuRegisterAllocation"] = 2

    assert len(groupKernelRecords(kernels, False)) == 1
    assert _register_allocation_warnings(capsys) == []


def test_metadata_fans_out_to_all_placement_aliases():
    kernels = [_kernel(), _kernel()]
    kernels[0]["codeObjectFile"] = "first"
    kernels[1]["codeObjectFile"] = "second"
    groups = groupKernelRecords(kernels, False)
    solutions = [_Solution(kernel) for kernel in kernels]
    result = SimpleNamespace(
        cuoccupancy=3,
        pgr=2,
        mathclk=4,
        customKernelDef=None,
        ldsNumBytes=1024,
        loopIters=8,
        subtileUnitScaleVgpr=5,
        ldsOffsetBias=512,
    )

    passPostKernelInfoToSolution(
        [result], [groups[0].representative], solutions, False
    )

    assert [solution._state["CUOccupancy"] for solution in solutions] == [3, 3]
    assert [solution._state["PrefetchGlobalRead"] for solution in solutions] == [2, 2]
    assert [solution._state["LdsNumBytes"] for solution in solutions] == [1024, 1024]
    assert [solution._state["LoopIters"] for solution in solutions] == [8, 8]
    # Values codegen leaves on the kernel it generated reach only that solution: in-process
    # codegen does not touch the alias either.
    assert solutions[0]._state["_subtileUnitScaleVgpr"] == 5
    assert solutions[0]._state["LdsOffsetBias"] == 512
    assert "_subtileUnitScaleVgpr" not in solutions[1]._state
    assert "LdsOffsetBias" not in solutions[1]._state


def test_thread_tile_distinguishes_non_matrix_kernels():
    kernels = [_kernel(), _kernel()]
    for kernel, tile in zip(kernels, ([1, 1], [1, 16])):
        del kernel["MatrixInstM"]
        kernel["ThreadTile"] = tile
    assert len(groupKernelRecords(kernels, False)) == 2


def test_collection_preserves_all_placement_aliases():
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    kernels = [_kernel(), _kernel()]
    kernels[1]["codeObjectFile"] = "other"
    collected = generateKernelObjectsFromSolutions([_Solution(k) for k in kernels])
    groups = groupKernelRecords(collected, False)
    assert len(groups) == 1
    assert groups[0].aliases == tuple(kernels)


# A generated CustomKernel stamp saved in a logic file goes stale when its
# parameters are edited; names must follow the parameters, not the stamp.


def _afcKernel(afc):
    kernel = _kernel()
    kernel["ActivationFuncCall"] = afc
    return kernel


def _staleStamped(splitGSU=False):
    """An AFC0 kernel carrying the generated stamp of its AFC1 version."""
    stamped = _afcKernel(False)
    stamped["CustomKernel"] = {
        "name": getKernelNameMin(_afcKernel(True), splitGSU),
        "generated": True,
    }
    return stamped


@pytest.mark.parametrize("splitGSU", [False, True])
def test_stale_generated_stamp_is_ignored_by_every_name(splitGSU):
    plain = _afcKernel(False)
    stamped = _staleStamped(splitGSU)
    assert "_AFC0_" in getKernelNameMin(plain, splitGSU)
    assert "_AFC1_" in stamped["CustomKernel"]["name"]

    assert getKernelNameMin(stamped, splitGSU) == getKernelNameMin(plain, splitGSU)
    assert getKernelCompileKey(stamped, splitGSU) == getKernelCompileKey(plain, splitGSU)
    assert getKernelFileBase(splitGSU, stamped) == getKernelFileBase(splitGSU, plain)
    assert getKeyNoInternalArgs(stamped, splitGSU) == getKeyNoInternalArgs(plain, splitGSU)
    assert getSolutionNameMin(stamped, splitGSU) == getSolutionNameMin(plain, splitGSU)
    assert getSolutionNameFull(stamped, splitGSU) == getSolutionNameFull(plain, splitGSU)


def test_parameters_drive_the_name_of_a_stamped_kernel():
    afc0 = _afcKernel(False)
    afc1 = _afcKernel(True)
    for kernel in (afc0, afc1):
        kernel["CustomKernel"] = {"name": "stamped_kernel", "generated": True}

    assert "_AFC0_" in getKernelNameMin(afc0, False)
    assert "_AFC1_" in getKernelNameMin(afc1, False)
    assert getKernelCompileKey(afc0, False) != getKernelCompileKey(afc1, False)


@pytest.mark.parametrize("splitGSU", [False, True])
def test_stale_stamp_and_unstamped_twin_build_one_kernel(splitGSU):
    plain = _afcKernel(False)
    stamped = _staleStamped(splitGSU)

    [group] = groupKernelRecords([plain, stamped], splitGSU)
    assert group.aliases == (plain, stamped)
    assert group.baseName == getKernelFileBase(splitGSU, plain)


def test_stale_stamp_twin_finds_the_codegen_result():
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    # Collection keeps one kernel for both; the stamped solution must find its result.
    plain = _afcKernel(False)
    stamped = _staleStamped()
    kernels = generateKernelObjectsFromSolutions([_Solution(plain), _Solution(stamped)])
    assert kernels == [plain]

    library = SimpleNamespace(
        solutions={
            index: SimpleNamespace(
                originalSolution=_Solution(kernel), sizeMapping=SimpleNamespace()
            )
            for index, kernel in enumerate((plain, stamped))
        },
        lazyLibraries={},
    )
    result = SimpleNamespace(cuoccupancy=1, mathclk=2, customKernelDef=None)
    passPostKernelInfoToLibrary([result], kernels, {"gfx950": library}, False)

    for sol in library.solutions.values():
        assert sol.sizeMapping.CUOccupancy == 1
        assert sol.sizeMapping.MathClocksUnrolledLoop == 2
