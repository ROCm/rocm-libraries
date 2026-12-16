# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regression tests for split-GSU kernel names."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from tensilelite.SolutionStructs.Naming import getKernelNameMin

_GSU_CONFIG = (
    Path(__file__).parent
    / "characterization"
    / "_codegen"
    / "data"
    / "test_data"
    / "_designed"
    / "gfx942"
    / "gsu.yaml"
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "gsu, expected",
    [
        (2, "Cij_Aik_Bjk_S_B_UserArgs_SN_GSUM_WGMXCC1"),
        (-1, "Cij_Aik_Bjk_S_B_UserArgs_SN_GSUM_WGMXCC1"),
        # Values that are not split variants keep their own name.
        (1, "Cij_Aik_Bjk_S_B_UserArgs_SN_WGMXCC1"),
        (0, "Cij_Aik_Bjk_S_B_UserArgs_SN_GSU0_WGMXCC1"),
    ],
    ids=["first_split_value", "automatic", "single_split", "disabled"],
)
def test_split_gsu_kernel_name_uses_multi_variant_and_preserves_state(gsu, expected):
    state = {
        "ProblemType": {"DataType": 0, "GroupedGemm": False},
        "GlobalSplitU": gsu,
        "WorkGroupMappingXCC": 1,
        "UseCustomMainLoopSchedule": False,
        "SpaceFillingAlgo": [],
    }
    original = deepcopy(state)

    assert getKernelNameMin(state, splitGSU=True) == expected
    assert state == original


def _single_gsu_config(tmp_path, gsu, splitGSU):
    config = yaml.safe_load(_GSU_CONFIG.read_text())
    config["GlobalParameters"]["SplitGSU"] = splitGSU
    [problem] = config["BenchmarkProblems"]
    for fork in problem[1]["ForkParameters"]:
        if "GlobalSplitU" in fork:
            fork["GlobalSplitU"] = [gsu]
        elif "GlobalSplitUAlgorithm" in fork:
            fork["GlobalSplitUAlgorithm"] = ["MultipleBuffer"]
        elif "GlobalSplitUWorkGroupMappingRoundRobin" in fork:
            fork["GlobalSplitUWorkGroupMappingRoundRobin"] = [False]
    path = tmp_path / "gsu.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


@pytest.mark.unit
@pytest.mark.parametrize("splitGSU", [False, True], ids=["nosplit", "split"])
@pytest.mark.parametrize("gsu", [3, -1])
def test_codegen_keeps_the_kernel_named_as_stamped(tmp_path, gsu, splitGSU):
    # The split-GSU epilogue turns ActivationFuncCall off while it is written.
    from config_harness import (
        _emit_one,
        _isolated_globals_with_isa,
        _solutions_from_config_unguarded,
        _toolchain_for,
    )
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    assembler, isaInfoMap = _toolchain_for("gfx942")
    with _isolated_globals_with_isa(isaInfoMap):
        solutions = _solutions_from_config_unguarded(
            _single_gsu_config(tmp_path, gsu, splitGSU), assembler, isaInfoMap
        )
        [kernel] = generateKernelObjectsFromSolutions(solutions)
        assert kernel["GlobalSplitU"] == gsu
        assert kernel["ActivationFuncCall"] is True
        before = getKernelNameMin(kernel, splitGSU)
        assert "_AFC1_" in before

        writer = KernelWriterAssembly(assembler, DebugConfig()._replace(splitGSU=splitGSU))
        _base, src, err = _emit_one(writer, kernel, splitGSU, False)

    assert err == 0
    assert kernel["ActivationFuncCall"] is True
    assert kernel["CustomKernel"]["generated"] is True
    assert kernel["CustomKernel"]["name"] == before
    unstamped = {k: v for k, v in kernel._state.items() if k != "CustomKernel"}
    assert getKernelNameMin(unstamped, splitGSU) == before
    assert f".amdhsa_kernel {before}\n" in src
