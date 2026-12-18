# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Unit tests for WorkGroupMappingXCC (WGMXCC) kernel naming.

WorkGroupMappingXCC must be included in the kernel name because it generates different
kernel code for -1 (chunking) and other values (regular XCC mapping). This test checks
that kernel names include WGMXCC so kernels are not rejected as duplicates.
"""

from copy import deepcopy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Naming import getKernelNameMin, getKeyNoInternalArgs

pytestmark = pytest.mark.unit


def _minimal_kernel(*, work_group_mapping_xcc=-1):
    """Build the smallest kernel dict that exercises Naming._getName."""
    kernel = deepcopy(defaultSolution)
    kernel["ProblemType"] = {
        "OperationIdentifier": "Cijk_Ailk_Bljk",
        "DataType": 0,
        "DestDataType": 0,
        "ComputeDataType": 0,
        "GroupedGemm": False,
        "UseBeta": False,
        "UseBias": 0,
    }
    kernel["WorkGroupMappingXCC"] = work_group_mapping_xcc
    kernel["MacroTile0"] = 64
    kernel["MacroTile1"] = 32
    kernel["DepthU"] = 256
    kernel["MatrixInstM"] = 16
    kernel["MatrixInstN"] = 16
    kernel["MatrixInstB"] = 1
    kernel["MatrixInstruction"] = [16, 16, 1, 1]
    kernel["MIWaveTile"] = [2, 2]
    kernel["WorkGroup"] = [32, 4, 2]
    kernel["ISA"] = (9, 5, 0)
    return kernel


@pytest.mark.parametrize("work_group_mapping_xcc", [-1, 0, 2, 8])
def test_kernel_name_includes_wgmxcc(work_group_mapping_xcc):
  """Kernel names must include a WGMXCC tag for dedup and codegen lookup."""
  name = getKernelNameMin(_minimal_kernel(work_group_mapping_xcc=work_group_mapping_xcc), False)

  assert "WGMXCC" in name


def test_auto_wgmxcc_encodes_as_n1():
  """Runtime auto WGMXCC (-1) is abbreviated WGMXCCn1 in the kernel name."""
  name = getKernelNameMin(_minimal_kernel(work_group_mapping_xcc=-1), False)

  assert "WGMXCCn1" in name


def test_fixed_wgmxcc_encodes_as_one():
  """Any fixed WGMXCC value is normalized to WGMXCC1 in the kernel name."""
  name = getKernelNameMin(_minimal_kernel(work_group_mapping_xcc=8), False)

  assert "WGMXCC1" in name
  assert "WGMXCCn1" not in name


def test_auto_and_fixed_wgmxcc_produce_distinct_names():
  """Auto and fixed WGMXCC must not collapse to the same kernel name."""
  auto_name = getKernelNameMin(_minimal_kernel(work_group_mapping_xcc=-1), False)
  fixed_name = getKernelNameMin(_minimal_kernel(work_group_mapping_xcc=8), False)

  assert auto_name != fixed_name


def test_auto_and_fixed_wgmxcc_produce_distinct_dedup_keys():
  """getKeyNoInternalArgs must also distinguish auto from fixed WGMXCC."""
  auto_key = getKeyNoInternalArgs(_minimal_kernel(work_group_mapping_xcc=-1), False)
  fixed_key = getKeyNoInternalArgs(_minimal_kernel(work_group_mapping_xcc=8), False)

  assert "WGMXCC" in auto_key
  assert "WGMXCC" in fixed_key
  assert auto_key != fixed_key


@pytest.mark.parametrize("strategy,cluster,version,regenerate,expected", [
    ("StreamK", [2, 1], 0, False, 0),
    ("StreamK", [2, 1], 0, True, 2),
    ("StreamK", [1, 1], 0, True, 0),
    ("DataParallel", [1, 1], 1, True, 1),
])
def test_persistent_payload_marker_is_consistent_across_names(strategy, cluster, version, regenerate, expected):
    from tensilelite.ExecutionPolicy import normalize_execution_policy
    from tensilelite.SolutionStructs.Naming import getSolutionNameFull

    source = _minimal_kernel()
    source.update(TileProcessingStrategy=strategy, ClusterDim=cluster)
    source["InternalSupportParams"] = {"KernArgsVersion": 3, "PersistentLoopArgsVersion": version}
    normalized = normalize_execution_policy(source, regenerate=regenerate)
    for naming in (getKernelNameMin, getSolutionNameFull, getKeyNoInternalArgs):
        before, after = naming(source, False), naming(normalized, False)
        assert "SKCM" not in after
        if expected:
            assert f"_PLAV{expected}_" in after
        else:
            assert "_PLAV" not in after
        assert after.replace("_PLAV2", "") == before if expected == 2 else after == before


_XCC_VALUES = [1, 2, 4, 8]


def _xcc_kernels(**overrides):
    kernels = []
    for value in _XCC_VALUES:
        kernel = _minimal_kernel(work_group_mapping_xcc=value)
        kernel.update(overrides)
        kernels.append(kernel)
    return kernels


def test_fixed_xcc_solution_names_are_distinct():
    from tensilelite.SolutionStructs.Naming import getSolutionNameFull, getSolutionNameMin

    for naming in (getSolutionNameMin, getSolutionNameFull):
        names = [naming(kernel, False) for kernel in _xcc_kernels()]
        assert len(set(names)) == len(_XCC_VALUES)
        for value, name in zip(_XCC_VALUES, names):
            assert f"WGMXCC{value}" in name.split("_")


def test_fixed_xcc_kernel_identity_is_shared():
    from tensilelite.SolutionStructs.Naming import getKernelCompileKey, getKernelFileBase

    kernels = _xcc_kernels()
    for identity in (
        lambda k: getKernelNameMin(k, False),
        lambda k: getKernelCompileKey(k, False),
        lambda k: getKernelFileBase(False, k),
    ):
        assert len({identity(kernel) for kernel in kernels}) == 1
    assert "WGMXCC1" in getKernelNameMin(kernels[-1], False).split("_")


def test_auto_xcc_names_are_unchanged_and_distinct_from_fixed():
    from tensilelite.SolutionStructs.Naming import getSolutionNameFull

    auto = _minimal_kernel(work_group_mapping_xcc=-1)
    fixed = _minimal_kernel(work_group_mapping_xcc=1)
    assert "WGMXCCn1" in getKernelNameMin(auto, False).split("_")
    assert "WGMXCCn1" in getSolutionNameFull(auto, False).split("_")
    assert getKernelNameMin(auto, False) != getKernelNameMin(fixed, False)
    assert getSolutionNameFull(auto, False) != getSolutionNameFull(fixed, False)
    assert auto["WorkGroupMappingXCC"] == -1


@pytest.mark.parametrize("work_assignment", ["DynamicWorkQueue", "Hybrid"])
def test_raw_queue_rank_xcc_keeps_kernel_collapse_and_raw_solution_name(work_assignment):
    from tensilelite.SolutionStructs.Naming import getSolutionNameFull

    kernels = _xcc_kernels(WorkAssignment=work_assignment, PersistentXCCMapping=1)
    kernel_names = [getKernelNameMin(kernel, False) for kernel in kernels]
    expected = {1: "WGMXCC1", 2: "WGMXCC2", 4: "WGMXCC2", 8: "WGMXCC2"}
    for value, name in zip(_XCC_VALUES, kernel_names):
        assert expected[value] in name.split("_")
    solution_names = [getSolutionNameFull(kernel, False) for kernel in kernels]
    for value, name in zip(_XCC_VALUES, solution_names):
        assert f"WGMXCC{value}" in name.split("_")
    for kernel, value in zip(kernels, _XCC_VALUES):
        assert kernel["WorkGroupMappingXCC"] == value


def test_fixed_xcc_dedup_keys_are_distinct():
    keys = [getKeyNoInternalArgs(kernel, False) for kernel in _xcc_kernels()]
    assert len(set(keys)) == len(_XCC_VALUES)
