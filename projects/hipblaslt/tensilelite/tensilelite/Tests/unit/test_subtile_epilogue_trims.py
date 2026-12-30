# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C SRD set-up of a data-parallel persistent subtile kernel moves to the head of the beta != 0 store tree.

A beta == 0 launch then skips the C SRD init and the C batch address math.
"""
import re
from types import SimpleNamespace

import pytest

from subtile_mxfp8_odd_test_helpers import emit_solution, make_params
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_ONE_BLOCK = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_DATA_PARALLEL = dict(TileProcessingStrategy="DataParallel", WorkAssignment="StaticGrid", GlobalSplitU=0,
                      GlobalSplitUAlgorithm="SingleBuffer", WorkGroup=[16, 4, 1])


def emit(gfx950_iim, assembler, mi, **over):
    params = make_params(gfx950_iim, mi, 256, 1, PrefetchLocalRead=1, **over)
    if "TileProcessingStrategy" in over:
        params.pop("StreamK")  # Conflicts with the explicit TileProcessingStrategy.
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol.get("Valid"), "solution rejected"
    return emit_solution(assembler, sol)


_C_SRD_INIT = "label_RegularSrdInitializationC:"
_BETA_TREE = "label_GW_B1_GSU1:"
_BETA_BRANCH = "s_cbranch_scc0 label_GW_B1_GSU1"


@pytest.fixture(scope="module")
def data_parallel(gfx950_iim, assembler):
    return emit(gfx950_iim, assembler, _ONE_BLOCK, **_DATA_PARALLEL)


@pytest.fixture(scope="module")
def not_persistent(gfx950_iim, assembler):
    return emit(gfx950_iim, assembler, _ONE_BLOCK, WorkGroup=[16, 4, 1])


# ---------------------------------------------------------------------------
# C SRD set-up in the beta != 0 store tree.
# ---------------------------------------------------------------------------

def _uses_of_srd_c(text):
    """Lines that read or write SrdC, not the .set that names the register."""
    return [line for line in text.splitlines() if "sgprSrdC" in line and not line.startswith(".set")]


def test_c_srd_is_set_up_once_at_the_head_of_the_beta_tree(data_parallel):
    assert data_parallel.count(_C_SRD_INIT) == 1
    tree = data_parallel.index(_BETA_TREE)
    assert tree < data_parallel.index(_C_SRD_INIT) < data_parallel.index("label_GW_B1_FD0_GSU1:")


def test_c_srd_is_not_touched_before_the_beta_branch(data_parallel):
    assert _BETA_BRANCH in data_parallel
    assert not _uses_of_srd_c(data_parallel[:data_parallel.index(_BETA_BRANCH)])


def _beta_zero_regions(text):
    """Text of every label_GW_B0_* region, inline and deferred, up to the next label_GW_B0_* or label_GW_B1_*."""
    parts = re.split(r"^(?=label_GW_B[01]_)", text, flags=re.M)
    return [part for part in parts if part.startswith("label_GW_B0_")]


def test_beta_zero_tree_does_not_use_c(data_parallel):
    regions = _beta_zero_regions(data_parallel)
    assert any("_Deferred:" in region.splitlines()[0] for region in regions), "no deferred beta 0 block"
    for region in regions:
        assert not _uses_of_srd_c(region), region.splitlines()[0]
        assert "StrideC1J" not in region, region.splitlines()[0]


def test_c_batch_address_math_moves_with_the_srd(data_parallel):
    head = data_parallel[:data_parallel.index(_BETA_BRANCH)]
    assert "label_StridedBatchedGemmLoadC:" not in head
    assert "label_StridedBatchedGemmLoadD:" in head
    assert "label_StridedBatchedGemmLoadC:" in data_parallel[data_parallel.index(_BETA_TREE):]


def test_beta_tree_still_loads_c_through_the_srd(data_parallel):
    beta_tree = data_parallel[data_parallel.index(_BETA_TREE):]
    assert "buffer_load" in beta_tree
    assert "s[sgprSrdC:sgprSrdC+3]" in beta_tree


def test_kernel_without_persistence_keeps_c_next_to_d(not_persistent):
    # The deferred set-up reads AddressC, which a non-persistent kernel releases after the init.
    assert not_persistent.count(_C_SRD_INIT) == 1
    assert not_persistent.index(_C_SRD_INIT) < not_persistent.index(_BETA_BRANCH)


# ---------------------------------------------------------------------------
# The guard of the C SRD move.
# ---------------------------------------------------------------------------

def _guard_inputs(**over):
    kernel = {"UseSubtileImpl": True, "BufferStore": True, "ProblemType": {"UseBeta": True},
              "TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid",
              "GlobalSplitU": 0, "AdaptiveGemm": 0}
    states = {"doShadowInit": 0, "postLoopStoreInNll": False, "useGateResidual": False}
    for key, value in over.items():
        if key in states:
            states[key] = value
        elif key == "UseBeta":
            kernel["ProblemType"]["UseBeta"] = value
        else:
            kernel[key] = value
    return SimpleNamespace(states=SimpleNamespace(**states), db={"CheckStoreC": -1}), kernel


@pytest.mark.parametrize("over, expected", [
    ({}, True),
    ({"TileProcessingStrategy": "StreamK"}, False),
    ({"TileProcessingStrategy": "None"}, False),
    ({"GlobalSplitU": 1}, False),
    ({"postLoopStoreInNll": True}, False),
    ({"UseBeta": False}, False),
    ({"useGateResidual": True}, False),
    ({"doShadowInit": 1}, False),
    ({"AdaptiveGemm": 1}, False),
    ({"UseSubtileImpl": False}, False),
])
def test_c_srd_move_guard(over, expected):
    writer, kernel = _guard_inputs(**over)
    assert KernelWriterAssembly.cSrdSetupInBetaPath(writer, kernel) is expected
