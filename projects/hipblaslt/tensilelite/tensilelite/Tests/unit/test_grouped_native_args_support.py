# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Which grouped kernels read the native argument block (SupportGroupedNativeArgs)."""

import copy
import sys
from pathlib import Path

import pytest
import yaml

from config_harness import _isolated_globals_with_isa, _toolchain_for
from tensilelite import LibraryIO

pytestmark = pytest.mark.unit

_LOGIC = (Path(__file__).resolve().parents[4] / "library/src/amd_detail/rocblaslt/src/Tensile/Logic"
          / "asm_full/gfx950/gfx950/GridBased/gfx950_Cijk_Alik_Bljk_HHS_BH_Bias_GG_HAS_SAV_UserArgs.yaml")


@pytest.fixture(scope="module")
def nativeState():
    """The state of a checked-in gfx950 grouped kernel, after derivation."""
    if not _LOGIC.is_file():
        pytest.skip("hipBLASLt logic files are not part of this installation")
    data = yaml.load(_LOGIC.read_text(), Loader=yaml.CSafeLoader)
    if isinstance(data, list):
        data = LibraryIO.parseLibraryLogicList(data, str(_LOGIC))
    assembler, isaInfoMap = _toolchain_for("gfx950")
    with _isolated_globals_with_isa(isaInfoMap):
        logic = LibraryIO.parseLibraryLogicData(
            data, str(_LOGIC), assembler, False, False, False, isaInfoMap, False)
    return logic.solutions[0].getAttributes()


def _supported(state):
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    return sys.modules["tensilelite.SolutionStructs.Solution"]._supportGroupedNativeArgs(state)


def test_the_grouped_kernel_reads_native_arguments(nativeState):
    assert _supported(nativeState)


@pytest.mark.parametrize("feature", ["UseGateResidual", "OutputPeerD", "OutputAmaxD"])
def test_arguments_outside_the_record_keep_records(nativeState, feature):
    # The kernel reads these from the regular arguments, which the native block overwrites.
    state = copy.copy(nativeState)
    state["ProblemType"] = copy.deepcopy(nativeState["ProblemType"])
    state["ProblemType"][feature] = True
    assert not _supported(state)
