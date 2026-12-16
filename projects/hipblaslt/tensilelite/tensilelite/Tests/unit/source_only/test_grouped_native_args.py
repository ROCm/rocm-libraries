# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The native grouped argument block: its layout matches the one hipBLASLt writes, and which
grouped kernels read it (SupportGroupedNativeArgs)."""

import copy
import pathlib
import re
import sys

import pytest
import yaml

from config_harness import _isolated_globals_with_isa, _toolchain_for
from logic_corpus import needs_logic_corpus, require_logic_file
from tensilelite import LibraryIO
from tensilelite.Common import GroupedNativeArgs as GNA

pytestmark = pytest.mark.unit

_HIPBLASLT_ROOT = pathlib.Path(__file__).resolve().parents[5]
_SRC = _HIPBLASLT_ROOT / "library" / "src" / "amd_detail" / "rocblaslt" / "src"
_LOGIC = "gfx950/gfx950/GridBased/gfx950_Cijk_Alik_Bljk_HHS_BH_Bias_GG_HAS_SAV_UserArgs.yaml"


def _read(relative):
    return (_SRC / relative).read_text(encoding="utf-8")


def test_flag_bit_and_offset_match_the_host():
    header = _read("include/tensile_host.hpp")
    flag = re.search(r"kGroupedNativeArgsFlag\s*=\s*1u\s*<<\s*(\d+)\s*;", header)
    offset = re.search(r"kGroupedNativeArgsOffset\s*=\s*(\d+)\s*;", header)
    assert flag and int(flag.group(1)) == GNA.NATIVE_FLAG_BIT
    assert offset and int(offset.group(1)) == GNA.NATIVE_BASE


def test_slots_and_record_tail_match_the_encoder():
    source = _read("rocblaslt_grouped_matmul.cpp")
    enum = re.search(r"enum Slot\s*:\s*int\s*\{([^}]*)\}", source)
    assert enum
    hostSlots = [name.strip()[1:].upper() for name in enum.group(1).split(",") if name.strip()]
    pySlots = sorted((value, name[len("SLOT_"):].replace("_", ""))
                     for name, value in vars(GNA).items() if name.startswith("SLOT_"))
    assert [value for value, _ in pySlots] == list(range(len(pySlots)))
    assert hostSlots == [name for _, name in pySlots]
    assert len(hostSlots) == GNA.slotCount(True)
    assert hostSlots.index("D") + 1 == GNA.slotCount(False)

    tail = re.search(r"static_assert\(kTail == (\d+) && kTailMX == (\d+)", source)
    assert tail
    assert int(tail.group(1)) == GNA.recordTailOffset(False)
    assert int(tail.group(2)) == GNA.recordTailOffset(True)


@pytest.fixture(scope="module")
def nativeState():
    """The state of a checked-in gfx950 grouped kernel, after derivation."""
    path = require_logic_file(_LOGIC)
    data = yaml.load(path.read_text(), Loader=yaml.CSafeLoader)
    if isinstance(data, list):
        data = LibraryIO.parseLibraryLogicList(data, str(path))
    assembler, isaInfoMap = _toolchain_for("gfx950")
    with _isolated_globals_with_isa(isaInfoMap):
        logic = LibraryIO.parseLibraryLogicData(
            data, str(path), assembler, False, False, False, isaInfoMap, False)
    return logic.solutions[0].getAttributes()


def _supported(state):
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    return sys.modules["tensilelite.SolutionStructs.Solution"]._supportGroupedNativeArgs(state)


@needs_logic_corpus
def test_the_grouped_kernel_reads_native_arguments(nativeState):
    assert _supported(nativeState)


@needs_logic_corpus
@pytest.mark.parametrize("feature", ["UseGateResidual", "OutputPeerD", "OutputAmaxD"])
def test_arguments_outside_the_record_keep_records(nativeState, feature):
    # The kernel reads these from the regular arguments, which the native block overwrites.
    state = copy.copy(nativeState)
    state["ProblemType"] = copy.deepcopy(nativeState["ProblemType"])
    state["ProblemType"][feature] = True
    assert not _supported(state)


@needs_logic_corpus
@pytest.mark.parametrize("feature, mode", [("UseBias", 3), ("UseScaleAlphaVec", 3), ("UseScaleAlphaVec", 7)])
def test_a_record_with_factor_dim_keeps_records(nativeState, feature, mode):
    # Mode 3 (7 with the device scalar bit) adds factorDim to the record.
    state = copy.copy(nativeState)
    state["ProblemType"] = copy.deepcopy(nativeState["ProblemType"])
    state["ProblemType"][feature] = mode
    assert not _supported(state)
