# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The native argument block the kernel reads matches the one hipBLASLt writes."""

import pathlib
import re

import pytest

from tensilelite.Common import GroupedNativeArgs as GNA

pytestmark = pytest.mark.unit

_SRC = pathlib.Path(__file__).resolve().parents[4] / "library/src/amd_detail/rocblaslt/src"


def _read(relative):
    path = _SRC / relative
    if not path.is_file():
        pytest.skip("hipBLASLt sources are not part of this installation")
    return path.read_text()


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
