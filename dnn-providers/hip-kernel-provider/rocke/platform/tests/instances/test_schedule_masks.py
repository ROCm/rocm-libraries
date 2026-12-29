# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The sched_group_barrier mask names in helpers/schedule.py match the AMDGPU
backend's bits, read from the installed LLVM's ``IntrinsicsAMDGPU.td`` (the
``int_amdgcn_sched_barrier`` comment, which ``sched_group_barrier`` points to).
The SchedGroupMask enum itself lives in a backend .cpp that no install ships."""

import os
import re
import shutil
import unittest
from pathlib import Path

from rocke.helpers import schedule
from rocke.tests.compiler_tools import require_tools_or_skip

# The td's description of each mask bit -> the schedule.py name it must match.
_TD_NAMES = {
    "VALU": "VALU",
    "SALU": "SALU",
    "MFMA/WMMA": "MFMA",
    "ALL VMEM": "VMEM",
    "VMEM read": "VMEM_READ",
    "VMEM write": "VMEM_WRITE",
    "ALL DS": "DS",
    "ALL DS read": "DS_READ",
    "ALL DS write": "DS_WRITE",
    "ALL TRANS": "TRANS",
    "TRANS": "TRANS",
}
_MASK_RE = re.compile(r"MASK = 0x0000 ([0-9A-Fa-f]{4}): (.+?) instructions may")


def _intrinsics_td():
    """``IntrinsicsAMDGPU.td`` of the LLVM next to ``llvm-objdump`` on PATH, else of
    ``$ROCM_PATH/llvm``; None when neither has it."""
    roots = []
    objdump = shutil.which("llvm-objdump")
    if objdump:
        roots.append(Path(objdump).resolve().parent.parent)
    roots.append(Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm")
    for root in roots:
        td = root / "include" / "llvm" / "IR" / "IntrinsicsAMDGPU.td"
        if td.is_file():
            return td
    return None


def _backend_masks():
    """{schedule.py name: bit} from the td's sched_barrier mask comment."""
    td = _intrinsics_td()
    if td is None:
        require_tools_or_skip("no LLVM IntrinsicsAMDGPU.td (llvm-objdump or ROCM_PATH)")
    masks = {}
    for bits, what in _MASK_RE.findall(td.read_text()):
        name = _TD_NAMES.get(what.strip())
        if name is not None:
            masks[name] = int(bits, 16)
    return td, masks


class TestScheduleMasks(unittest.TestCase):
    def test_masks_match_the_backend_bits(self):
        td, masks = _backend_masks()
        # Every class but TRANS is documented in every LLVM rocKE builds with; TRANS
        # (0x400) is checked when the installed td lists it (ROCm 7.1's does not).
        required = set(_TD_NAMES.values()) - {"TRANS"}
        self.assertTrue(required <= set(masks), f"{td} lists only {sorted(masks)}")
        for name, bit in masks.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(schedule, name), bit)

    def test_combined_and_split_memory_masks_are_distinct_bits(self):
        # VMEM / DS are their own bits that match every op of the class; they are
        # not the OR of the read and write bits.
        self.assertNotEqual(schedule.VMEM, schedule.VMEM_READ | schedule.VMEM_WRITE)
        self.assertNotEqual(schedule.DS, schedule.DS_READ | schedule.DS_WRITE)


if __name__ == "__main__":
    unittest.main()
