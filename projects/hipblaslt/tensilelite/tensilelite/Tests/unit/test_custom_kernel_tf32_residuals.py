# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every copy of the K loop of the TF32 kernel that converts its operands with the macro CVT makes
every step of each conversion.

CVT splits 8 floats into their bf16 parts and residuals in 24 steps, ids 0 to 23, which MAINLOOP
spreads over its MFMAs. A step left out, as one that a line comment swallows, keeps the registers it
writes at the values of an earlier K iteration. The loop copies are expansions of MAINLOOP, and those
with useLoop=0 drop its blocks for useLoop == 1, so a step inside such a block does not count.
custom_xfp32.yaml cannot see a missing step: its data, integers in [-100, 100], are exact in bf16, so
every residual is 0.
"""
import collections
import re

import pytest

from tensilelite.resources import custom_kernel_text

pytestmark = pytest.mark.unit

KERNEL = "Custom_Cijk_Alik_Bljk_S_MX_B_BIAS_HA_S_SAV_NTD_SK3_UserArgs_MT256x256x32_MI16x16x1_shortname0_gfx950"


def test_main_loop_makes_every_conversion_step():
    loop = re.search(r"^\.macro MAINLOOP\b.*?^\.endm", custom_kernel_text(KERNEL), re.M | re.S)
    assert loop, "no MAINLOOP macro"
    every_copy = re.sub(r"^\.if \\useLoop == 1\n.*?^\.endif", "", loop[0], flags=re.M | re.S)
    steps = collections.defaultdict(list)
    for call in re.finditer(r"^\s*CVT (\w+) (\d+) (\d+) (\d+)\b", every_copy, re.M):
        steps[call.group(1, 2, 3)].append(int(call[4]))
    assert steps, "MAINLOOP has no CVT calls"
    missing = {k: sorted(set(range(24)) - set(v)) for k, v in steps.items() if not set(range(24)) <= set(v)}
    assert not missing, "steps some loop copy leaves out, by (operand, first register, group): %s" % missing
