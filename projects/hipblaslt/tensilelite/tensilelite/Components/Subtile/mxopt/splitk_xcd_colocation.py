# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Keep every N32 tile's split workgroups on one of eight XCDs."""
from rocisa.code import Module, TextBlock
from tensilelite.Components.Subtile import mxopt


def splitk_xcd_colocation_n32_gate(kernel):
    return (mxopt.variant(kernel, "splitk-xcd-colocation") == "n32"
            and kernel.get("MxDescriptorM") in (1152, 1792)
            and kernel.get("MxDescriptorN") == 32
            and kernel["WorkGroupMappingXCC"] == 8)


def splitk_xcd_colocation_n32_slot(raw, target, scratch):
    tile,split = scratch[:2]
    lines = [f's_lshr_b32 s{tile}, s{raw}, 5',f's_lshl_b32 s{tile}, s{tile}, 3',
        f's_and_b32 s{split}, s{raw}, 7',f's_add_u32 s{tile}, s{tile}, s{split}',
        f's_lshl_b32 s{tile}, s{tile}, 2',f's_lshr_b32 s{split}, s{raw}, 3',
        f's_and_b32 s{split}, s{split}, 3',f's_add_u32 {target}, s{tile}, s{split}']
    module = Module("splitk-xcd-colocation N32 padded eight-XCD map")
    module.add(TextBlock('\n'.join(lines)+'\n'))
    return module

