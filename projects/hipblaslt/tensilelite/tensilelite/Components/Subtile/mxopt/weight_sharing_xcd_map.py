# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Place both token tiles of each weight block on one XCD."""
from rocisa.code import Module, TextBlock


def weight_sharing_xcd_map_slot(raw, target, scratch):
    local,weight,split,token = scratch
    lines = [f's_lshr_b32 s{local}, s{raw}, 3',f's_and_b32 s{split}, 3, s{local}',
        f's_lshr_b32 s{local}, s{local}, 2',f's_and_b32 s{token}, 1, s{local}',
        f's_lshr_b32 s{weight}, s{local}, 1',f's_lshl_b32 s{weight}, s{weight}, 3',
        f's_and_b32 s{local}, 7, s{raw}',f's_add_u32 s{weight}, s{weight}, s{local}',
        f's_lshl_b32 s{weight}, s{weight}, 1',f's_add_u32 s{weight}, s{weight}, s{token}',
        f's_lshl_b32 {target}, s{weight}, 2',f's_add_u32 {target}, {target}, s{split}']
    module = Module("weight-sharing-xcd-map paired token tiles")
    module.add(TextBlock('\n'.join(lines)+'\n'))
    return module
