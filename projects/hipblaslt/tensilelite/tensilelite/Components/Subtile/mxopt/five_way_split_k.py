# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Five four-iteration splits retain the paired-token weight sharing map."""
from rocisa.code import Module, TextBlock


def five_way_split_k_slot(raw, target, scratch):
    local, weight, split, token = scratch
    lines = [f's_lshr_b32 s{local}, s{raw}, 3',
        f's_mul_i32 s{weight}, s{local}, 0xcccd', f's_lshr_b32 s{weight}, s{weight}, 18',
        f's_mul_i32 s{split}, s{weight}, 5', f's_sub_u32 s{split}, s{local}, s{split}',
        f's_and_b32 s{token}, 1, s{weight}', f's_lshr_b32 s{weight}, s{weight}, 1',
        f's_lshl_b32 s{weight}, s{weight}, 3', f's_and_b32 s{local}, 7, s{raw}',
        f's_add_u32 s{weight}, s{weight}, s{local}', f's_lshl_b32 s{weight}, s{weight}, 1',
        f's_add_u32 s{weight}, s{weight}, s{token}', f's_mul_i32 {target}, s{weight}, 5',
        f's_add_u32 {target}, {target}, s{split}']
    module = Module("five-way-split-k paired token map")
    module.add(TextBlock('\n'.join(lines)+'\n'))
    return module


def five_way_split_k_n32_slot(raw, target, scratch):
    local,tile,split,token = scratch
    lines = [f's_lshr_b32 s{local}, s{raw}, 3',f's_mul_i32 s{tile}, s{local}, 0xcccd',
        f's_lshr_b32 s{tile}, s{tile}, 18',f's_mul_i32 s{split}, s{tile}, 5',
        f's_sub_u32 s{split}, s{local}, s{split}',f's_lshl_b32 s{tile}, s{tile}, 3',
        f's_and_b32 s{token}, s{raw}, 7',f's_add_u32 s{tile}, s{tile}, s{token}',
        f's_mul_i32 {target}, s{tile}, 5',f's_add_u32 {target}, {target}, s{split}']
    module = Module("five-way-split-k N32 padded eight-XCD map")
    module.add(TextBlock('\n'.join(lines)+'\n'))
    return module


def five_way_split_k_n32_compact(module, scheduler, writer, local_reads=False):
    from rocisa.instruction import SSubU32, VAddU32
    from rocisa.container import sgpr, vgpr
    if not local_reads:
        module.add(SSubU32(dst=sgpr("LocalWriteBaseAddrB"),src0=sgpr("LocalWriteBaseAddrB"),src1=4096))
        return
    for reg in scheduler._emitter.tileInfoMap["B"].sharedVgprLROffset:
        module.add(VAddU32(dst=vgpr(reg),src0=-4096,src1=vgpr(reg)))
