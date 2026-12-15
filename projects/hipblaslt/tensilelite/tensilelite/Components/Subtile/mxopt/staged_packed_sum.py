# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Sum fixed-order peer partials as their VMEM frontiers become ready."""


def staged_packed_sum_emit(emit, value, scalar, address, own=None, bytes_per_part=16384, parts=4):
    loads = [part for part in range(parts) if part != own]
    if own is not None:
        for i in range(16):
            emit(f'v_accvgpr_read_b32 v{value+16+own*16+i}, acc{i}')
    for part in loads:
        if part:
            emit(f's_mov_b32 s{scalar[13]}, {part*bytes_per_part}')
        for chunk in range(4):
            first = value+16+part*16+chunk*4
            offset = '0' if part == 0 else f's{scalar[13]}'
            emit(f'buffer_load_dwordx4 v[{first}:{first+3}], v{address}, s[{scalar[0]}:{scalar[3]}], {offset} offen offset:{chunk*1024} sc0 sc1')
    for part in range(1,parts):
        younger = 4*sum(peer>part for peer in loads)
        emit(f's_waitcnt vmcnt({younger})')
        for pair in range(8):
            dst,peer = value+2*pair,value+16+part*16+2*pair
            first = value+16+2*pair if part == 1 else dst
            emit(f'v_pk_add_f32 v[{dst}:{dst+1}], v[{first}:{first+1}], v[{peer}:{peer+1}]')
