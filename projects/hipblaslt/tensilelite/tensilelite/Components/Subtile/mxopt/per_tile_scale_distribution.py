# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Each wave copies its own 256-byte scale row into the packed ring stage."""
from rocisa.code import TextBlock


def per_tile_scale_distribution_gr(writer, state):
    wave = state['wave']
    srd = state['base']['B']
    row, origin = state['count'],state['base']['A']
    address = state['lr']['SA'][0]
    a,b = writer.sgprs['SrdMXSA'],writer.sgprs['SrdMXSB']
    lines = [f's_cmp_lt_u32 s{wave}, 2']
    lines += [f's_cselect_b32 s{srd+i}, s{a+i}, s{b+i}' for i in range(4)]
    lines += [f's_and_b32 s{row}, 1, s{wave}', f's_mul_i32 s{row}, s{row}, 5120',
        f's_lshl_b32 s{origin}, s{wave}, 8', f's_add_u32 s{origin}, 32768, s{origin}',
        f's_add_u32 s{origin}, s{origin}, s{state["write"]}',
        f'v_and_b32 v{address}, 15, v[vgprSerial]',f'v_lshlrev_b32 v{address}, 4, v{address}',
        f's_mov_b32 m0, s{origin}','s_nop 0','s_mov_b64 exec, 0xffff',
        f'buffer_load_dwordx4 v{address}, s[{srd}:{srd+3}], s{row} offen offset:0 lds',
        's_mov_b64 exec, -1']
    return [TextBlock(line+'\n') for line in lines]


def per_tile_scale_distribution_frontier(module, distance, bias=0):
    module.add(TextBlock(f's_waitcnt vmcnt({9*distance+bias})\ns_barrier // all wave scale rows landed\n'))
