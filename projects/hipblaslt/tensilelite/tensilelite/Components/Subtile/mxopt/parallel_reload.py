# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reload all four split-K partials before their fixed-order sum."""


def parallel_reload_emit(emit, value, scalar, address, bytes_per_part=16384):
    # Each part owns one 16-VGPR block. The original accumulator block is reused
    # only after every partial is admitted by the full VMEM frontier.
    n32=bytes_per_part==4096
    for part in range(4):
        if part:
            emit(f"s_mov_b32 s{scalar[13]}, {part*bytes_per_part}")
        for chunk in range(4):
            first = value + (0 if n32 else 16) + part*16 + chunk*4
            offset = "0" if part == 0 else f"s{scalar[13]}"
            emit(f"buffer_load_dwordx4 v[{first}:{first+3}], v{address}, s[{scalar[0]}:{scalar[3]}], {offset} offen offset:{chunk*1024} sc0 sc1")
    emit("s_waitcnt vmcnt(0)")
    for part in range(1 if n32 else 0,4):
        for i in range(16):
            emit(f"v_add_f32 v{value+i}, v{value+i}, v{value+(0 if n32 else 16)+part*16+i}")
