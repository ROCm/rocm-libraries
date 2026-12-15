# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Admit whichever of two in-flight peer-data batches proves every dword ready."""


def pipelined_polls_emit(writer, emit, value, peers, offset, poll, group, loads, loop, ready, peer_offsets, consume):
    second_ready = writer.labels.getNameInc('MxoptSecondPollReady')
    def issue(base):
        for batch,part in enumerate(loads):
            if peer_offsets is None:
                emit(f's_mov_b32 s{offset}, {part*16384}')
            soffset = peer_offsets[part] if peer_offsets is not None else f's{offset}'
            first = base+4*batch
            emit(f'buffer_load_dwordx4 v[{first}:{first+3}], v{value+48}, s[{peers}:{peers+3}], {soffset} offen offset:{group*1024} sc0 sc1')
    def check(base, target):
        emit(f'v_min_u32 v{value+50}, v{base}, v{base+1}')
        for word in range(2,4*len(loads)):
            emit(f'v_min_u32 v{value+50}, v{value+50}, v{base+word}')
        emit(f'v_cmp_eq_u32 vcc, 0, v{value+50}')
        emit(f's_cbranch_vccz label_{target}')
    emit(f's_mov_b32 s{poll}, 200000')
    issue(value+16)
    emit('s_sleep 3')
    emit(f'label_{loop}:')
    issue(value+76)
    emit(f's_waitcnt vmcnt({len(loads)})')
    check(value+16, ready)
    issue(value+16)
    emit(f's_waitcnt vmcnt({len(loads)})')
    check(value+76, second_ready)
    emit(f's_sub_u32 s{poll}, s{poll}, 1')
    emit(f's_cmp_eq_u32 s{poll}, 0')
    emit(f's_cbranch_scc0 label_{loop}')
    emit('s_trap 2 // neither peer-data batch became ready')
    emit('s_endpgm')
    emit(f'label_{second_ready}:')
    consume(value+76)
    emit(f'label_{ready}:')
    # The proven ready bank is consumed directly; the younger bank is disjoint.
