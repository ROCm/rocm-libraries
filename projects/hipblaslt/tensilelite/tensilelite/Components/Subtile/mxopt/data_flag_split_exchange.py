# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Each split polls encoded peer data and reduces one accumulator group."""
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from rocisa.code import Module, Label, TextBlock
from tensilelite.Components.Subtile import mxopt


def data_flag_split_exchange_emit(writer, kernel):
    module = Module("data-flag-split-exchange distributed groups")
    fallback = Label(writer.labels.getNameInc("MxoptExchangeGeneric"), "")
    splits = (5 if mxopt.enabled(kernel, "five-way-split-k") else 4)
    iterations = 20//splits
    value = writer.vgprPool.checkOutAligned(96 if mxopt.enabled(kernel,"pipelined-polls") else 72,4,tag="mxopt encoded split exchange",preventOverflow=False)
    def emit(line):
        module.add(TextBlock(line+'\n'))
    for name,size in (("SizeI",1152),("SizeJ",128),("SizeL",5120),("skGrid",144),("skTiles",36)):
        emit(f's_cmp_eq_u32 s[sgpr{name}], {size}')
        emit(f's_cbranch_scc0 {fallback.getLabelName()}')
    mxopt.arrival_signal.arrival_signal_guards(writer, emit, fallback.getLabelName())
    with ExitStack() as leases:
        hoisted = data_flag_split_exchange_hoist_applies(kernel)
        # These registers remain leased by optional store arguments. Passing
        # the guards above makes those arguments dead on this terminal arm.
        own = leases.enter_context(nullcontext(SimpleNamespace(idx=writer.sgprs['SrdMXSA']))
            if hoisted else writer.allocTmpSgpr(4,alignment=4,tag="mxopt encoded own SRD")).idx
        peers = leases.enter_context(nullcontext(SimpleNamespace(idx=writer.sgprs['SrdMXSB']))
            if hoisted else writer.allocTmpSgpr(4,alignment=4,tag="mxopt encoded peer SRD")).idx
        index,offset,stride,poll = [leases.enter_context(writer.allocTmpSgpr(1,tag="mxopt encoded scalar")).idx for _ in range(4)]
        constants = leases.enter_context(writer.allocTmpSgpr(splits-1,tag="mxopt encoded peer offsets")).idx
        peer_offsets = {0:'0', **{part:f's{constants+part-1}' for part in range(1,splits)}}
        hoisted = data_flag_split_exchange_hoist_applies(kernel)
        if mxopt.enabled(kernel, "direct-epilogue-entry") and not hoisted:
            module.add(writer._mxoptDirectEpilogueEntry)
        data_flag_split_exchange_resources(emit, kernel, own, peers, offset)
        if hoisted:
            ready = Label(writer.labels.getNameInc("MxoptExchangeResourcesReady"), "")
            emit(f's_branch {ready.getLabelName()}')
            module.add(writer._mxoptDirectEpilogueEntry)
            for target,source in ((own,writer.sgprs['SrdMXSA']),(peers,writer.sgprs['SrdMXSB'])):
                if target == source:
                    continue
                for pair in (0,2):
                    emit(f's_mov_b64 s[{target+pair}:{target+pair+1}], s[{source+pair}:{source+pair+1}]')
            module.add(ready)
        if iterations == 4:
            emit(f's_lshr_b32 s{index}, s[sgprStreamKLocalStart], 2')
        else:
            emit(f's_mul_i32 s{index}, s[sgprStreamKLocalStart], 0xcccd')
            emit(f's_lshr_b32 s{index}, s{index}, 18')
        for i in range(16):
            emit(f'v_accvgpr_read_b32 v{value+i}, acc{i}')
        emit(f'v_and_b32 v{value+48}, 63, v[vgprSerial]')
        emit(f'v_lshlrev_b32 v{value+48}, 4, v{value+48}')
        emit(f'v_lshrrev_b32 v{value+49}, 6, v[vgprSerial]')
        emit(f'v_lshl_add_u32 v{value+48}, v{value+49}, 12, v{value+48}')
        # Reuse the same lane-to-output mapping as the direct BF16 store.
        if mxopt.variant(kernel,"epilogue-trim") == "splitk128":
            emit(f'v_mov_b32 v{value+51}, v{writer._mxoptHoistedSplitOutput}')
            writer.vgprPool.checkIn(writer._mxoptHoistedSplitOutput)
            d = writer.sgprs['SrdD']
            emit(f's_mov_b64 s[{d}:{d+1}], s[sgprAddressD:sgprAddressD+1]')
            emit(f's_mov_b32 s{d+2}, 0xfffff000')
            emit(f's_mov_b32 s{d+3}, Srd127_96')
        else:
            mxopt.direct_epilogue_entry.direct_epilogue_entry_output(writer, emit, value)
            emit(f'v_mov_b32 v{value+51}, v{value+24}')
        emit(f's_lshl_b32 s{stride}, s[sgprStrideD1J], 5')
        for part in range(1,splits):
            emit(f's_mov_b32 {peer_offsets[part]}, {part*16384}')
        labels = [writer.labels.getNameInc('MxoptExchangeGroup'+str(group)) for group in range(4)]
        for group in range(4):
            emit(f's_cmp_eq_u32 s{index}, {group}')
            emit(f's_cbranch_scc1 label_{labels[group]}')
        if splits == 5:
            for chunk in range(4):
                for word in range(4):
                    emit(f'v_add_u32_e64 v{value+56+chunk*4+word}, v{value+chunk*4+word}, 1 clamp')
                emit(f'buffer_store_dwordx4 v[{value+56+chunk*4}:{value+59+chunk*4}], v{value+48}, s[{own}:{own+3}], 0 offen offset:{chunk*1024}')
        emit('s_endpgm')
        for group in range(4):
            emit(f'label_{labels[group]}:')
            for chunk in range(4):
                if chunk == group:
                    continue
                for word in range(4):
                    emit(f'v_add_u32_e64 v{value+56+chunk*4+word}, v{value+chunk*4+word}, 1 clamp')
                emit(f'buffer_store_dwordx4 v[{value+56+chunk*4}:{value+59+chunk*4}], v{value+48}, s[{own}:{own+3}], 0 offen offset:{chunk*1024}')
            loop = writer.labels.getNameInc('MxoptDataPoll')
            ready = writer.labels.getNameInc('MxoptDataReady')
            loads = [part for part in range(splits) if part != group]
            def consume(first_peer):
                for word in range(4*len(loads)):
                    emit(f'v_add_u32 v{first_peer+word}, -1, v{first_peer+word}')
                regs = {group:value+group*4}
                regs.update({part:first_peer+4*batch for batch,part in enumerate(loads)})
                for pair in range(2):
                    dst = value+32+2*pair
                    a,b = regs[0]+2*pair,regs[1]+2*pair
                    emit(f'v_pk_add_f32 v[{dst}:{dst+1}], v[{a}:{a+1}], v[{b}:{b+1}]')
                    for part in range(2,splits):
                        peer = regs[part]+2*pair
                        emit(f'v_pk_add_f32 v[{dst}:{dst+1}], v[{dst}:{dst+1}], v[{peer}:{peer+1}]')
                for word in range(4):
                    emit(f'v_mov_b32 v{value+44+word}, 0')
                for part in loads:
                    emit(f'buffer_store_dwordx4 v[{value+44}:{value+47}], v{value+48}, s[{peers}:{peers+3}], {peer_offsets[part]} offen offset:{group*1024}')
                for pair in range(2):
                    first = value+32+2*pair
                    emit(f'v_pk_mul_f32 v[{first}:{first+1}], s[sgprAlpha:sgprAlpha+1], v[{first}:{first+1}] op_sel_hi:[0,1,1]')
                    emit(f'v_pk_add_f32 v[{first}:{first+1}], 0, v[{first}:{first+1}]')
                    emit(f'v_cvt_pk_bf16_f32 v{value+36+pair}, v{first}, v{first+1}')
                emit(f'v_and_b32 v{value+50}, 63, v[vgprSerial]')
                emit(f'v_xor_b32 v{value+50}, 16, v{value+50}')
                emit(f'v_lshlrev_b32 v{value+50}, 2, v{value+50}')
                for pair in range(2):
                    emit(f'ds_bpermute_b32 v{value+38+pair}, v{value+50}, v{value+36+pair}')
                emit('s_waitcnt lgkmcnt(0)')
                emit('s_mov_b32 exec_lo, 0xffff')
                emit('s_mov_b32 exec_hi, 0xffff')
                soffset = '0' if group<2 else f's{stride}'
                bits = ' nt' if kernel['NonTemporalD'] & 4 else ''
                emit(f'buffer_store_dwordx4 v[{value+36}:{value+39}], v{value+51}, s[sgprSrdD:sgprSrdD+3], {soffset} offen offset:{32*(group%2)}{bits}')
                emit('s_endpgm')
            if mxopt.enabled(kernel,"pipelined-polls"):
                mxopt.pipelined_polls.pipelined_polls_emit(
                    writer, emit, value, peers, offset, poll, group, loads,
                    loop, ready, peer_offsets, consume)
            else:
                emit(f's_mov_b32 s{poll}, 200000')
                emit(f'label_{loop}:')
                for batch,part in enumerate(loads):
                    first = value+16+4*batch
                    emit(f'buffer_load_dwordx4 v[{first}:{first+3}], v{value+48}, s[{peers}:{peers+3}], {peer_offsets[part]} offen offset:{group*1024} sc0 sc1')
                emit('s_waitcnt vmcnt(0)')
                emit(f'v_min_u32 v{value+50}, v{value+16}, v{value+17}')
                for word in range(2,4*len(loads)):
                    emit(f'v_min_u32 v{value+50}, v{value+50}, v{value+16+word}')
                emit(f'v_cmp_eq_u32 vcc, 0, v{value+50}')
                emit(f's_cbranch_vccz label_{ready}')
                emit(f's_sub_u32 s{poll}, s{poll}, 1')
                emit(f's_cmp_eq_u32 s{poll}, 0')
                emit(f's_cbranch_scc0 label_{loop}')
                emit('s_trap 2 // peer data did not become ready')
                emit('s_endpgm')
                emit(f'label_{ready}:')
            consume(value+16)
    writer.vgprPool.checkIn(value)
    module.add(fallback)
    return module


def data_flag_split_exchange_hoist_applies(kernel):
    return (mxopt.last_arrival_splitk.last_arrival_splitk_gate(kernel)
        and mxopt.enabled(kernel,"direct-epilogue-entry")
        and mxopt.variant(kernel,"scale-preload") == "splitk128")


def data_flag_split_exchange_resources(emit, kernel, own, peers, offset):
    splits = 5 if mxopt.enabled(kernel,"five-way-split-k") else 4
    emit(f's_lshl_b32 s{offset}, s[sgprPersistentWorkGroupIndex], 14')
    emit(f's_add_u32 s{offset}, s{offset}, 65536')
    emit(f's_add_u32 s{own}, s[sgprAddressFlags], s{offset}')
    emit(f's_addc_u32 s{own+1}, s[sgprAddressFlags+1], 0')
    emit(f's_mov_b32 s{own+2}, 16384')
    emit(f's_mov_b32 s{own+3}, Srd127_96')
    retained = (splits == 5 and data_flag_split_exchange_hoist_applies(kernel)
        and mxopt.enabled(kernel, "prologue-trim")
        and mxopt.prologue_trim.prologue_trim_splitk128_retains_geometry(kernel))
    if retained:
        # Four iterations per split: subtract this split's byte displacement
        # from its already formed own descriptor to obtain the tile base.
        emit(f's_lshl_b32 s{offset}, s[sgprStreamKLocalStart], 12')
        emit(f's_sub_u32 s{peers}, s{own}, s{offset}')
        emit(f's_subb_u32 s{peers+1}, s{own+1}, 0')
    elif splits == 5:
        emit(f's_mul_i32 s{offset}, s[sgprPersistentWorkGroupIndex], 0xcccd')
        emit(f's_lshr_b32 s{offset}, s{offset}, 18')
    else:
        emit(f's_lshr_b32 s{offset}, s[sgprPersistentWorkGroupIndex], 2')
    if not retained:
        emit(f's_mul_i32 s{offset}, s{offset}, {splits*16384}')
        emit(f's_add_u32 s{offset}, s{offset}, 65536')
        emit(f's_add_u32 s{peers}, s[sgprAddressFlags], s{offset}')
        emit(f's_addc_u32 s{peers+1}, s[sgprAddressFlags+1], 0')
    emit(f's_mov_b32 s{peers+2}, {splits*16384}')
    emit(f's_mov_b32 s{peers+3}, Srd127_96')


def data_flag_split_exchange_early_resources(writer, kernel, state):
    """Scale-panel SRDs are dead; retain workspace descriptors during compute."""
    module = Module("data-flag-split-exchange early workspace resources")
    def emit(line):module.add(TextBlock(line+'\n'))
    data_flag_split_exchange_resources(emit,kernel,writer.sgprs['SrdMXSA'],
        writer.sgprs['SrdMXSB'],state['base']['A'])
    return module
