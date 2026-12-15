# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Replace the fixed four-part StreamK reducer without changing its K loop."""
from contextlib import ExitStack
from rocisa.code import Module, Label, TextBlock
from rocisa.container import sgpr
from tensilelite.Components.Subtile import mxopt


def last_arrival_splitk_gate(kernel):
    pt = kernel["ProblemType"]
    return (tuple(kernel["ISA"]) == (9, 5, 0) and kernel["UseSubtileImpl"]
        and kernel.get("MxDescriptorM") == 1152 and kernel.get("MxDescriptorN") == 128
        and kernel["MacroTile0"] == 64 and kernel["MacroTile1"] == 64
        and kernel["DepthU"] == 256 and kernel["NumThreads"] == 256
        and kernel["TileProcessingStrategy"] == "StreamK"
        and kernel["WorkAssignment"] == "StaticGrid" and not kernel["MIArchVgpr"]
        and kernel["GlobalSplitU"] == 0 and pt["MXBlockA"] == 32 and pt["MXBlockB"] == 32
        and pt["TransposeA"] and not pt["TransposeB"]
        and pt["DataType"].isFloat8() and pt["DestDataType"].isBFloat16())


def last_arrival_splitk_n32_gate(kernel):
    pt = kernel["ProblemType"]
    return (mxopt.variant(kernel, "last-arrival-splitk") == "n32"
        and tuple(kernel["ISA"]) == (9, 5, 0) and kernel["UseSubtileImpl"]
        and kernel.get("MxDescriptorM") in {1152, 1792} and kernel.get("MxDescriptorN") == 32
        and kernel["MacroTile0"] == 32 and kernel["MacroTile1"] == 32
        and kernel["DepthU"] == 256 and kernel["NumThreads"] == 64
        and kernel["TileProcessingStrategy"] == "StreamK"
        and kernel["WorkAssignment"] == "StaticGrid" and not kernel["MIArchVgpr"]
        and kernel["GlobalSplitU"] == 0 and pt["MXBlockA"] == 32 and pt["MXBlockB"] == 32
        and pt["TransposeA"] and not pt["TransposeB"]
        and pt["DataType"].isFloat8() and pt["DestDataType"].isBFloat16())


def last_arrival_splitk_store_branches(writer, kernel, regular, one_wave=False):
    module = Module("last-arrival-splitk fixed four-part reducer")
    if mxopt.enabled(kernel, "direct-epilogue-entry"):
        mxopt.direct_epilogue_entry.direct_epilogue_entry_fill(writer)
    if mxopt.enabled(kernel, "data-flag-split-exchange"):
        module.add(mxopt.data_flag_split_exchange.data_flag_split_exchange_emit(writer, kernel))
    fallback = Label(writer.labels.getNameInc("MxoptSplitKGeneric"), "")
    complete = Label(writer.labels.getNameInc("MxoptSplitKStore"), "")
    done = Label(writer.labels.getNameInc("MxoptSplitKDone"), "")
    if mxopt.direct_epilogue_entry.direct_epilogue_entry_n32_gate(kernel):
        module.add(writer._mxoptDirectEpilogueEntry)
        module.add(mxopt.direct_epilogue_entry.direct_epilogue_entry_n32_fold_scales(writer))
    sidx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
    sipt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
    if writer.isPersistentConstantsToVgprEnabled(kernel):
        for name, reg in [("PersistentWorkGroupIndex",sidx), ("ItersPerTile",sipt)]:
            module.add(TextBlock(f"v_readfirstlane_b32 {sgpr(reg)}, v{writer.states.persistentConstVgprs[name]}\n"))
    descriptor_m = kernel["MxDescriptorM"] if one_wave else 1152
    descriptor_n = 32 if one_wave else 128
    tiles = descriptor_m // 32 if one_wave else 36
    slot_shift = 12 if one_wave else 14
    slot_bytes = 1 << slot_shift
    splits = mxopt.common.common_n32_splitk_parts(kernel) if one_wave else 4
    iterations = 20//splits
    parallel = mxopt.enabled(kernel, "parallel-reload")
    count = 16*(splits+1)+4 if parallel else 36
    v = writer.vgprPool.checkOutAligned(count, 4, "mxopt split-k partials", preventOverflow=False)
    with ExitStack() as leases:
        first = leases.enter_context(writer.allocTmpSgpr(4, alignment=4, tag="mxopt partial SRD")).idx
        flags = leases.enter_context(writer.allocTmpSgpr(4, alignment=4, tag="mxopt flag SRD")).idx
        scratch = [leases.enter_context(writer.allocTmpSgpr(1, tag="mxopt reducer scalar")).idx for _ in range(4)]
        sr = list(range(first, first+4)) + scratch + list(range(flags, flags+4))
        sr += [sr[5], sr[4]]  # index/length are dead when ticket/reload offset use them.
        def emit(line):
            module.add(TextBlock(line + "\n"))
        proven = mxopt.direct_epilogue_entry.direct_epilogue_entry_n32_proven_geometry(writer,module,sr[4])
        # Exact runtime split ownership is proved before publishing anything.
        for name, value in [("SizeI",descriptor_m), ("SizeJ",descriptor_n), ("SizeL",5120), ("skGrid",mxopt.common.common_n32_splitk_grid(kernel) if one_wave else 4*tiles), ("skTiles",tiles)]:
            if one_wave and name in ("skGrid", "skTiles") and writer.isPersistentConstantsToVgprEnabled(kernel):
                emit(f"v_readfirstlane_b32 s{sr[4]}, v{writer.states.persistentConstVgprs[name]}")
                emit(f"s_cmp_eq_u32 s{sr[4]}, {value}")
            else:
                emit(f"s_cmp_eq_u32 s[sgpr{name}], {value}")
            emit(f"s_cbranch_scc0 {fallback.getLabelName()}")
        emit(f"s_cmp_eq_u32 {sgpr(sipt)}, 20")
        emit(f"s_cbranch_scc0 {fallback.getLabelName()}")
        emit(f"s_sub_u32 s{sr[4]}, s[sgprStreamKLocalEnd], s[sgprStreamKLocalStart]")
        emit(f"s_cmp_eq_u32 s{sr[4]}, {iterations}")
        emit(f"s_cbranch_scc0 {fallback.getLabelName()}")
        if proven is not None:
            module.add(proven)
        if mxopt.enabled(kernel, "arrival-signal"):
            mxopt.arrival_signal.arrival_signal_guards(writer, emit, fallback.getLabelName(),
                fresh=not mxopt.enabled(kernel, "direct-epilogue-entry"))
        if mxopt.enabled(kernel, "direct-epilogue-entry") and not mxopt.enabled(kernel, "data-flag-split-exchange") and not mxopt.direct_epilogue_entry.direct_epilogue_entry_n32_gate(kernel):
            module.add(writer._mxoptDirectEpilogueEntry)
        if one_wave and mxopt.variant(kernel,"prologue-trim") == "n32":
            mxopt.prologue_trim.prologue_trim_n32_split_index(emit,kernel,sr[5])
        elif one_wave:
            # Keep the hand row's runtime split-index loop until prologue-trim.
            split_loop = Label(writer.labels.getNameInc("MxoptSplitIndex"), "")
            split_done = Label(writer.labels.getNameInc("MxoptSplitIndexDone"), "")
            emit(f"s_mov_b32 s{sr[5]}, 0")
            emit(f"s_mov_b32 s{sr[7]}, 0")
            module.add(split_loop)
            emit(f"s_cmp_ge_u32 s{sr[7]}, s[sgprStreamKLocalStart]")
            emit(f"s_cbranch_scc1 {split_done.getLabelName()}")
            emit(f"s_add_u32 s{sr[7]}, s{sr[7]}, s{sr[4]}")
            emit(f"s_add_u32 s{sr[5]}, s{sr[5]}, 1")
            emit(f"s_branch {split_loop.getLabelName()}")
            module.add(split_done)
        else:
            # Divide by five with a bounded exact multiply: LocalStart is 0,5,10,15.
            emit(f"s_mul_i32 s{sr[5]}, s[sgprStreamKLocalStart], 0xcccd")
            emit(f"s_lshr_b32 s{sr[5]}, s{sr[5]}, 18")
        emit(f"s_sub_u32 s{sr[6]}, {sgpr(sidx)}, s{sr[5]} // first slot of this tile")
        emit(f"s_lshl_b32 s{sr[7]}, {sgpr(sidx)}, {slot_shift}")
        emit(f"s_add_u32 s{sr[0]}, s[sgprAddressWS], s{sr[7]}")
        emit(f"s_addc_u32 s{sr[1]}, s[sgprAddressWS+1], 0")
        emit(f"s_mov_b32 s{sr[2]}, {slot_bytes:#x}")
        emit(f"s_mov_b32 s{sr[3]}, Srd127_96")
        for i in range(16):
            emit(f"v_accvgpr_read_b32 v{v+i}, acc{i}")
        emit(f"v_and_b32 v{v+count-4}, 63, v[vgprSerial]")
        emit(f"v_lshlrev_b32 v{v+count-4}, 4, v{v+count-4}")
        if not one_wave:
            emit(f"v_lshrrev_b32 v{v+count-3}, 6, v[vgprSerial]")
            emit(f"v_lshl_add_u32 v{v+count-4}, v{v+count-3}, 12, v{v+count-4}")
        emit("s_nop 1")
        published = (Label(writer.labels.getNameInc("MxoptPartialPublished"), "")
                     if mxopt.enabled(kernel, "early-partial-store") else None)
        if mxopt.enabled(kernel, "early-partial-store"):
            mxopt.early_partial_store.early_partial_store_skip_duplicate(writer, emit, sr[12], published.getLabelName())
        for i in range(4):
            emit(f"buffer_store_dwordx4 v[{v+4*i}:{v+4*i+3}], v{v+count-4}, s[{sr[0]}:{sr[3]}], 0 offen offset:{1024*i}{(mxopt.partial_store_scope.partial_store_scope_bits(kernel) if mxopt.enabled(kernel, "partial-store-scope") else " sc0 sc1")}")
        if published is not None:
            module.add(published)
        emit("s_waitcnt vmcnt(0)")
        if mxopt.enabled(kernel, "arrival-signal"):
            mxopt.arrival_signal.arrival_signal_ticket(emit, v, sr, count, kernel)
        elif one_wave:
            emit(f"s_lshl_b32 s{sr[7]}, s{sr[6]}, 2")
            emit(f"s_mov_b64 s[{sr[8]}:{sr[9]}], s[sgprAddressFlags:sgprAddressFlags+1]")
            emit(f"s_mov_b32 s{sr[10]}, 0xfffff000")
            emit(f"s_mov_b32 s{sr[11]}, Srd127_96")
            emit(f"v_mov_b32 v{v+count-2}, 1")
            emit("s_mov_b64 exec, 1")
            emit(f"buffer_atomic_add v{v+count-2}, off, s[{sr[8]}:{sr[11]}], s{sr[7]} offset:0{(mxopt.partial_store_scope.partial_store_scope_bits(kernel,arrival=True) if mxopt.enabled(kernel,"partial-store-scope") else " sc0 sc1")}")
            emit("s_waitcnt vmcnt(0)")
            emit("s_mov_b64 exec, -1")
            emit(f"v_readfirstlane_b32 s{sr[12]}, v{v+count-2}")
        else:
            emit("s_barrier // publish all four waves before the workgroup arrival")
            emit(f"s_lshl_b32 s{sr[7]}, s{sr[6]}, 2")
            emit(f"s_mov_b64 s[{sr[8]}:{sr[9]}], s[sgprAddressFlags:sgprAddressFlags+1]")
            emit(f"s_mov_b32 s{sr[10]}, 0xfffff000")
            emit(f"s_mov_b32 s{sr[11]}, Srd127_96")
            emit(f"v_mov_b32 v{v+count-2}, 1")
            emit(f"v_readfirstlane_b32 s{sr[12]}, v[vgprSerial]")
            emit(f"s_cmp_eq_u32 s{sr[12]}, 0")
            emit(f"s_cselect_b32 s{sr[12]}, 1, 0")
            emit("s_mov_b32 exec_hi, 0")
            emit(f"s_mov_b32 exec_lo, s{sr[12]}")
            emit(f"buffer_atomic_add v{v+count-2}, off, s[{sr[8]}:{sr[11]}], s{sr[7]} offset:0 sc0 sc1")
            emit("s_waitcnt vmcnt(0)")
            emit(f"v_mov_b32 v{v+count-1}, 8192")
            emit(f"ds_write_b32 v{v+count-1}, v{v+count-2} offset:0")
            emit("s_waitcnt lgkmcnt(0)")
            emit("s_mov_b64 exec, -1")
            emit("s_barrier")
            emit(f"v_mov_b32 v{v+count-1}, 8192")
            emit(f"ds_read_b32 v{v+count-2}, v{v+count-1} offset:0")
            emit("s_waitcnt lgkmcnt(0)")
            emit(f"v_readfirstlane_b32 s{sr[12]}, v{v+count-2}")
        emit(f"s_cmp_eq_u32 s{sr[12]}, {splits-1}")
        emit(f"s_cbranch_scc1 {complete.getLabelName()}")
        emit("s_endpgm // not last: no persistent tile remains in the exact grid")
        module.add(complete)
        emit(f"s_lshl_b32 s{sr[12]}, s{sr[6]}, {slot_shift}")
        emit(f"s_add_u32 s{sr[0]}, s[sgprAddressWS], s{sr[12]}")
        emit(f"s_addc_u32 s{sr[1]}, s[sgprAddressWS+1], 0")
        emit(f"s_mov_b32 s{sr[2]}, {splits*slot_bytes}")
        if not (one_wave and (parallel or mxopt.enabled(kernel,"staged-packed-sum"))):
            for i in range(16):
                emit(f"v_mov_b32 v{v+i}, 0")
        if mxopt.enabled(kernel,"own-partial-in-registers"):
            mxopt.own_partial_in_registers.own_partial_in_registers_emit(writer, emit, v, sr, v+count-4)
        elif mxopt.enabled(kernel,"staged-packed-sum"):
            mxopt.staged_packed_sum.staged_packed_sum_emit(emit, v, sr, v+count-4, bytes_per_part=slot_bytes, parts=splits)
        elif parallel:
            mxopt.parallel_reload.parallel_reload_emit(emit, v, sr, v+count-4, slot_bytes)
        else:
            # N32 keeps the runtime summation loop of the hand reducer row.
            sum_loop = Label(writer.labels.getNameInc("MxoptSplitSum"), "") if one_wave else None
            if one_wave:
                emit(f"s_mov_b32 s{sr[13]}, 0")
                module.add(sum_loop)
            for part in range(1 if one_wave else 4):
                for i in range(4):
                    emit(f"buffer_load_dwordx4 v[{v+16+4*i}:{v+19+4*i}], v{v+count-4}, s[{sr[0]}:{sr[3]}], 0 offen offset:{1024*i} sc0 sc1")
                emit("s_waitcnt vmcnt(0)")
                for i in range(16):
                    emit(f"v_add_f32 v{v+i}, v{v+i}, v{v+16+i}")
                if one_wave or part != 3:
                    emit(f"s_add_u32 s{sr[0]}, s{sr[0]}, {slot_bytes}")
                    emit(f"s_addc_u32 s{sr[1]}, s{sr[1]}, 0")
            if one_wave:
                emit(f"s_add_u32 s{sr[13]}, s{sr[13]}, 1")
                emit(f"s_cmp_lt_u32 s{sr[13]}, 4")
                emit(f"s_cbranch_scc1 {sum_loop.getLabelName()}")
        if mxopt.enabled(kernel, "arrival-signal"):
            mxopt.arrival_signal.arrival_signal_reset(emit, v, sr, count, kernel)
        else:
            emit(f"v_mov_b32 v{v+count-2}, 0")
            emit(f"v_readfirstlane_b32 s{sr[12]}, v[vgprSerial]")
            emit(f"s_cmp_eq_u32 s{sr[12]}, 0")
            emit(f"s_cselect_b32 s{sr[12]}, 1, 0")
            emit("s_mov_b32 exec_hi, 0")
            emit(f"s_mov_b32 exec_lo, s{sr[12]}")
            emit(f"buffer_store_dword v{v+count-2}, off, s[{sr[8]}:{sr[11]}], s{sr[7]} offset:0{mxopt.partial_store_scope.partial_store_scope_reset_bits(kernel) if one_wave and mxopt.enabled(kernel,"partial-store-scope") else " sc0 sc1"}")
            emit("s_mov_b64 exec, -1")
        if mxopt.enabled(kernel,"splitk-reducer-store"):
            module.add(mxopt.splitk_reducer_store.splitk_reducer_store_n32_reduced(writer,kernel,v))
        for i in range(16):
            emit(f"v_accvgpr_write_b32 acc{i}, v{v+i}")
        emit("s_nop 1")
        emit(f"s_branch {done.getLabelName()}")
    writer.vgprPool.checkIn(v)
    writer.releasePersistentConstSgpr(sipt)
    writer.releasePersistentConstSgpr(sidx)
    if mxopt.enabled(kernel, "early-partial-store"):
        writer.vgprPool.checkIn(writer._mxoptEarlyPartialFlag)
    module.add(fallback)
    module.add(regular)
    module.add(done)
    if mxopt.enabled(kernel, "splitk-reducer-store"):
        module.add(mxopt.splitk_reducer_store.splitk_reducer_store_splitk128_emit(writer, kernel))
    if hasattr(writer,"_mxoptSplitKStoreEligibility"):
        writer.vgprPool.checkIn(writer._mxoptSplitKStoreEligibility)
    if mxopt.enabled(kernel, "direct-epilogue-entry"):
        writer.vgprPool.checkIn(writer._mxoptDirectEntryAlpha)
        if mxopt.direct_epilogue_entry.direct_epilogue_entry_n32_gate(kernel):
            writer.sgprPool.checkIn(writer._mxoptDirectScalarScales)
    return module
