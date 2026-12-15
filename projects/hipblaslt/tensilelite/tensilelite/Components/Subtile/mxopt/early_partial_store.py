# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Start publishing partials before the native post-loop argument work."""
from contextlib import ExitStack
from rocisa.code import Module, TextBlock
from rocisa.container import sgpr
from tensilelite.Components.Subtile import mxopt


def early_partial_store_initialize(writer, module):
    flag = writer.vgprPool.checkOut(1,"mxopt early partial published",preventOverflow=False)
    writer._mxoptEarlyPartialFlag = flag
    module.add(TextBlock(f"v_mov_b32 v{flag}, 0\n"))


def early_partial_store_emit(writer, kernel):
    module = Module("early-partial-store split-K publication")
    scope = " sc0 sc1"
    if mxopt.enabled(kernel, "partial-store-scope"):
        scope = mxopt.partial_store_scope.partial_store_scope_bits(kernel)
    value = writer.vgprPool.checkOutAligned(20,4,"mxopt early partial values",preventOverflow=False)
    index = writer.acquirePersistentConstSgpr(kernel,"PersistentWorkGroupIndex")
    def emit(line):
        module.add(TextBlock(line+"\n"))
    if writer.isPersistentConstantsToVgprEnabled(kernel,"PersistentWorkGroupIndex"):
        emit(f"v_readfirstlane_b32 {sgpr(index)}, v{writer.states.persistentConstVgprs['PersistentWorkGroupIndex']}")
    with ExitStack() as leases:
        srd = leases.enter_context(writer.allocTmpSgpr(4,alignment=4,tag="mxopt early partial SRD")).idx
        offset = leases.enter_context(writer.allocTmpSgpr(1,tag="mxopt early partial offset")).idx
        emit(f"s_lshl_b32 s{offset}, {sgpr(index)}, 14")
        emit(f"s_add_u32 s{srd}, s[sgprAddressWS], s{offset}")
        emit(f"s_addc_u32 s{srd+1}, s[sgprAddressWS+1], 0")
        emit(f"s_mov_b32 s{srd+2}, 16384")
        emit(f"s_mov_b32 s{srd+3}, Srd127_96")
        for i in range(16):
            emit(f"v_accvgpr_read_b32 v{value+i}, acc{i}")
        emit(f"v_and_b32 v{value+16}, 63, v[vgprSerial]")
        emit(f"v_lshlrev_b32 v{value+16}, 4, v{value+16}")
        emit(f"v_lshrrev_b32 v{value+17}, 6, v[vgprSerial]")
        emit(f"v_lshl_add_u32 v{value+16}, v{value+17}, 12, v{value+16}")
        emit("s_nop 1")
        for chunk in range(4):
            emit(f"buffer_store_dwordx4 v[{value+chunk*4}:{value+chunk*4+3}], v{value+16}, s[{srd}:{srd+3}], 0 offen offset:{chunk*1024}{scope}")
        emit(f"v_mov_b32 v{writer._mxoptEarlyPartialFlag}, 1")
    writer.vgprPool.checkIn(value)
    writer.releasePersistentConstSgpr(index)
    return module


def early_partial_store_skip_duplicate(writer, emit, scratch, target):
    emit(f"v_readfirstlane_b32 s{scratch}, v{writer._mxoptEarlyPartialFlag}")
    emit(f"s_cmp_eq_u32 s{scratch}, 1")
    emit(f"s_cbranch_scc1 {target}")
