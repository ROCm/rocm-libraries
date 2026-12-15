# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Use cheaper guarded setup for fixed native owners."""
from rocisa.code import Module, Label, TextBlock
from contextlib import nullcontext
from types import SimpleNamespace
from tensilelite.Components.Subtile import mxopt
from rocisa.container import sgpr, vgpr, MUBUFModifiers
from rocisa.instruction import SXorB32, SOrB32, SBranch, SMovB32, SWaitCnt, SCmpEQU32, SCBranchSCC0, SLShiftRightB32, SAndB32, SMulI32, SAddU32, SAddCU32, SCSelectB32, VAndB32, VLShiftRightB32, VMulU32U24, VLShiftLeftB32, VAddU32, VLShiftLeftAddU32, BufferLoadB128, SCmpLtU32, SCmpKEQU32, VBfeU32, VMovB32, VMulLOU32, VXorB32, VReadfirstlaneB32, SMinU32, SLShiftLeftB32, SCBranchSCC1, SCmpEQU64, SCmpLeU32, SMulHIU32, SSubU32

from tensilelite.Components.Subtile.Kernel import RegisterTileInfo


def prologue_trim_mt128_gate(kernel):
    return (mxopt.common.common_has_m25600_n32_output(kernel)
        and mxopt.common.common_has_mt128_n32_tile(kernel)
        and kernel['DepthU'] == 256)


def prologue_trim_mt128_allocate(writer, module):
    base = writer.vgprPool.checkOutAligned(128, 4, tag='mxopt early weight banks', preventOverflow=False)
    writer._mxoptEarlyWeightLease = base
    writer._mxoptEarlyWeightBanks = []
    for bank in range(4):
        tiles = []
        for tile in range(4):
            reg = RegisterTileInfo(writer.vgprPool)
            for offset in range(8):
                reg.append(base+bank*32+tile*8+offset)
            tiles.append(reg)
        writer._mxoptEarlyWeightBanks.append(tiles)
    module.add(writer.defineSgpr('MxoptEarlyWeights', 1))
    if mxopt.enabled(writer.states.kernel, 'specialized-prologue'):
        mxopt.specialized_prologue.specialized_prologue_mt128_allocate(writer, module)


def prologue_trim_mt128_issue(writer, kernel, module, entry_sgprs=None, raw_workgroup=None):
    reject = Label(writer.labels.getNameInc('MxoptEarlyWeightsReject'), '')
    module.add(SMovB32(dst=sgpr('MxoptEarlyWeights'), src=0))
    if raw_workgroup is None:
        if mxopt.enabled(kernel, 'specialized-prologue'):
            module.add(SMovB32(dst=sgpr('MxoptSpecializedEntry'),src=0))
        module.add(SWaitCnt(kmcnt=0, comment='prologue-trim: native argument readiness'))
        for name, value in [('SizeI',25600), ('SizeJ',32), ('SizeL',6144), ('StrideA0I',6144)]:
            module.add(SCmpEQU32(src0=sgpr(name), src1=value))
            module.add(SCBranchSCC0(labelName=reject.getLabelName()))
    workgroup = 'WorkGroup0' if raw_workgroup is None else raw_workgroup
    address = writer.vgprPool.checkOut(2, tag='mxopt early weight address')
    lease_context=(writer.allocTmpSgpr(6,alignment=4,tag='mxopt early weight SRD')
        if entry_sgprs is None else nullcontext(SimpleNamespace(idx=entry_sgprs)))
    with lease_context as lease:
        srd, offset, group = lease.idx, lease.idx+4, lease.idx+5
        if raw_workgroup is None:
            # Generic entry remaps from the launch header, which can reject the compiled exact entry.
            module.add(SCmpEQU32(src0=sgpr('WGM'),src1=0x40020010))
            module.add(SCSelectB32(dst=sgpr(offset),src0=1,src1=3))
            module.add(SCSelectB32(dst=sgpr(group),src0=1,src1=7))
            module.add(SCSelectB32(dst=sgpr(srd+2),src0=100,src1=25))
            module.add(SLShiftRightB32(dst=sgpr(offset),src=sgpr(workgroup),shiftHex=sgpr(offset)))
            module.add(SAndB32(dst=sgpr(group),src0=sgpr(group),src1=sgpr(workgroup)))
            module.add(SMulI32(dst=sgpr(group),src0=sgpr(group),src1=sgpr(srd+2)))
        else:
            xcc = kernel['WorkGroupMappingXCC']
            module.add(SLShiftRightB32(dst=sgpr(offset), src=sgpr(workgroup), shiftHex=xcc.bit_length()-1))
            module.add(SAndB32(dst=sgpr(group), src0=xcc-1, src1=sgpr(workgroup)))
            module.add(SMulI32(dst=sgpr(group), src0=sgpr(group), src1=200//xcc))
        module.add(SAddU32(dst=sgpr(offset), src0=sgpr(offset), src1=sgpr(group)))
        if raw_workgroup is not None:
            module.add(SMovB32(dst=sgpr(lease.idx+6),src=sgpr(offset)))
        module.add(SMulI32(dst=sgpr(offset), src0=sgpr(offset), src1=128*6144))
        module.add(SAddU32(dst=sgpr(srd), src0=sgpr('AddressA'), src1=sgpr(offset)))
        module.add(SAddCU32(dst=sgpr(srd+1), src0=sgpr('AddressA+1'), src1=0))
        module.add(SMovB32(dst=sgpr(srd+2), src=128*6144))
        module.add(SMovB32(dst=sgpr(srd+3), src='Srd127_96'))
        module.add(SMovB32(dst=sgpr(group), src=16*6144))
        module.add(VLShiftRightB32(dst=vgpr(address), shiftHex=6, src=vgpr('Serial')))
        module.add(VMulU32U24(dst=vgpr(address), src0=32*6144, src1=vgpr(address)))
        module.add(VAndB32(dst=vgpr(address+1), src0=63, src1=vgpr('Serial')))
        module.add(VLShiftLeftAddU32(dst=vgpr(address), src0=vgpr(address+1), shiftHex=4, src1=vgpr(address)))
        for tile in range(3):
            for half in range(2):
                for free_group in range(2):
                    for chunk in range(2):
                        reg = list(writer._mxoptEarlyWeightBanks[tile][half*2+free_group])[chunk*4]
                        module.add(BufferLoadB128(dst=vgpr(reg,4), vaddr=vgpr(address), saddr=sgpr(srd,4),
                            soffset=0 if free_group == 0 else sgpr(group),
                            mubuf=MUBUFModifiers(offen=True,nt=True,offset12=half*2048+chunk*1024)))
            module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=4096))
            module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
    writer.vgprPool.checkIn(address)
    module.add(SMovB32(dst=sgpr('MxoptEarlyWeights'),src=1))
    module.add(reject)




def prologue_trim_n512_entry_atoms(writer, kernel, atoms):
    """Full-row copies and whole scale panels replace native GR/write setup."""
    if (mxopt.variant(kernel,'prologue-trim') == 'n512'
            and mxopt.lds_ring.lds_ring_n512_gate(kernel)
            and mxopt.variant(kernel,'wide-row-activation-copies') == 'n512'
            and mxopt.variant(kernel,'scale-preload') == 'n512'):
        assert len(atoms)==7
        if prologue_trim_n512_scale_setup_is_dead(kernel, 'MXSA'):
            info = writer.states.mxsb.tileInfo
            address, selector = info.sharedVgprLROffset[0], info.scalePermSelVgpr
            temporary = info.sharedVgprLROffsetSwap[0]
            module = Module('n512 live SB panel address and byte selector')
            module.add(VAndB32(dst=vgpr(address),src0=63,src1=vgpr('Serial')))
            module.add(VLShiftLeftB32(dst=vgpr(address),shiftHex=2,src=vgpr(address)))
            module.add(VAddU32(dst=vgpr(address),src0=32768,src1=vgpr(address)))
            module.add(VMovB32(dst=vgpr(selector),src=sgpr('ScaleStartParityMXSB')))
            module.add(VMovB32(dst=vgpr(temporary),src='0x3010301'))
            module.add(VMulLOU32(dst=vgpr(selector),src0=vgpr(temporary),src1=vgpr(selector)))
            module.add(VAddU32(dst=vgpr(selector),src0='0x3020100',src1=vgpr(selector)))
            return [module]
        return atoms[6:]
    return atoms


def prologue_trim_n32_gate(kernel):
    return (mxopt.variant(kernel, "prologue-trim") == "n32"
        and mxopt.last_arrival_splitk.last_arrival_splitk_n32_gate(kernel))


def prologue_trim_splitk128_gate(kernel):
    if prologue_trim_n32_gate(kernel):
        return True
    return (mxopt.variant(kernel, "prologue-trim") == "splitk128"
        and mxopt.last_arrival_splitk.last_arrival_splitk_gate(kernel))


def prologue_trim_splitk128_map(writer, tile, regular):
    """Use the exact two-token-tile SALU map, retaining the runtime fallback."""
    module = Module("prologue-trim split-K scalar tile mapping")
    fallback = Label(writer.labels.getNameInc("MxoptSplitKMapGeneric"), "")
    done = Label(writer.labels.getNameInc("MxoptSplitKMapDone"), "")
    n32 = prologue_trim_n32_gate(writer.states.kernel)
    descriptor_m = writer.states.kernel["MxDescriptorM"] if n32 else 1152
    for name, value in [("SizeI",descriptor_m), ("SizeJ",32 if n32 else 128), ("SizeL",5120),
                        ("NumWorkGroups0",descriptor_m//32 if n32 else 18), ("NumWorkGroups1",1 if n32 else 2), ("SizesFree+2",1)]:
        module.add(SCmpEQU32(src0=sgpr(name),src1=value))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    module.add(SAndB32(dst=sgpr(tile+1),src0=sgpr("WGM"),src1=0xffff))
    module.add(SCmpEQU32(src0=sgpr(tile+1),src1=1 if n32 else 16))
    module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    if n32:
        module.add(SMovB32(dst=sgpr("WorkGroup0"),src=sgpr(tile)))
        module.add(SMovB32(dst=sgpr("WorkGroup1"),src=0))
    else:
        module.add(SLShiftRightB32(dst=sgpr("WorkGroup0"),src=sgpr(tile),shiftHex=1))
        module.add(SAndB32(dst=sgpr("WorkGroup1"),src0=sgpr(tile),src1=1))
    module.add(SMovB32(dst=sgpr("WorkGroup2"),src=0))
    module.add(SBranch(labelName=done.getLabelName()))
    module.add(fallback)
    module.add(regular)
    module.add(done)
    return module


def prologue_trim_splitk128_fill_addresses(module, writer):
    kernel = writer.states.kernel
    if not prologue_trim_n32_gate(kernel) and mxopt.enabled(kernel, "k-loop-unroll") and mxopt.enabled(kernel, "AIHPBLAS-5998-preshuffle"):
        if not getattr(writer,"_mxoptSplitKFixedLrEarly",False):
            module.add(prologue_trim_splitk128_fixed_addresses(writer))
        return
    if prologue_trim_n32_live_maps_gate(kernel):
        module.add(prologue_trim_n32_local_maps(writer))
        return
    for atom in getattr(writer, "_deferredPreloopLraModules", []) or []:
        module.add(atom)


def prologue_trim_splitk128_fixed_addresses(writer):
    """Build only the LR bases consumed by the fixed preshuffled ring."""
    module = Module("prologue-trim split-K live LR bases")
    value = writer.vgprPool.checkOut(5,tag="mxopt trimmed split-K LR setup",preventOverflow=False)
    lane, group, column, scratch, row = range(value,value+5)
    def emit(line):
        module.add(TextBlock(line+"\n"))
    emit(f"v_and_b32 v{lane}, 15, v[vgprSerial]")
    emit(f"v_lshrrev_b32 v{group}, 4, v[vgprSerial]")
    emit(f"v_lshrrev_b32 v{scratch}, 2, v[vgprSerial]")
    emit(f"v_and_b32 v{scratch}, 2, v{scratch}")
    emit(f"v_xor_b32 v{column}, v{group}, v{scratch}")
    emit(f"v_and_b32 v{column}, 3, v{column}")
    emit(f"v_and_b32 v{scratch}, 2, v{lane}")
    emit(f"v_lshl_or_b32 v{column}, v{scratch}, 1, v{column}")
    emit(f"v_lshlrev_b32 v{row}, 7, v{lane}")
    emit(f"v_lshrrev_b32 v{scratch}, 7, v[vgprSerial]")
    emit(f"v_lshl_or_b32 v{row}, v{scratch}, 12, v{row}")
    emit(f"v_or_b32 v{row}, 16384, v{row}")
    emit(f"v_lshl_add_u32 v7, v{column}, 4, v{row}")
    emit(f"v_xor_b32 v{column}, 4, v{column}")
    emit(f"v_lshl_add_u32 v9, v{column}, 4, v{row}")
    if not mxopt.enabled(writer.states.kernel, "scale-preload"):
        emit(f"v_and_b32 v{lane}, 63, v[vgprSerial]")
        emit(f"v_lshlrev_b32 v{lane}, 2, v{lane}")
        emit(f"v_lshrrev_b32 v{group}, 6, v[vgprSerial]")
        emit(f"v_and_b32 v{scratch}, 1, v{group}")
        emit(f"v_lshlrev_b32 v{scratch}, 8, v{scratch}")
        emit(f"v_add_u32 v12, v{lane}, v{scratch}")
        emit("v_add_u32 v12, 32768, v12")
        emit(f"v_lshrrev_b32 v{scratch}, 1, v{group}")
        emit(f"v_lshlrev_b32 v{scratch}, 8, v{scratch}")
        emit(f"v_add_u32 v15, v{lane}, v{scratch}")
        emit("v_add_u32 v15, 36864, v15")
    writer.vgprPool.checkIn(value)
    return module


def prologue_trim_splitk128_entry_atoms(writer, kernel, atoms):
    """Emit only the activation and scale maps consumed by the preshuffled ring."""
    if prologue_trim_n32_live_maps_gate(kernel):
        return [*atoms[:2],prologue_trim_n32_global_maps(writer)]
    if prologue_trim_n32_gate(kernel):
        return atoms
    if not (prologue_trim_splitk128_gate(kernel)
            and mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle")
            and mxopt.aihpblas_5998_preshuffle.aihpblas_5998_preshuffle_splitk128_gate(kernel)):
        return atoms
    module = Module("prologue-trim split-K live global maps")
    value = writer.vgprPool.checkOut(6,tag="mxopt live split-K GR setup",preventOverflow=False)
    wave,lane,column,row,scratch,high = range(value,value+6)
    def emit(line):
        module.add(TextBlock(line+"\n"))
    emit(f"v_and_b32 v{column}, 7, v[vgprSerial]")
    emit(f"v_lshrrev_b32 v{scratch}, 2, v[vgprSerial]")
    emit(f"v_and_b32 v{scratch}, 4, v{scratch}")
    emit(f"v_xor_b32 v{column}, v{column}, v{scratch}")
    emit(f"v_lshrrev_b32 v{scratch}, 5, v[vgprSerial]")
    emit(f"v_and_b32 v{scratch}, 2, v{scratch}")
    emit(f"v_xor_b32 v{column}, v{column}, v{scratch}")
    emit(f"v_lshrrev_b32 v{row}, 3, v[vgprSerial]")
    emit(f"v_and_b32 v{row}, 15, v{row}")
    emit(f"v_lshrrev_b32 v{scratch}, 2, v[vgprSerial]")
    emit(f"v_and_b32 v{scratch}, 32, v{scratch}")
    emit(f"v_or_b32 v{row}, v{row}, v{scratch}")
    emit(f"v_mul_u32_u24 v{row}, 5120, v{row}")
    emit(f"v_lshl_add_u32 v6, v{column}, 4, v{row}")
    emit("s_mov_b32 s57, 81920")
    with writer.allocTmpSgpr(1,tag="mxopt split-K scalar wave bases") as lease:
        scalar = lease.idx
        emit(f"v_readfirstlane_b32 s{scalar}, v[vgprSerial]")
        emit(f"s_lshr_b32 s{scalar}, s{scalar}, 6")
        emit(f"s_lshl_b32 s[sgprLocalWriteBaseAddrMXSA], s{scalar}, 10")
        emit(f"s_and_b32 s{scalar}, s[sgprLocalWriteBaseAddrMXSA], 2048")
        emit(f"s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrMXSA], s{scalar}")
        emit("s_add_u32 s[sgprLocalWriteBaseAddrB], s[sgprLocalWriteBaseAddrB], 16384")
        emit("s_add_u32 s[sgprLocalWriteBaseAddrMXSB], s[sgprLocalWriteBaseAddrMXSA], 36864")
        emit("s_add_u32 s[sgprLocalWriteBaseAddrMXSA], s[sgprLocalWriteBaseAddrMXSA], 32768")
    emit(f"v_lshrrev_b32 v{scratch}, 4, v[vgprSerial]")
    emit(f"v_mul_u32_u24 v{scratch}, 5120, v{scratch}")
    emit(f"v_and_b32 v{lane}, 15, v[vgprSerial]")
    emit(f"v_lshl_add_u32 v11, v{lane}, 4, v{scratch}")
    emit("v_mov_b32 v14, v11")
    writer.vgprPool.checkIn(value)
    return [module]


def prologue_trim_splitk128_retain_slot(module, slot):
    """The closed entry reuses the map already required by its early weight loads."""
    module.add(SMovB32(dst=sgpr("PersistentWorkGroupIndex"),src=sgpr(slot)))


def prologue_trim_splitk128_has_early_slot(kernel):
    return (prologue_trim_splitk128_gate(kernel)
        and (mxopt.enabled(kernel,"kernarg-preload-loads") or mxopt.enabled(kernel,"early-weight-loads")))


def prologue_trim_splitk128_needs_generic_state(kernel):
    """A proven direct reducer does not consume generic loop or persistence state."""
    return not (prologue_trim_splitk128_gate(kernel) and mxopt.enabled(kernel,"direct-epilogue-entry"))


def prologue_trim_splitk128_retains_geometry(kernel):
    return (not prologue_trim_n32_gate(kernel) and prologue_trim_splitk128_has_early_slot(kernel)
        and mxopt.enabled(kernel,"direct-epilogue-entry") and mxopt.enabled(kernel,"five-way-split-k"))


def prologue_trim_splitk128_retain_geometry(module, tile, split):
    """Keep the geometry already computed for the first weight requests."""
    module.add(SAndB32(dst=sgpr("WorkGroup1"),src0=sgpr(tile),src1=1))
    module.add(SLShiftRightB32(dst=sgpr("WorkGroup0"),src=sgpr(tile),shiftHex=1))
    module.add(SMovB32(dst=sgpr("WorkGroup2"),src=0))
    module.add(SMulI32(dst=sgpr("StreamKLocalStart"),src0=sgpr(split),src1=4))


def prologue_trim_splitk128_early_maps(writer, kernel, atoms):
    """Overlap fixed lane/address setup with pending entry arguments."""
    if prologue_trim_n32_live_maps_gate(kernel):
        module = Module("N32 live maps before native argument wait")
        module.add(VMovB32(dst=vgpr("Serial"),src=vgpr(0)))
        module.addItems(prologue_trim_splitk128_entry_atoms(writer,kernel,atoms))
        return module
    if prologue_trim_n32_gate(kernel):
        return None
    if not (prologue_trim_splitk128_gate(kernel)
            and mxopt.enabled(kernel,"specialized-prologue")
            and mxopt.enabled(kernel,"AIHPBLAS-5998-preshuffle")):
        return None
    module = Module("prologue-trim split-K lane maps before argument wait")
    if writer.states.startVgprSerial != 0:
        module.add(VMovB32(dst=vgpr("Serial"),src=vgpr(0)))
    for atom in prologue_trim_splitk128_entry_atoms(writer,kernel,atoms):module.add(atom)
    if mxopt.enabled(kernel,"k-loop-unroll"):
        module.add(prologue_trim_splitk128_fixed_addresses(writer))
        writer._mxoptSplitKFixedLrEarly = True
        writer._mxoptSplitKEarlyAddressSetup = Module("prologue-trim fixed ring address overlap")
        module.add(writer._mxoptSplitKEarlyAddressSetup)
    return module


def prologue_trim_splitk128_defer_addresses(kernel):
    """The ring consumes deferred LR setup; the preceding N32 row needs it in place."""
    return prologue_trim_splitk128_gate(kernel) and (not prologue_trim_n32_gate(kernel) or mxopt.enabled(kernel,"lds-ring"))


def prologue_trim_n32_split_index(emit, kernel, target):
    """Replace the hand fast row's runtime split-index loop by exact division."""
    if mxopt.common.common_n32_splitk_parts(kernel) == 5:
        emit(f"s_lshr_b32 s{target}, s[sgprStreamKLocalStart], 2")
    else:
        emit(f"s_mul_i32 s{target}, s[sgprStreamKLocalStart], 0xcccd")
        emit(f"s_lshr_b32 s{target}, s{target}, 18")


def prologue_trim_n32_live_maps_gate(kernel):
    return (prologue_trim_n32_gate(kernel)
        and mxopt.variant(kernel,"preshuffle-to-registers") == "n32"
        and mxopt.variant(kernel,"specialized-prologue") == "n32")


def prologue_trim_n32_global_maps(writer):
    """Build only native activation and scale offsets consumed by the ring."""
    module = Module("N32 trimmed live global offsets")
    v = writer.vgprPool.checkOut(5,tag="N32 live global map",preventOverflow=False)
    lane,column,rot,row,bytes_ = range(v,v+5)
    b = writer.states.b.tileInfo.sharedVgprGROffset
    scales = [writer.states.mxsa.tileInfo,writer.states.mxsb.tileInfo]
    def emit(line):module.add(TextBlock(line+"\n"))
    emit(f"v_lshrrev_b32 v{row}, 3, v[vgprSerial]")
    emit(f"v_and_b32 v{column}, 7, v[vgprSerial]")
    emit(f"v_bfe_u32 v{rot}, v[vgprSerial], 4, 1")
    emit(f"v_lshlrev_b32 v{rot}, 2, v{rot}")
    emit(f"v_xor_b32 v{column}, v{column}, v{rot}")
    emit(f"v_lshlrev_b32 v{bytes_}, 4, v{column}")
    emit(f"v_and_b32 v{rot}, 4, v{column}")
    emit(f"v_add_u32 v{column}, 2, v{column}")
    emit(f"v_and_b32 v{column}, 3, v{column}")
    emit(f"v_or_b32 v{column}, v{column}, v{rot}")
    emit(f"v_mul_u32_u24 v{row}, 5120, v{row}")
    emit(f"v_add_u32 v{b[0]}, v{row}, v{bytes_}")
    emit(f"v_lshl_add_u32 v{b[1]}, v{column}, 4, v{row}")
    emit(f"v_add_u32 v{b[1]}, 40960, v{b[1]}")
    # Register-delivered A does not consume its native strip SGPR (the raw WG ID).
    for ti in (writer.states.b.tileInfo,):
        for index,rl in enumerate(ti.localSubtilesRegister):
            for reg in rl:emit(f"s_mov_b32 s{reg}, {index*81920}")
    emit(f"v_lshrrev_b32 v{row}, 4, v[vgprSerial]")
    emit(f"v_mul_u32_u24 v{row}, 5120, v{row}")
    emit(f"v_and_b32 v{lane}, 15, v[vgprSerial]")
    a = scales[0].sharedVgprGROffset[0]
    emit(f"v_lshl_add_u32 v{a}, v{lane}, 4, v{row}")
    emit(f"v_mov_b32 v{scales[1].sharedVgprGROffset[0]}, v{a}")
    writer.vgprPool.checkIn(v)
    return module


def prologue_trim_n32_local_maps(writer):
    """Build the native activation swizzle and scale LR offsets directly."""
    module = Module("N32 trimmed live local offsets")
    v = writer.vgprPool.checkOut(5,tag="N32 live local map",preventOverflow=False)
    lane,group,column,scratch,row = range(v,v+5)
    b = writer.states.b.tileInfo.sharedVgprLROffset
    def emit(line):module.add(TextBlock(line+"\n"))
    emit(f"v_and_b32 v{lane}, 15, v[vgprSerial]")
    emit(f"v_bfe_u32 v{group}, v[vgprSerial], 4, 2")
    emit(f"v_lshrrev_b32 v{scratch}, 3, v{lane}")
    emit(f"v_lshlrev_b32 v{scratch}, 1, v{scratch}")
    emit(f"v_add_u32 v{column}, v{group}, v{scratch}")
    emit(f"v_and_b32 v{column}, 3, v{column}")
    emit(f"v_bfe_u32 v{scratch}, v{lane}, 1, 1")
    emit(f"v_lshlrev_b32 v{scratch}, 2, v{scratch}")
    emit(f"v_add_u32 v{column}, v{column}, v{scratch}")
    emit(f"v_lshlrev_b32 v{row}, 7, v{lane}")
    emit(f"v_add_u32 v{row}, 8192, v{row}")
    emit(f"v_lshl_add_u32 v{b[0]}, v{column}, 4, v{row}")
    emit(f"v_xor_b32 v{column}, 4, v{column}")
    emit(f"v_lshl_add_u32 v{b[1]}, v{column}, 4, v{row}")
    emit(f"v_lshlrev_b32 v{lane}, 2, v[vgprSerial]")
    for ti,offset in ((writer.states.mxsa.tileInfo,16384),(writer.states.mxsb.tileInfo,17408)):
        emit(f"v_add_u32 v{ti.sharedVgprLROffset[0]}, {offset}, v{lane}")
    writer.vgprPool.checkIn(v)
    return module
def prologue_trim_splitk128_hoist_addresses(writer, setup, wave):
    """Fill the closed entry's address slot once the scheduler allocates LR bases."""
    early = getattr(writer, "_mxoptSplitKEarlyAddressSetup", None)
    if early is None:
        return False
    early.add(TextBlock(f"s_bfe_u32 {sgpr(wave)}, s[sgprLocalWriteBaseAddrMXSA], 0x2000a\n"))
    early.add(setup)
    return True


def prologue_trim_splitk128_weight_srd(writer, kernel, regular):
    """Reuse the early weight descriptor rather than rebuilding its exact base."""
    if prologue_trim_n32_gate(kernel):
        return regular
    if not (prologue_trim_splitk128_gate(kernel)
            and mxopt.enabled(kernel, "direct-epilogue-entry")
            and prologue_trim_splitk128_has_early_slot(kernel)
            and "SrdA" in writer.sgprs):
        return regular
    writer._mxoptSplitKRetainedWeightSrd = True
    return writer.sgprs["SrdA"]


def prologue_trim_splitk128_reset_weight_srd(module, srd, tiles):
    if tiles > 1:
        module.add(TextBlock(f"s_sub_u32 {sgpr(srd)}, {sgpr(srd)}, {(tiles-1)*4096}\n"
            f"s_subb_u32 {sgpr(srd+1)}, {sgpr(srd+1)}, 0\n"))


def prologue_trim_splitk128_prepare_scale_srd(writer, kernel):
    """The panel copy needs only the scale descriptor selected for this wave."""
    if prologue_trim_n32_gate(kernel):
        return None
    if not (prologue_trim_splitk128_gate(kernel)
            and mxopt.variant(kernel, "scale-preload") == "splitk128"
            and getattr(writer, "_mxoptSplitKEarlyAddressSetup", None) is not None):
        return None
    writer._mxoptSplitKSharedScaleSrdEntry = Module("prologue-trim selected scale descriptor")
    return writer._mxoptSplitKSharedScaleSrdEntry


def prologue_trim_splitk128_complete_scale_srd(writer, state):
    module = getattr(writer, "_mxoptSplitKSharedScaleSrdEntry", None)
    if module is None:
        return
    srd, row, offset = writer.sgprs["SrdMXSA"], state["count"], state["base"]["A"]
    module.add(SCmpLtU32(src0=sgpr(state["wave"]),src1=2))
    for index in range(2):
        module.add(SCSelectB32(dst=sgpr(srd+index),src0=sgpr(writer.sgprs["AddressMXSA"]+index),
            src1=sgpr(writer.sgprs["AddressMXSB"]+index)))
    module.add(SCSelectB32(dst=sgpr(row),src0=sgpr("WorkGroup0"),src1=sgpr("WorkGroup1")))
    module.add(SMulI32(dst=sgpr(row),src0=sgpr(row),src1=10240))
    module.add(SMulI32(dst=sgpr(offset),src0=sgpr("StreamKLocalStart"),src1=256))
    module.add(SAddU32(dst=sgpr(row),src0=sgpr(row),src1=sgpr(offset)))
    module.add(SAddU32(dst=sgpr(srd),src0=sgpr(srd),src1=sgpr(row)))
    module.add(SAddCU32(dst=sgpr(srd+1),src0=sgpr(srd+1),src1=0))
    module.add(SMovB32(dst=sgpr(srd+2),src="0xfffff000"))
    module.add(SMovB32(dst=sgpr(srd+3),src="Srd127_96"))


def prologue_trim_splitk128_shared_scale_srd(writer):
    if getattr(writer, "_mxoptSplitKSharedScaleSrdEntry", None) is not None:
        return writer.sgprs["SrdMXSA"]
    return None


def prologue_trim_splitk128_reuse_wave(writer, kernel):
    """The retained five-split geometry leaves the early wave SGPR live."""
    if prologue_trim_n32_gate(kernel):
        return False
    return (prologue_trim_splitk128_retains_geometry(kernel)
        and getattr(writer, "_mxoptSplitKSharedScaleSrdEntry", None) is not None)


def prologue_trim_splitk128_skip_stage_initialization(kernel):
    if prologue_trim_n32_gate(kernel):
        return False
    return prologue_trim_splitk128_gate(kernel) and mxopt.enabled(kernel, "k-loop-unroll")


def prologue_trim_splitk128_compare(kernel, register, value):
    if not prologue_trim_n32_gate(kernel) and prologue_trim_splitk128_gate(kernel) and 0 <= value < 32768:
        return SCmpKEQU32(src=register, simm16=value)
    return SCmpEQU32(src0=register, src1=value)


def prologue_trim_n512_scale_setup_is_dead(kernel, tensor):
    """Compact SA panels initialize their own SRD and local read addresses."""
    return (tensor == 'MXSA' and mxopt.variant(kernel, 'prologue-trim') == 'n512'
        and mxopt.lds_ring.lds_ring_n512_gate(kernel)
        and mxopt.variant(kernel, 'wide-row-activation-copies') == 'n512'
        and mxopt.variant(kernel, 'scale-preload') == 'n512'
        and mxopt.variant(kernel, 'AIHPBLAS-5999-compact-scales') == 'n512')


def prologue_trim_splitk128_preload_copies(writer, kernel, entry):
    """The direct path consumes addresses; only fallback consumes copied dimensions."""
    fast = Module("prologue-trim live preload copies")
    generic = Module("prologue-trim fallback preload setup")
    defer = prologue_trim_splitk128_deferred_preload_gate(kernel)
    setup = Module("generic preload setup")
    setup.add(SAddU32(dst=sgpr("KernArgAddress"),src0=sgpr("KernArgAddress"),src1=entry["commonBytes"]))
    setup.add(SAddCU32(dst=sgpr("KernArgAddress+1"),src0=sgpr("KernArgAddress+1"),src1=0))
    if defer:generic.add(setup)
    else:fast.add(setup)
    for instruction in entry["moves"].flatitems():
        destination = instruction.getParams()[0]
        target = generic if defer and destination.regIdx < writer.sgprs["AddressA"] else fast
        target.add(instruction)
    for name,value in [("argType",0),("gemms",1)]:
        target = generic if defer else fast
        target.add(SMovB32(dst=sgpr(entry[name]),src=value))
    return fast,generic


def prologue_trim_splitk128_deferred_preload_gate(kernel):
    """The five-way closed geometry bypasses all generic dimension consumers."""
    if prologue_trim_n32_gate(kernel):
        return False
    return (prologue_trim_splitk128_gate(kernel)
        and mxopt.enabled(kernel, "direct-epilogue-entry")
        and mxopt.enabled(kernel, "five-way-split-k"))
def prologue_trim_n2048_gate(kernel):
    return (mxopt.variant(kernel, 'prologue-trim') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and kernel['WorkGroupMapping'] == 1)


def prologue_trim_n2048_guards(writer, module, scratch, fallback):
    """One exact-config rejection branch for generic prologue eligibility."""
    with writer.allocTmpSgpr(1,tag='N2048 aggregate eligibility') as lease:
        bad=lease.idx
        module.add(SMovB32(dst=sgpr(bad),src=0))
        for name,value in [('ArgType',0), ('SizeI',1152), ('SizeJ',2048), ('SizeK',1),
                ('SizeL',5120), ('StrideA0I',5120), ('StrideB1J',5120), ('NumWorkGroups0',9), ('NumWorkGroups1',22),('Alpha',0x3f800000)]:
            module.add(SXorB32(dst=sgpr(scratch),src0=sgpr(name),src1=value))
            module.add(SOrB32(dst=sgpr(bad),src0=sgpr(bad),src1=sgpr(scratch)))
        for name,value in [('ItersPerTile',20), ('SKItersPerWG',20), ('skGrid',198), ('skTiles',198)]:
            prologue_trim_n2048_constant(writer,module,scratch,name)
            module.add(SXorB32(dst=sgpr(scratch),src0=sgpr(scratch),src1=value))
            module.add(SOrB32(dst=sgpr(bad),src0=sgpr(bad),src1=sgpr(scratch)))
        module.add(SCmpEQU32(src0=sgpr(bad),src1=0))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    module.add(SCmpEQU64(src0=sgpr('AddressFlags',2),src1=0))
    module.add(SCBranchSCC1(labelName=fallback.getLabelName()))


def prologue_trim_n2048_partition(writer, kernel):
    module=Module('prologue-trim N2048 complete-tile partition')
    fallback=Label(writer.labels.getNameInc('MxoptN2048PartitionGeneric'),'')
    module.add(writer.defineSgpr('MxoptN2048SetupReady',1))
    flag=writer.sgprs['MxoptN2048SetupReady']
    writer._mxoptN2048SetupReady=flag
    module.add(SMovB32(dst=sgpr(flag),src=0))
    with writer.allocTmpSgpr(1,tag='N2048 partition guard') as scalar:
        prologue_trim_n2048_guards(writer,module,scalar.idx,fallback)
        module.add(SMovB32(dst=sgpr(flag),src=1))
        prologue_trim_n2048_constant(writer,module,scalar.idx,'PersistentWorkGroupIndex')
        module.add(SMulI32(dst=sgpr('PersistentIteration'), src0=sgpr(scalar.idx), src1=20))
        module.add(SAddU32(dst=sgpr('PersistentIterationEnd'), src0=sgpr('PersistentIteration'), src1=20))
        module.add(SBranch(labelName='label_SK_InitDone'))
    module.add(fallback)
    return module


def prologue_trim_n2048_mapping(writer, kernel):
    module=Module('prologue-trim N2048 complete-tile mapping')
    fallback=Label(writer.labels.getNameInc('MxoptN2048MappingGeneric'),'')
    simple=Label(writer.labels.getNameInc('MxoptN2048MappingSimple'),'')
    done=Label(writer.labels.getNameInc('MxoptN2048MappingDone'),'')
    tail=Label(writer.labels.getNameInc('MxoptN2048MappingTail'),'')
    with writer.allocTmpSgpr(4,tag='N2048 mapping guard') as scalar:
        a,b,c,d=range(scalar.idx,scalar.idx+4)
        module.add(SCmpEQU32(src0=sgpr(writer._mxoptN2048SetupReady),src1=1))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
        module.add(SAndB32(dst=sgpr(a), src0=sgpr('WGM'), src1=0x3ff))
        module.add(SCmpEQU32(src0=sgpr(a),src1=8))
        module.add(SCBranchSCC0(labelName=simple.getLabelName()))
        prologue_trim_n2048_constant(writer,module,a,'PersistentWorkGroupIndex')
        module.add(SMulHIU32(dst=sgpr(b),src0=sgpr(a),src1=0x1c71c71d))
        module.add(SMulI32(dst=sgpr(c),src0=sgpr(b),src1=9))
        module.add(SSubU32(dst=sgpr(c),src0=sgpr(a),src1=sgpr(c)))
        module.add(SLShiftRightB32(dst=sgpr(d),src=sgpr(b),shiftHex=3))
        module.add(SAndB32(dst=sgpr(b),src0=sgpr(b),src1=7))
        module.add(SMulI32(dst=sgpr(b),src0=sgpr(b),src1=9))
        module.add(SAddU32(dst=sgpr(b),src0=sgpr(b),src1=sgpr(c)))
        module.add(SCmpLtU32(src0=sgpr(d),src1=2))
        module.add(SCBranchSCC0(labelName=tail.getLabelName()))
        module.add(SLShiftRightB32(dst=sgpr('WorkGroup0'),src=sgpr(b),shiftHex=3))
        module.add(SAndB32(dst=sgpr('WorkGroup1'),src0=sgpr(b),src1=7))
        module.add(SBranch(labelName=done.getLabelName()))
        module.add(tail)
        module.add(SMulHIU32(dst=sgpr('WorkGroup0'),src0=sgpr(b),src1="0xaaaaaaab"))
        module.add(SLShiftRightB32(dst=sgpr('WorkGroup0'),src=sgpr('WorkGroup0'),shiftHex=2))
        module.add(SMulI32(dst=sgpr(c),src0=sgpr('WorkGroup0'),src1=6))
        module.add(SSubU32(dst=sgpr('WorkGroup1'),src0=sgpr(b),src1=sgpr(c)))
        module.add(done)
        module.add(SLShiftLeftB32(dst=sgpr(d),src=sgpr(d),shiftHex=3))
        module.add(SAddU32(dst=sgpr('WorkGroup1'),src0=sgpr('WorkGroup1'),src1=sgpr(d)))
        ready=Label(writer.labels.getNameInc('MxoptN2048MappingReady'),'')
        module.add(SBranch(labelName=ready.getLabelName()))
        module.add(simple)
        module.add(SCmpLeU32(src0=sgpr(a), src1=1))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
        prologue_trim_n2048_constant(writer,module,a,'PersistentWorkGroupIndex')
        module.add(SMulHIU32(dst=sgpr('WorkGroup1'), src0=sgpr(a), src1=0x1c71c71d))
        module.add(SMulI32(dst=sgpr(b), src0=sgpr('WorkGroup1'), src1=9))
        module.add(SSubU32(dst=sgpr('WorkGroup0'), src0=sgpr(a), src1=sgpr(b)))
        module.add(ready)
        module.add(SMovB32(dst=sgpr('WorkGroup2'), src=0))
        module.add(SMovB32(dst=sgpr('StreamKLocalStart'), src=0))
        module.add(SMovB32(dst=sgpr('StreamKLocalEnd'), src=20))
        module.add(SMovB32(dst=sgpr('PersistentIteration'), src=sgpr('PersistentIterationEnd')))
        module.add(SBranch(labelName='label_WGM'))
    module.add(fallback)
    return module


def prologue_trim_n2048_constant(writer,module,destination,name):
    if writer.isPersistentConstantsToVgprEnabled(writer.states.kernel):
        module.add(VReadfirstlaneB32(dst=sgpr(destination), src=vgpr(writer.states.persistentConstVgprs[name])))
    else:
        module.add(SMovB32(dst=sgpr(destination), src=sgpr(name)))


def prologue_trim_n2048_xcc(writer,module,num_workgroups):
    """Compute the existing eight-XCC permutation with integer arithmetic."""
    fallback=Label(writer.labels.getNameInc('MxoptN2048XccGeneric'),'')
    with writer.allocTmpSgpr(3,tag='N2048 XCC mapping') as lease:
        a,b,c=range(lease.idx,lease.idx+3)
        module.add(SCmpEQU32(src0=sgpr('WGM'),src1=0x2008))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
        module.add(SCmpEQU32(src0=sgpr(num_workgroups),src1=198))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
        module.add(SLShiftRightB32(dst=sgpr(a),src=sgpr('WorkGroup0'),shiftHex=3))
        module.add(SAndB32(dst=sgpr(b),src0=sgpr('WorkGroup0'),src1=7))
        module.add(SMulI32(dst=sgpr(c),src0=sgpr(b),src1=24))
        module.add(SAddU32(dst=sgpr(a),src0=sgpr(a),src1=sgpr(c)))
        module.add(SMinU32(dst=sgpr(b),src0=sgpr(b),src1=6))
        module.add(SAddU32(dst=sgpr('WorkGroup0'),src0=sgpr(a),src1=sgpr(b)))
        module.add(SBranch(labelName='label_skip_WGMXCC'))
    module.add(fallback)


def prologue_trim_n2048_local_reads(writer):
    """Only B read addresses are live: register A and preloaded scales own theirs."""
    module=Module('prologue-trim N2048 B read geometry')
    temporary=writer.vgprPool.checkOut(4,tag='N2048 B read geometry',preventOverflow=False)
    lane,group,rotation,column=range(temporary,temporary+4)
    lr0,lr1=writer.states.b.tileInfo.sharedVgprLROffset
    module.add(VAndB32(dst=vgpr(lane),src0=15,src1=vgpr('Serial')))
    module.add(VBfeU32(dst=vgpr(group),src0=vgpr('Serial'),src1=4,src2=2))
    module.add(VLShiftRightB32(dst=vgpr(rotation),shiftHex=3,src=vgpr(lane)))
    module.add(VLShiftLeftB32(dst=vgpr(rotation),shiftHex=1,src=vgpr(rotation)))
    module.add(VAddU32(dst=vgpr(column),src0=vgpr(group),src1=vgpr(rotation)))
    module.add(VAndB32(dst=vgpr(column),src0=3,src1=vgpr(column)))
    module.add(VBfeU32(dst=vgpr(rotation),src0=vgpr(lane),src1=1,src2=1))
    module.add(VLShiftLeftAddU32(dst=vgpr(column),src0=vgpr(rotation),shiftHex=2,src1=vgpr(column)))
    module.add(VLShiftLeftB32(dst=vgpr(lane),shiftHex=7,src=vgpr(lane)))
    module.add(VLShiftLeftAddU32(dst=vgpr(lr0),src0=vgpr(column),shiftHex=4,src1=vgpr(lane)))
    module.add(VXorB32(dst=vgpr(column),src0=4,src1=vgpr(column)))
    module.add(VLShiftLeftAddU32(dst=vgpr(lr1),src0=vgpr(column),shiftHex=4,src1=vgpr(lane)))
    for address in (lr0,lr1):module.add(VAddU32(dst=vgpr(address),src0=32768,src1=vgpr(address)))
    writer.vgprPool.checkIn(temporary)
    return module


def prologue_trim_n2048_generic_setup(writer,original):
    """Keep generic DMA/scale setup behind complete-tile fallback eligibility."""
    module=Module('prologue-trim N2048 unused generic setup')
    ready=Label(writer.labels.getNameInc('N2048GenericSetupEnd'),'')
    module.add(SCmpEQU32(src0=sgpr(writer._mxoptN2048SetupReady),src1=1))
    module.add(SCBranchSCC1(labelName=ready.getLabelName()))
    module.add(original)
    module.add(ready)
    # The native loop guard consumes the eligibility lease after all setup.
    return module


def prologue_trim_n2048_cached_guard(writer,kernel,module):
    """Reuse complete-tile setup eligibility; retain each original guard otherwise."""
    if not (mxopt.enabled(kernel,'prologue-trim') and prologue_trim_n2048_gate(kernel)):
        return None
    ready=Label(writer.labels.getNameInc('N2048CachedSetupReady'),'')
    module.add(SCmpEQU32(src0=sgpr(writer._mxoptN2048SetupReady),src1=1))
    module.add(SCBranchSCC1(labelName=ready.getLabelName()))
    return ready
