# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
'Branch from the last native K tile directly to the guarded wave reducer.'
from rocisa.code import Module, Label, TextBlock
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SMovB32, VMovB32, VReadfirstlaneB32, SCmpEQU32, SCBranchSCC1, SAndB32, SCBranchSCC0, SLoadB128, SLoadB32, SWaitCnt, SOrB32, SNop
from tensilelite.Components.Subtile import mxopt


# Fixed native A/B operand slices and scale lanes occupy registers below96.
SPLITK128_EPILOGUE_VGPR_FLOOR = 96

def direct_epilogue_entry_n32_gate(kernel):
    return (mxopt.variant(kernel,"direct-epilogue-entry") == "n32"
        and mxopt.last_arrival_splitk.last_arrival_splitk_n32_gate(kernel))


def direct_epilogue_entry_emit(writer):
    module = Module("direct-epilogue-entry split-K")
    writer._mxoptDirectArgumentOffset = writer.argLoader.getOffset()
    writer._mxoptDirectEpilogueEntry = Label(writer.labels.getNameInc("MxoptDirectWaveReducer"), "")
    value = writer._mxoptDirectEntryAlpha
    if direct_epilogue_entry_n32_gate(writer.states.kernel):
        for delta, name in enumerate(("AddressD", "AddressD+1", "StridesD", "StridesD+1"),2):
            module.add(VReadfirstlaneB32(dst=sgpr(name),src=vgpr(value+delta)))
    if not direct_epilogue_entry_n32_gate(writer.states.kernel):
        module.add(VReadfirstlaneB32(dst=sgpr("Alpha"),src=vgpr(value)))
    module.add(TextBlock(f"s_branch {writer._mxoptDirectEpilogueEntry.getLabelName()}\n"))
    return module



def direct_epilogue_entry_fill(writer):
    offset = writer._mxoptDirectArgumentOffset
    start = writer.sgprs[writer.states.numStoreSgprNames[0]]
    previous = writer.argLoader.getOffset()
    writer.argLoader.setOffset(offset)
    loads = writer.argLoader.loadAllKernArg(start, "KernArgAddress", writer.states.numStoreSgprToLoad)
    writer.argLoader.setOffset(previous)
    entry_loads, entry_scales, entry_alpha = writer._mxoptDirectEntryArguments
    if direct_epilogue_entry_n32_gate(writer.states.kernel):
        entry_loads.add(loads)
    else:
        adjustment = getattr(writer, "_mxoptDirectEntryLoadBaseAdjustment", 0)
        unused = (writer.states.numStoreSgprNames == ["AddressScaleA", "AddressScaleB",
            "AddressScaleAlphaVec", "AddressBias", "BiasType", "BiasStride",
            "activationAlpha", "activationBeta", "ActivationType"]
            and writer.states.numStoreSgprNameSizes == [2,2,2,2,1,1,1,1,1])
        for instruction in loads.flatitems():
            operands = instruction.getParams()
            assert len(operands) == 3 and isinstance(operands[2], int)
            # Null bias and ActivationType==0 make these four words irrelevant to
            # this arm. Rejected arguments take the normal full argument loads.
            if unused and isinstance(instruction, SLoadB128) and operands[2] == offset+32:
                continue
            entry_loads.add(type(instruction)(dst=operands[0],base=operands[1],
                soffset=operands[2]+adjustment,comment=instruction.comment))
    entry_scales.add(TextBlock("s_waitcnt lgkmcnt(0)\n"))
    def early(line):
        entry_scales.add(TextBlock(line+"\n"))
    mxopt.common.common_splitk128_loaded_store_guards(writer, early, writer._mxoptDirectEntryFallback)
    registers = []
    for tc in ("A", "B"):
        reg = writer.sgprs["AddressScale"+tc]
        target = writer._mxoptDirectScalarScales+len(registers) if direct_epilogue_entry_n32_gate(writer.states.kernel) else reg
        registers.append(target)
        load = Label(writer.labels.getNameInc("MxoptEntryScale"+tc), "")
        done = Label(writer.labels.getNameInc("MxoptEntryScaleDone"+tc), "")
        early(f"s_cmp_eq_u64 {sgpr(reg,2)}, 0")
        early(f"s_cbranch_scc0 {load.getLabelName()}")
        early(f"s_mov_b32 s{target}, 1.0")
        early(f"s_branch {done.getLabelName()}")
        entry_scales.add(load)
        early(f"s_load_dword s{target}, {sgpr(reg,2)}, 0")
        entry_scales.add(done)
    value = writer._mxoptDirectEntryAlpha
    if direct_epilogue_entry_n32_gate(writer.states.kernel):
        writer._mxoptDirectFoldScales.add(TextBlock("s_waitcnt lgkmcnt(0)\n"+"".join(f"v_mul_f32 v{value}, v{value}, s{reg}\n" for reg in registers)))
        lines = [f"v_mov_b32 v{value}, s[sgprAlpha]"]
    else:
        lines = ["s_waitcnt lgkmcnt(0)",f"v_mov_b32 v{value}, s[sgprAlpha]",
            *[f"v_mul_f32 v{value}, v{value}, s{reg}" for reg in registers]]
    entry_alpha.add(TextBlock("\n".join(lines)+"\n"))
    if direct_epilogue_entry_n32_gate(writer.states.kernel):
        for delta, name in enumerate(("AddressD", "AddressD+1", "StridesD", "StridesD+1"),2):
            entry_alpha.add(VMovB32(dst=vgpr(value+delta),src=sgpr(name)))
    entry_alpha.add(VMovB32(dst=vgpr(value+1),src=1))
    return entry_loads



def direct_epilogue_entry_output(writer, emit, value):
    # The one-wave map has no wave-row contribution.
    if direct_epilogue_entry_n32_gate(writer.states.kernel):
        emit(f"v_lshrrev_b32 v{value+26}, 4, v[vgprSerial]")
        emit(f"v_lshlrev_b32 v{value+26}, 2, v{value+26}")
        emit(f"v_lshl_add_u32 v{value+26}, s[sgprWorkGroup0], 5, v{value+26}")
        emit(f"v_and_b32 v{value+25}, 15, v[vgprSerial]")
        emit(f"v_mul_lo_u32 v{value+25}, v{value+25}, s[sgprStrideD1J]")
        emit(f"v_add_lshl_u32 v{value+24}, v{value+25}, v{value+26}, 1")
    else:
        # The direct branch bypasses the generic global-write coordinate setup.
        emit(f"v_lshrrev_b32 v{value+25}, 6, v[vgprSerial]")
        emit(f"v_and_b32 v{value+26}, 1, v{value+25}")
        emit(f"v_lshlrev_b32 v{value+26}, 5, v{value+26}")
        emit(f"v_and_b32 v{value+27}, 63, v[vgprSerial]")
        emit(f"v_lshrrev_b32 v{value+27}, 4, v{value+27}")
        emit(f"v_lshl_add_u32 v{value+26}, v{value+27}, 2, v{value+26}")
        emit(f"v_lshrrev_b32 v{value+25}, 1, v{value+25}")
        emit(f"v_lshlrev_b32 v{value+25}, 5, v{value+25}")
        emit(f"v_and_b32 v{value+27}, 15, v[vgprSerial]")
        emit(f"v_add_u32 v{value+25}, v{value+25}, v{value+27}")
        shift = 5 if direct_epilogue_entry_n32_gate(writer.states.kernel) else 6
        emit(f"v_lshl_add_u32 v{value+26}, s[sgprWorkGroup0], {shift}, v{value+26}")
        emit(f"v_lshl_add_u32 v{value+25}, s[sgprWorkGroup1], {shift}, v{value+25}")
        emit(f"v_mul_lo_u32 v{value+25}, v{value+25}, s[sgprStrideD1J]")
        emit(f"v_add_lshl_u32 v{value+24}, v{value+25}, v{value+26}, 1")
    d = writer.sgprs['SrdD']
    emit(f"s_mov_b64 s[{d}:{d+1}], s[sgprAddressD:sgprAddressD+1]")
    emit(f"s_mov_b32 s{d+2}, 0xfffff000")
    emit(f"s_mov_b32 s{d+3}, Srd127_96")



def direct_epilogue_entry_arguments(writer, fallback):
    writer._mxoptDirectEntryArguments = tuple(Module("direct-epilogue-entry entry arguments") for _ in range(3))
    writer._mxoptDirectFoldScales = Module("N32 folded scales after K loop")
    if direct_epilogue_entry_n32_gate(writer.states.kernel):
        writer._mxoptDirectScalarScales = writer.sgprPool.checkOutAligned(2,100,tag="MxoptN32ScalarScales",preventOverflow=False)
        assert writer._mxoptDirectScalarScales >= 100
    # Native entry/LR atoms were built before this lease; keep their temporary
    # VGPR indices below the persistent alpha/eligibility pair.
    boundary = max(writer.vgprPool.size(), SPLITK128_EPILOGUE_VGPR_FLOOR)
    writer._mxoptDirectEntryAlpha = writer.vgprPool.checkOutAligned(
        6 if direct_epilogue_entry_n32_gate(writer.states.kernel) else 2,boundary,tag="mxopt persistent folded alpha and output ABI",preventOverflow=False)
    assert writer._mxoptDirectEntryAlpha >= boundary
    writer._mxoptDirectEntryFallback = fallback
    return writer._mxoptDirectEntryArguments



def direct_epilogue_entry_skip_store_guards(writer, module, scratch):
    ready = Label(writer.labels.getNameInc("MxoptProvenStoreArguments"), "")
    module.add(VReadfirstlaneB32(dst=sgpr(scratch),src=vgpr(writer._mxoptDirectEntryAlpha+1)))
    module.add(SCmpEQU32(src0=sgpr(scratch),src1=1))
    module.add(SCBranchSCC1(labelName=ready.getLabelName()))
    return ready



def direct_epilogue_entry_early_weights(writer, kernel, raw):
    # Optional-argument SMEM writes through s88; hold the low temporary range
    # so the earlier weight requests use disjoint SRD/address scratch.
    with writer.allocTmpSgpr(4, alignment=4, tag="mxopt pending store argument destinations"):
        return mxopt.early_weight_loads.early_weight_loads_splitk128_weight(writer, kernel, raw, tiles=2)

"""Guard the raw BF16 ABI once, then branch directly to the lean store."""

# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT


def direct_epilogue_entry_n512_guard(writer, module, fallback):
    writer._mxoptN512DirectStore=Label(writer.labels.getNameInc('MxoptN512DirectStore'),'')
    with writer.allocTmpSgpr(10,alignment=4,tag='n512 direct store guard') as lease:
        args,activation,scratch=lease.idx,lease.idx+8,lease.idx+9
        module.add(SAndB32(dst=sgpr(scratch),src0=sgpr('ArgType'),src1=255))
        module.add(SCmpEQU32(src0=sgpr(scratch),src1=2))
        module.add(SCBranchSCC1(labelName=fallback.getLabelName()))
        module.add(SAndB32(dst=sgpr(scratch),src0=sgpr('GSU'),src1=4095))
        for register,value in ((scratch,1),('Beta',0),('WorkGroup2',0)):
            module.add(SCmpEQU32(src0=sgpr(register),src1=value))
            module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
        for offset in (0,4):
            module.add(SLoadB128(dst=sgpr(args+offset,4),base=sgpr('KernArgAddress',2),soffset=120+offset*4))
        module.add(SLoadB32(dst=sgpr(activation),base=sgpr('KernArgAddress',2),soffset=168))
        module.add(SWaitCnt(kmcnt=0))
        for index in range(8):
            module.add(SOrB32(dst=sgpr(activation),src0=sgpr(activation),src1=sgpr(args+index)))
        module.add(SCmpEQU32(src0=sgpr(activation),src1=0))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))



def direct_epilogue_entry_n512_publish_accumulators(writer, module):
    module.add(writer._mxoptN512DirectStore)
    module.add(SNop(7,comment="direct entry: MFMA accumulator read latency"))



def direct_epilogue_entry_n32_proven_geometry(writer, module, scratch):
    """Reuse the closed entry proof before repeating reducer geometry guards."""
    if not direct_epilogue_entry_n32_gate(writer.states.kernel):
        return None
    return direct_epilogue_entry_skip_store_guards(writer,module,scratch)


def direct_epilogue_entry_n512_before_setup(original, store):
    """Enter the guarded direct store before unused generic epilogue setup."""
    module=Module('n512 guarded store before generic epilogue setup')
    items=list(original.items())
    assert isinstance(items[0],Label)
    module.add(items[0])
    for item in store.items():module.add(item)
    for item in items[1:]:module.add(item)
    return module


def direct_epilogue_entry_n32_fold_scales(writer):
    """Fold early scalar loads at the emitted reducer entry, after metadata fill."""
    module = Module("N32 reducer scalar scale fold")
    module.add(writer._mxoptDirectFoldScales)
    module.add(SNop(0))
    module.add(VReadfirstlaneB32(dst=sgpr("Alpha"),src=vgpr(writer._mxoptDirectEntryAlpha)))
    return module

def direct_epilogue_entry_n2048_gate(kernel):
    return (mxopt.variant(kernel,'direct-epilogue-entry') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'custom-store-epilogue') == 'n2048')


def direct_epilogue_entry_n2048_prepare(writer,kernel,module):
    flag = writer.sgprPool.checkOut(1,tag='N2048 direct store eligibility',preventOverflow=False)
    writer._mxoptN2048StoreReady = flag
    reject = Label(writer.labels.getNameInc('N2048DirectStoreReject'),'')
    module.add(SMovB32(dst=sgpr(flag),src=0))
    mxopt.custom_store_epilogue.custom_store_epilogue_n2048_guard(writer,module,writer._mxoptN2048WeightResource,reject)
    module.add(SMovB32(dst=sgpr(flag),src=1))
    module.add(reject)
