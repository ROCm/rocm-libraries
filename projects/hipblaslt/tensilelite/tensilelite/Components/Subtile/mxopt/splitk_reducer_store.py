# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Direct packed BF16 output for the guarded split-K reducer."""
from rocisa.code import Module, Label, TextBlock
from rocisa.container import sgpr
from rocisa.instruction import VReadfirstlaneB32, SCmpEQU32
from rocisa.container import vgpr
from tensilelite.Components.Subtile import mxopt


def splitk_reducer_store_n32_gate(kernel):
    return (mxopt.variant(kernel, "splitk-reducer-store") == "n32"
        and mxopt.last_arrival_splitk.last_arrival_splitk_n32_gate(kernel))


def splitk_reducer_store_n32_geometry(writer, module, emit, fallback):
    kernel = writer.states.kernel
    tiles = kernel["MxDescriptorM"]//32
    for name, size in [("SizeI",kernel["MxDescriptorM"]),("SizeJ",32),("SizeL",5120),("skGrid",mxopt.common.common_n32_splitk_grid(kernel)),("skTiles",tiles)]:
        if name in ("skGrid","skTiles") and writer.isPersistentConstantsToVgprEnabled(kernel):
            with writer.allocTmpSgpr(1,tag="n32 reducer geometry") as lease:
                module.add(VReadfirstlaneB32(dst=sgpr(lease.idx),src=vgpr(writer.states.persistentConstVgprs[name])))
                module.add(SCmpEQU32(src0=sgpr(lease.idx),src1=size))
        else:
            emit(f"s_cmp_eq_u32 s[sgpr{name}], {size}")
        emit(f"s_cbranch_scc0 {fallback}")


def splitk_reducer_store_splitk128_emit(writer, kernel, reduced_value=None):
    module = Module("splitk-reducer-store split-K packed output")
    fallback = Label(writer.labels.getNameInc("MxoptSplitKStoreGeneric"), "")
    value = reduced_value if reduced_value is not None else writer.vgprPool.checkOutAligned(44 if mxopt.enabled(kernel,"wide-output-store") else 28,4,"mxopt splitk reducer packed output",preventOverflow=False)
    with writer.allocTmpSgpr(1,tag="mxopt splitk reducer output stride") as scratch:
        scalar = scratch.idx
        def emit(line):
            module.add(TextBlock(line+"\n"))
        proven = None
        if mxopt.enabled(kernel,"direct-epilogue-entry") and splitk_reducer_store_n32_gate(kernel):
            proven = mxopt.direct_epilogue_entry.direct_epilogue_entry_n32_proven_geometry(writer,module,scalar)
        if splitk_reducer_store_n32_gate(kernel):
            splitk_reducer_store_n32_geometry(writer,module,emit,fallback.getLabelName())
        for name, size in ([] if splitk_reducer_store_n32_gate(kernel) or hasattr(writer,"_mxoptSplitKStoreEligibility") else [("SizeI",1152),("SizeJ",128),("SizeL",5120),("skGrid",144),("skTiles",36)]):
            emit(f"s_cmp_eq_u32 s[sgpr{name}], {size}")
            emit(f"s_cbranch_scc0 {fallback.getLabelName()}")
        if proven is None and mxopt.enabled(kernel, "direct-epilogue-entry"):
            proven = mxopt.direct_epilogue_entry.direct_epilogue_entry_skip_store_guards(writer, module, scalar)
        if proven is None:
            mxopt.common.common_splitk128_fresh_store_guards(writer, emit, fallback.getLabelName())
        else:
            for name in ("AddressBias", "AddressScaleAlphaVec"):
                emit(f"s_cmp_eq_u64 {sgpr(writer.sgprs[name],2)}, 0")
                emit(f"s_cbranch_scc0 {fallback.getLabelName()}")
            for name in ("Beta", "ActivationType"):
                emit(f"s_cmp_eq_u32 {sgpr(writer.sgprs[name])}, 0")
                emit(f"s_cbranch_scc0 {fallback.getLabelName()}")
        if proven is not None:
            module.add(proven)
        emit(f"s_lshl_b32 s{scalar}, s[sgprStrideD1J], 5")
        if mxopt.enabled(kernel, "direct-epilogue-entry"):
            mxopt.direct_epilogue_entry.direct_epilogue_entry_output(writer, emit, value)
        else:
            emit(f"v_add_lshl_u32 v{value+24}, v{writer.vgprs.coutRowPtrD}, v{writer.vgprs.coord0}, 1")
        if reduced_value is None:
            for i in range(16):
                emit(f"v_accvgpr_read_b32 v{value+i}, acc{i}")
        for i in range(0,16,2):
            emit(f"v_pk_mul_f32 v[{value+i}:{value+i+1}], s[sgprAlpha:sgprAlpha+1], v[{value+i}:{value+i+1}] op_sel_hi:[0,1,1]")
        for i in range(0,16,2):
            emit(f"v_pk_add_f32 v[{value+i}:{value+i+1}], 0, v[{value+i}:{value+i+1}]")
        for i in range(8):
            emit(f"v_cvt_pk_bf16_f32 v{value+16+i}, v{value+2*i}, v{value+2*i+1}")
        if mxopt.enabled(kernel,"wide-output-store"):
            mxopt.wide_output_store.wide_output_store_splitk128_emit(emit, value, scalar, kernel)
        else:
            nt = " nt" if not splitk_reducer_store_n32_gate(kernel) or kernel["NonTemporalD"] & 4 else ""
            for chunk in range(4):
                offset = "0" if chunk < 2 else f"s{scalar}"
                emit(f"buffer_store_dwordx2 v[{value+16+2*chunk}:{value+17+2*chunk}], v{value+24}, s[sgprSrdD:sgprSrdD+3], {offset} offen offset:{32*(chunk%2)}{nt}")
        emit("s_endpgm // exact grid has one partial per workgroup")
    if reduced_value is None:
        writer.vgprPool.checkIn(value)
    module.add(fallback)
    return module


def splitk_reducer_store_splitk128_capture_applies(kernel):
    return ((mxopt.last_arrival_splitk.last_arrival_splitk_gate(kernel) or splitk_reducer_store_n32_gate(kernel))
        and (splitk_reducer_store_n32_gate(kernel) or mxopt.enabled(kernel, "lds-ring"))
        and (splitk_reducer_store_n32_gate(kernel) or mxopt.lds_ring.lds_ring_splitk128_gate(kernel))
        and not mxopt.enabled(kernel,"direct-epilogue-entry"))


def splitk_reducer_store_splitk128_skip_staging(writer, kernel, target):
    """The guarded packed reducer does not consume generic bias/scale staging."""
    module = Module("splitk-reducer-store skip unused bias and scalar-alpha staging")
    if not (splitk_reducer_store_splitk128_capture_applies(kernel)
            and hasattr(writer,"_mxoptSplitKStoreEligibility")):
        return module
    fallback = Label(writer.labels.getNameInc("MxoptSplitKStageGeneric"),"")
    def emit(line):module.add(TextBlock(line+"\n"))
    if splitk_reducer_store_n32_gate(kernel):
        splitk_reducer_store_n32_geometry(writer,module,emit,fallback.getLabelName())
    with writer.allocTmpSgpr(1,tag="mxopt packed reducer staging eligibility") as lease:
        emit(f"v_readfirstlane_b32 {sgpr(lease.idx)}, v{writer._mxoptSplitKStoreEligibility}")
        emit(f"s_cmp_eq_u32 {sgpr(lease.idx)}, 0")
        emit(f"s_cbranch_scc1 {target}")
    module.add(fallback)
    return module


def splitk_reducer_store_splitk128_save_beta(writer):
    if splitk_reducer_store_n32_gate(writer.states.kernel):
        return Module("N32 original beta capture remains in its native load hook")
    """Retain beta while common arguments are live, before StreamK aliases it."""
    module = Module("split-K original beta before partition")
    if not hasattr(writer,"_mxoptSplitKStoreEligibility"):
        writer._mxoptSplitKStoreEligibility = writer.vgprPool.checkOutAligned(
            1,96,tag="mxopt retained store eligibility",preventOverflow=False)
    module.add(TextBlock(f"v_mov_b32 v{writer._mxoptSplitKStoreEligibility}, s[sgprBeta]\n"))
    return module


def splitk_reducer_store_splitk128_capture_eligibility(writer, ready=False):
    if splitk_reducer_store_n32_gate(writer.states.kernel):
        return splitk_reducer_store_n32_capture_eligibility(writer, ready)
    """Combine saved beta, exact grid and the normal completed store arguments."""
    module = Module("split-K original store eligibility")
    value = writer._mxoptSplitKStoreEligibility
    done = Label(writer.labels.getNameInc("MxoptStoreEligibilityReady"),"")
    def emit(line):module.add(TextBlock(line+"\n"))
    with writer.allocTmpSgpr(2,tag="mxopt capture store eligibility") as lease:
        arg,beta = lease.idx,lease.idx+1
        emit(f"v_readfirstlane_b32 s{beta}, v{value}")
        emit(f"v_mov_b32 v{value}, 1")
        emit(f"s_and_b32 s{arg}, s[sgprArgType], 255")
        emit(f"s_cmp_eq_u32 s{arg}, 2")
        emit(f"s_cbranch_scc1 {done.getLabelName()}")
        for name in ("AddressBias","AddressScaleAlphaVec"):
            for n in range(2):emit(f"s_or_b32 s{beta}, s{beta}, {sgpr(writer.sgprs[name]+n)}")
        emit(f"s_or_b32 s{beta}, s{beta}, s[sgprActivationType]")
        emit(f"v_mov_b32 v{value}, s{beta}")
    module.add(done)
    return module


def splitk_reducer_store_n32_reduced(writer, kernel, value):
    """Convert the reducer's live VGPR sums without an accumulator round trip."""
    if not splitk_reducer_store_n32_gate(kernel):
        return Module("N32 reduced output not enabled")
    return splitk_reducer_store_splitk128_emit(writer,kernel,reduced_value=value)


def splitk_reducer_store_splitk128_reject_ring(writer, module):
    """A stock-loop fallback cannot use the packed exact-grid store."""
    if hasattr(writer, "_mxoptSplitKStoreEligibility"):
        module.add(TextBlock(f"v_mov_b32 v{writer._mxoptSplitKStoreEligibility}, 1\n"))


def splitk_reducer_store_n32_capture_eligibility(writer, ready=False):
    """Keep the original beta load alongside normal asynchronous store arguments."""
    module = Module("split-K original store eligibility")
    # The fused N32 owner can precede the normal asynchronous store load.
    # Its reducer uses fresh ABI guards until a retained value exists.
    if ready and splitk_reducer_store_n32_gate(writer.states.kernel) and not hasattr(writer,"_mxoptSplitKStoreEligibility"):
        return module
    if not ready:
        value = writer.vgprPool.checkOutAligned(1,96,tag="mxopt retained store eligibility",preventOverflow=False)
        writer._mxoptSplitKStoreEligibility = value
        writer._mxoptSplitKOriginalBeta = writer.sgprPool.checkOut(1,tag="mxopt original store beta")
    value = writer._mxoptSplitKStoreEligibility
    beta = writer._mxoptSplitKOriginalBeta
    done = Label(writer.labels.getNameInc("MxoptStoreEligibilityReady"),"")
    def emit(line):module.add(TextBlock(line+"\n"))
    with writer.allocTmpSgpr(1,tag="mxopt capture store eligibility") as lease:
        arg=lease.idx
        if not ready:emit(f"v_mov_b32 v{value}, 1")
        emit(f"s_and_b32 s{arg}, s[sgprArgType], 255")
        emit(f"s_cmp_eq_u32 s{arg}, 2")
        emit(f"s_cbranch_scc1 {done.getLabelName()}")
        if not ready:
            emit(f"s_load_dword s{beta}, s[sgprKernArgAddress:sgprKernArgAddress+1], 116")
        else:
            for name in ("AddressBias","AddressScaleAlphaVec"):
                for n in range(2):emit(f"s_or_b32 s{beta}, s{beta}, {sgpr(writer.sgprs[name]+n)}")
            emit(f"s_or_b32 s{beta}, s{beta}, s[sgprActivationType]")
            emit(f"v_mov_b32 v{value}, s{beta}")
    module.add(done)
    if ready:writer.sgprPool.checkIn(beta)
    return module

