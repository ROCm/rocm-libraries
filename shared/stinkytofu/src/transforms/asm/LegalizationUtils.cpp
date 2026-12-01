/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "stinkytofu/transforms/asm/LegalizationUtils.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <regex>
#include <vector>

#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/GfxIsa.hpp"
#include "stinkytofu/ir/asm/ReadWriteOperands.hpp"
#include "stinkytofu/ir/asm/RegisterKey.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"

namespace stinkytofu {
Legalized legalizeVNop(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId) {
    assert(inst->getUnifiedOpcode() == GFX::v_nop && "Invalid v_nop instruction");
    // Check if this is a v_nop with count > 1
    int count = inst->getSrcReg(0).literalInt;
    if (count <= 1) {
        inst->erase();
        return {nullptr, nullptr};
    }

    // Get the instruction descriptor and comment
    const HwInstDesc* desc = inst->getHwInstDesc();
    const CommentData* comment = inst->getModifier<CommentData>();

    StinkyInstruction* firstInst = nullptr;
    StinkyInstruction* lastInst = nullptr;

    // Create 'count' separate nop instructions before inst
    for (int i = 0; i < count; ++i) {
        StinkyInstruction* newInst = irBuilder.create(desc, inst);

        // v_nop has no operands - just add comment if present
        if (comment) {
            newInst->addModifier<CommentData>(*comment);
        }

        if (!firstInst) firstInst = newInst;
        lastInst = newInst;
    }

    // Remove the original instruction
    inst->erase();

    return {firstInst, lastInst};
}

Legalized legalizeVCmpX(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId,
                        const std::map<std::string, int>& archCaps) {
    // Check if this architecture supports CMPX writes to SGPR
    auto it = archCaps.find("CMPXWritesSGPR");
    if (it != archCaps.end() && it->second) {
        // No lowering needed on this architecture
        return {nullptr, nullptr};
    }

    // Get instruction details
    const HwInstDesc* desc = inst->getHwInstDesc();
    assert(desc != nullptr && "Instruction descriptor is not supported on this architecture");
    assert(desc->mnemonic != nullptr && "Missing mnemonic in instruction descriptor");

    std::string mnemonic(desc->mnemonic);
    size_t pos = mnemonic.find("_cmpx_");
    if (pos == std::string::npos) return {nullptr, nullptr};  // Not a v_cmpx instruction

    // Check if destination is EXEC
    const auto& destRegs = inst->getDestRegs();
    if (destRegs.empty()) return {nullptr, nullptr};

    // Get wavefront size
    int wavefrontSize = getWaveFrontSize(archId);

    // Replace v_cmpx with v_cmp
    mnemonic.replace(pos, 6, "_cmp_");

    uint16_t cmpOpcode = getMnemonicToIsaOpcode(mnemonic, archId);
    const HwInstDesc* cmpDesc = getMCIDByIsaOp(cmpOpcode, archId);

    assert(cmpDesc != nullptr && "v_cmp_* is not supported on this architecture");

    StinkyInstruction* cmpInst = irBuilder.create(cmpDesc, inst);

    // Any v_cmpx that reaches here writes EXEC (CMPXWritesSGPR is false on this
    // arch), so the split v_cmp must target VCC regardless of how the source path
    // represented the EXEC destination. The rocisa->asm path types dest[0] as
    // RegType::EXEC/EXEC_LO; the logical/adaptor path may encode EXEC as a plain
    // SGPR (index 126/127), which a type-only check missed — leaving v_cmp writing
    // EXEC and tripping the emulator's isVcmpX assertion. Remap unconditionally.
    StinkyRegister destReg = StinkyRegister::getVCCRegister(wavefrontSize);
    cmpInst->addDestReg(destReg);

    // Copy source registers
    for (const auto& srcReg : inst->getSrcRegs()) {
        cmpInst->addSrcReg(srcReg);
    }

    // Copy modifiers (comment, etc.)
    const CommentData* comment = inst->getModifier<CommentData>();
    if (comment) {
        cmpInst->addModifier<CommentData>(*comment);
    }

    // Create s_mov exec, vcc instruction
    const HwInstDesc* movDesc;
    StinkyRegister execReg;
    if (wavefrontSize == 32) {
        movDesc = getMCIDByUOp(GFX::s_mov_b32, archId);
        execReg = StinkyRegister(RegType::EXEC_LO, 0, 1);
    } else {
        movDesc = getMCIDByUOp(GFX::s_mov_b64, archId);
        execReg = StinkyRegister(RegType::EXEC, 0, 1);
    }

    assert(movDesc != nullptr && "s_mov_b32 or s_mov_b64 is not supported on this architecture");

    StinkyInstruction* movInst = irBuilder.create(movDesc, inst);
    movInst->addDestReg(execReg);
    movInst->addSrcReg(destReg);
    if (comment) {
        movInst->addModifier<CommentData>(*comment);
    }

    // Remove the original v_cmpx instruction
    inst->erase();

    return {cmpInst, movInst};
}

Legalized legalizeWaitCnt(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId) {
    // Only legalize on gfx12.5 (either stepping).
    // TODO: Support other SeparateVMcnt + SeparateLGKMcnt archs (e.g. gfx1200,
    // gfx1201). Need to verify whether they also support combined instructions
    // (s_wait_loadcnt_dscnt, s_wait_storecnt_dscnt).
    if (!isGfx125(archId)) return {nullptr, nullptr};

    // Get wait count data from modifiers
    const SWaitCntData* waitData = inst->getModifier<SWaitCntData>();
    if (!waitData) return {nullptr, nullptr};

    // Get comment if present
    const CommentData* commentMod = inst->getModifier<CommentData>();
    std::string comment = commentMod ? commentMod->comment : "";

    // Check which counters are present
    bool hasVlcnt = (waitData->vlcnt != -1);
    bool hasVscnt = (waitData->vscnt != -1);
    bool hasDlcnt = (waitData->dlcnt != -1);
    bool hasDscnt = (waitData->dscnt != -1);
    bool hasKmcnt = (waitData->kmcnt != -1);

    // Combine dlcnt and dscnt into a single dscnt for gfx1250
    int combinedDscnt = -1;
    if (hasDlcnt && hasDscnt) {
        combinedDscnt = std::min(waitData->dlcnt, waitData->dscnt);
    } else if (hasDlcnt) {
        combinedDscnt = waitData->dlcnt;
    } else if (hasDscnt) {
        combinedDscnt = waitData->dscnt;
    }

    bool hasCombinedDs = (combinedDscnt != -1);

    StinkyInstruction* firstInst = nullptr;
    StinkyInstruction* lastInst = nullptr;

    // Helper to create single wait instruction before inst
    auto createSingleWait = [&](GFX opcode, int count) -> StinkyInstruction* {
        const HwInstDesc* desc = getMCIDByUOp(opcode, archId);
        StinkyInstruction* waitInst = irBuilder.create(desc, inst);
        waitInst->addSrcReg(StinkyRegister(clampToWaitCntField(count)));
        if (!comment.empty()) {
            waitInst->addModifier<CommentData>(CommentData{comment});
        }
        return waitInst;
    };

    // Helper to create combined wait instruction before inst. memCount is the
    // loadcnt or storecnt half, dsCount the dscnt half.
    auto createCombinedWait = [&](GFX opcode, int memCount, int dsCount) -> StinkyInstruction* {
        const HwInstDesc* desc = getMCIDByUOp(opcode, archId);
        StinkyInstruction* waitInst = irBuilder.create(desc, inst);
        waitInst->addSrcReg(StinkyRegister(packMemDsWaitCnt(memCount, dsCount)));
        if (!comment.empty()) {
            waitInst->addModifier<CommentData>(CommentData{comment});
        }
        return waitInst;
    };

    // Case 1: Both VMEM load and DS operations
    if (hasVlcnt && hasCombinedDs) {
        lastInst = createCombinedWait(GFX::s_wait_loadcnt_dscnt, waitData->vlcnt, combinedDscnt);
        if (!firstInst) firstInst = lastInst;
        hasVlcnt = false;
        hasCombinedDs = false;
    }
    // Case 2: Both VMEM store and DS operations
    else if (hasVscnt && hasCombinedDs) {
        lastInst = createCombinedWait(GFX::s_wait_storecnt_dscnt, waitData->vscnt, combinedDscnt);
        if (!firstInst) firstInst = lastInst;
        hasVscnt = false;
        hasCombinedDs = false;
    }

    // Case 3: Separate wait instructions for remaining counters
    if (hasVlcnt) {
        lastInst = createSingleWait(GFX::s_wait_loadcnt, waitData->vlcnt);
        if (!firstInst) firstInst = lastInst;
    }
    if (hasVscnt) {
        lastInst = createSingleWait(GFX::s_wait_storecnt, waitData->vscnt);
        if (!firstInst) firstInst = lastInst;
    }
    if (hasCombinedDs) {
        lastInst = createSingleWait(GFX::s_wait_dscnt, combinedDscnt);
        if (!firstInst) firstInst = lastInst;
    }
    if (hasKmcnt) {
        lastInst = createSingleWait(GFX::s_wait_kmcnt, waitData->kmcnt);
        if (!firstInst) firstInst = lastInst;
    }

    assert(lastInst && "legalizeWaitCnt: no wait instruction created");
    lastInst->addModifier<SWaitCntData>(*waitData);

    // Remove the original s_waitcnt instruction
    if (firstInst) inst->erase();

    return {firstInst, lastInst};
}

Legalized legalizeBarrier(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId) {
    return legalizeBarrier(inst, irBuilder, archId, -1, false, false);
}

Legalized legalizeBarrier(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId,
                          int barrierId, bool separate, bool wait) {
    // Only legalize on gfx12.5 (either stepping).
    if (!isGfx125(archId)) return {nullptr, nullptr};

    // Get modifiers to transfer
    const CommentData* commentMod = inst->getModifier<CommentData>();
    std::string comment = commentMod ? commentMod->comment : "";
    const MemTokenData* memTokenMod = inst->getModifier<MemTokenData>();
    const GirActionData* girActionMod = inst->getModifier<GirActionData>();

    auto createBarrier = [&](GFX opcode) {
        const HwInstDesc* desc = getMCIDByUOp(opcode, archId);
        StinkyInstruction* barrier = irBuilder.create(desc, inst);
        barrier->addSrcReg(StinkyRegister(barrierId));
        if (memTokenMod) barrier->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
        return barrier;
    };

    StinkyInstruction* firstInst = nullptr;
    StinkyInstruction* lastInst = nullptr;
    if (separate) {
        firstInst = lastInst = createBarrier(wait ? GFX::s_barrier_wait : GFX::s_barrier_signal);
    } else {
        firstInst = createBarrier(GFX::s_barrier_signal);
        lastInst = createBarrier(GFX::s_barrier_wait);
    }
    if (girActionMod) {
        firstInst->addModifier<GirActionData>(*girActionMod);
        if (lastInst != firstInst) lastInst->addModifier<GirActionData>(*girActionMod);
    }

    if (!comment.empty()) lastInst->addModifier<CommentData>(CommentData{comment});
    // A partial completion contract belongs before the first barrier operation.
    if (const auto* tensorWait = inst->getModifier<SWaitTensorCntData>())
        firstInst->addModifier<SWaitTensorCntData>(*tensorWait);

    // Remove the original s_barrier instruction
    inst->erase();

    return {firstInst, lastInst};
}

/// Helper function to adjust symbolic register name for split instructions
static std::string adjustSymbolicRegName(const std::string& symbolicName, int offsetAdjust = 0) {
    if (symbolicName.empty()) return "";

    // Pattern: ${name}+${digitBase}
    static const std::regex pattern(R"(^(.+)\+(\d+)$)");
    std::smatch match;

    if (!std::regex_match(symbolicName, match, pattern)) return "";  // Format doesn't match

    // Extract captured groups
    std::string baseName = match[1].str();      // Group 1: name
    int digitBase = std::stoi(match[2].str());  // Group 2: digitBase

    // Calculate new base offset
    int newDigitBase = digitBase + offsetAdjust;

    // Build adjusted name: ${baseName}+${newDigitBase}
    return baseName + "+" + std::to_string(newDigitBase);
}

Legalized legalizeDSLoadB192(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId) {
    // DSLoadB192: ds_load_b192 v[a:a+5], v[b] offset:X
    // →
    // ds_load_b128 v[a:a+3], v[b] offset:X
    // ds_load_b64  v[a+4:a+5], v[b] offset:X+16

    // Get the original destination and source registers
    assert(inst->getNumDestRegs() == 1 && inst->getNumSrcRegs() == 1 &&
           "invalid ds_load_b192 format.");

    StinkyRegister origDst = inst->getDestReg(0);  // Loaded data destination
    StinkyRegister origSrc = inst->getSrcReg(0);   // Address source

    // Get the original DS modifiers (offset, etc.)
    const DSModifiers* origDSMod = inst->getModifier<DSModifiers>();
    int baseOffset = origDSMod ? origDSMod->offset : 0;

    // Get comment if present
    const CommentData* commentMod = inst->getModifier<CommentData>();
    std::string comment = commentMod ? commentMod->comment : "";
    const MemTokenData* memTokenMod = inst->getModifier<MemTokenData>();

    // Create ds_load_b128 v[a:a+3], v[b] offset:X
    const HwInstDesc* desc1 = getMCIDByUOp(GFX::ds_load_b128, archId);
    StinkyInstruction* load1 = irBuilder.create(desc1, inst);

    StinkyRegister dstData1{origDst.reg.type, origDst.reg.idx, 4};

    if (!origDst.getSymbolicName().empty()) {
        dstData1.setSymbolicName(origDst.getSymbolicName());
    }
    load1->addDestReg(dstData1);
    load1->addSrcReg(origSrc);

    DSModifiers dsModifiers1;
    if (origDSMod) {
        dsModifiers1 = *origDSMod;
    }
    dsModifiers1.offset = baseOffset;
    load1->addModifier<DSModifiers>(dsModifiers1);

    if (!comment.empty()) {
        load1->addModifier<CommentData>(CommentData{comment});
    }
    if (memTokenMod) {
        load1->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
    }

    // Create ds_load_b64 v[a+4:a+5], v[b] offset:X+16
    const HwInstDesc* desc2 = getMCIDByUOp(GFX::ds_load_b64, archId);
    StinkyInstruction* load2 = irBuilder.create(desc2, inst);

    assert(origDst.reg.idx + 4 < std::numeric_limits<uint16_t>::max() &&
           "Invalid destination register index");

    uint32_t dstData2Idx = static_cast<uint16_t>(origDst.reg.idx + 4);
    StinkyRegister dstData2{origDst.reg.type, dstData2Idx, 2};

    if (!origDst.getSymbolicName().empty()) {
        std::string adjustedName = adjustSymbolicRegName(origDst.getSymbolicName(), 4);
        if (!adjustedName.empty()) {
            dstData2.setSymbolicName(adjustedName);
        }
    }
    load2->addDestReg(dstData2);
    load2->addSrcReg(origSrc);

    DSModifiers dsModifiers2;
    if (origDSMod) {
        dsModifiers2 = *origDSMod;
    }
    dsModifiers2.offset = baseOffset + 16;
    load2->addModifier<DSModifiers>(dsModifiers2);

    if (!comment.empty()) {
        load2->addModifier<CommentData>(CommentData{comment});
    }
    if (memTokenMod) {
        load2->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
    }

    // Remove the original ds_load_b192 instruction
    inst->erase();

    return {load1, load2};
}

Legalized legalizeDSStoreB192(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId) {
    // DSStoreB192: ds_store_b192 v[addr], v[b:b+5] offset:X
    // →
    // ds_store_b128 v[addr], v[b:b+3] offset:X
    // ds_store_b64  v[addr], v[b+4:b+5] offset:X+16

    // Get the original address and source data registers
    assert(inst->getNumDestRegs() == 0 && inst->getNumSrcRegs() == 2 &&
           "invalid ds_store_b192 format.");

    StinkyRegister origDstAddr = inst->getSrcReg(0);  // Address (first source)
    StinkyRegister origSrcData = inst->getSrcReg(1);  // Data registers (second source)

    // Get the original DS modifiers (offset, etc.)
    const DSModifiers* origDSMod = inst->getModifier<DSModifiers>();
    int baseOffset = origDSMod ? origDSMod->offset : 0;

    // Get comment if present
    const CommentData* commentMod = inst->getModifier<CommentData>();
    std::string comment = commentMod ? commentMod->comment : "";
    const MemTokenData* memTokenMod = inst->getModifier<MemTokenData>();

    // Create ds_store_b128 v[a], v[b:b+3] offset:X
    const HwInstDesc* desc1 = getMCIDByUOp(GFX::ds_store_b128, archId);
    StinkyInstruction* store1 = irBuilder.create(desc1, inst);

    store1->addSrcReg(origDstAddr);

    StinkyRegister srcData1{origSrcData.reg.type, origSrcData.reg.idx, 4};

    if (!origSrcData.getSymbolicName().empty()) {
        srcData1.setSymbolicName(origSrcData.getSymbolicName());
    }
    store1->addSrcReg(srcData1);

    DSModifiers dsModifiers1;
    if (origDSMod) {
        dsModifiers1 = *origDSMod;
    }
    dsModifiers1.offset = baseOffset;
    store1->addModifier<DSModifiers>(dsModifiers1);

    if (!comment.empty()) {
        store1->addModifier<CommentData>(CommentData{comment});
    }
    if (memTokenMod) {
        store1->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
    }

    // Create ds_store_b64 v[a], v[b+4:b+5] offset:X+16
    const HwInstDesc* desc2 = getMCIDByUOp(GFX::ds_store_b64, archId);
    StinkyInstruction* store2 = irBuilder.create(desc2, inst);

    store2->addSrcReg(origDstAddr);

    assert(origSrcData.reg.idx + 4 < std::numeric_limits<uint16_t>::max() &&
           "Invalid source register index");

    uint32_t srcData2Idx = static_cast<uint16_t>(origSrcData.reg.idx + 4);
    StinkyRegister srcData2{origSrcData.reg.type, srcData2Idx, 2};

    if (!origSrcData.getSymbolicName().empty()) {
        std::string adjustedName = adjustSymbolicRegName(origSrcData.getSymbolicName(), 4);
        if (!adjustedName.empty()) {
            srcData2.setSymbolicName(adjustedName);
        }
    }
    store2->addSrcReg(srcData2);

    DSModifiers dsModifiers2;
    if (origDSMod) {
        dsModifiers2 = *origDSMod;
    }
    dsModifiers2.offset = baseOffset + 16;
    store2->addModifier<DSModifiers>(dsModifiers2);

    if (!comment.empty()) {
        store2->addModifier<CommentData>(CommentData{comment});
    }
    if (memTokenMod) {
        store2->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
    }

    // Remove the original ds_store_b192 instruction
    inst->erase();

    return {store1, store2};
}

Legalized legalizeDSStoreB256(StinkyInstruction* inst, AsmIRBuilder& irBuilder, GfxArchID archId) {
    // DSStoreB256: ds_store_b256 v[addr], v[b:b+7] offset:X
    // →
    // ds_write_b128/ds_store_b128 v[addr], v[b:b+3] offset:X
    // ds_write_b128/ds_store_b128 v[addr], v[b+4:b+7] offset:X+16

    // Get the original address and source data registers
    assert(inst->getNumDestRegs() == 0 && inst->getNumSrcRegs() == 2 &&
           "invalid ds_store_b256 format.");

    StinkyRegister origDstAddr = inst->getSrcReg(0);  // Address (first source)
    StinkyRegister origSrcData = inst->getSrcReg(1);  // Data registers (second source)

    // Get the original DS modifiers (offset, etc.)
    const DSModifiers* origDSMod = inst->getModifier<DSModifiers>();
    int baseOffset = origDSMod ? origDSMod->offset : 0;

    // Get comment if present
    const CommentData* commentMod = inst->getModifier<CommentData>();
    std::string comment = commentMod ? commentMod->comment : "";
    const MemTokenData* memTokenMod = inst->getModifier<MemTokenData>();

    const HwInstDesc* dsB128Desc = getMCIDByUOp(GFX::ds_store_b128, archId);

    // Create ds_write_b128/ds_store_b128 v[a], v[b:b+3] offset:X
    StinkyInstruction* store1 = irBuilder.create(dsB128Desc, inst);

    store1->addSrcReg(origDstAddr);

    StinkyRegister srcData1{origSrcData.reg.type, origSrcData.reg.idx, 4};

    if (!origSrcData.getSymbolicName().empty()) {
        srcData1.setSymbolicName(origSrcData.getSymbolicName());
    }
    store1->addSrcReg(srcData1);

    DSModifiers dsModifiers1;
    if (origDSMod) {
        dsModifiers1 = *origDSMod;
    }
    dsModifiers1.offset = baseOffset;
    store1->addModifier<DSModifiers>(dsModifiers1);

    if (!comment.empty()) {
        store1->addModifier<CommentData>(CommentData{comment});
    }
    if (memTokenMod) {
        store1->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
    }

    // Create ds_write_b128/ds_store_b128 v[a], v[b+4:b+7] offset:X+16
    StinkyInstruction* store2 = irBuilder.create(dsB128Desc, inst);

    store2->addSrcReg(origDstAddr);

    assert(origSrcData.reg.idx + 4 < std::numeric_limits<uint16_t>::max() &&
           "Invalid source register index");

    uint32_t srcData2Idx = static_cast<uint16_t>(origSrcData.reg.idx + 4);
    StinkyRegister srcData2{origSrcData.reg.type, srcData2Idx, 4};

    if (!origSrcData.getSymbolicName().empty()) {
        std::string adjustedName = adjustSymbolicRegName(origSrcData.getSymbolicName(), 4);
        if (!adjustedName.empty()) {
            srcData2.setSymbolicName(adjustedName);
        }
    }
    store2->addSrcReg(srcData2);

    DSModifiers dsModifiers2;
    if (origDSMod) {
        dsModifiers2 = *origDSMod;
    }
    dsModifiers2.offset = baseOffset + 16;
    store2->addModifier<DSModifiers>(dsModifiers2);

    if (!comment.empty()) {
        store2->addModifier<CommentData>(CommentData{comment});
    }
    if (memTokenMod) {
        store2->addModifier<MemTokenData>(MemTokenData{memTokenMod->tokens});
    }

    // Remove the original ds_store_b256 instruction
    inst->erase();

    return {store1, store2};
}

namespace {
// Add `reg` to the dest list of `inst`, unless a register with the same
// RegType/idx is already present. SCC/VCC/EXEC are singletons, so RegType+idx
// is sufficient to detect duplicates introduced by an upstream stage or by an
// instruction that already encodes the register as an explicit operand.
void addUniqueSpecialDest(StinkyInstruction* inst, const StinkyRegister& reg) {
    for (const StinkyRegister& d : inst->getDestRegs())
        if (isSameRegister(d, reg)) return;
    inst->addDestReg(reg);
}

void addUniqueSpecialSrc(StinkyInstruction* inst, const StinkyRegister& reg) {
    for (const StinkyRegister& s : inst->getSrcRegs())
        if (isSameRegister(s, reg)) return;
    inst->addSrcReg(reg);
}
}  // namespace

void legalizeImplicitSpecialRegisters(StinkyInstruction* inst, uint32_t wavefrontSize) {
    if (inst == nullptr) return;

    if (inst->is(IF_ImplicitReadSCC)) addUniqueSpecialSrc(inst, StinkyRegister::getSCCRegister());
    if (inst->is(IF_ImplicitWriteSCC)) addUniqueSpecialDest(inst, StinkyRegister::getSCCRegister());

    if (inst->is(IF_ImplicitReadVCC))
        addUniqueSpecialSrc(inst, StinkyRegister::getVCCRegister(wavefrontSize));
    if (inst->is(IF_ImplicitReadEXEC))
        addUniqueSpecialSrc(inst, StinkyRegister::getEXECRegister(wavefrontSize));
    if (inst->is(IF_ImplicitWriteEXEC))
        addUniqueSpecialDest(inst, StinkyRegister::getEXECRegister(wavefrontSize));
}

void legalizeReadWriteSources(StinkyInstruction* inst) {
    if (inst == nullptr) return;
    const HwInstDesc* desc = inst->getHwInstDesc();
    if (desc == nullptr || desc->operandFields.empty()) return;

    // operandFields describes the printed operands in order, so the slot a dest
    // field names is its position among the dest fields -- the same walk
    // collectReadWriteTies and the verifier use, so all three agree on which
    // register a field means.
    size_t destSlot = 0;
    for (const HwInstDesc::OperandFieldDesc& field : desc->operandFields) {
        if (!field.isDest) continue;
        const size_t slot = destSlot++;
        if (!readsDestination(*inst, slot)) continue;
        if (slot >= inst->getDestRegs().size()) continue;

        // By value: addSrcReg can reallocate the dest vector's neighbour, and a
        // reference into getDestRegs() would not survive that.
        const StinkyRegister rw = inst->getDestRegs()[slot];
        if (!rw.isRegister()) continue;

        // Full-operand equality, matching collectReadWriteTies: a source that
        // merely overlaps is a different value and would not tie.
        bool present = false;
        for (const StinkyRegister& src : inst->getSrcRegs()) {
            if (src == rw) {
                present = true;
                break;
            }
        }
        if (!present) inst->addSrcReg(rw);
    }
}

void assertReadWriteSourcesPresent([[maybe_unused]] const StinkyInstruction* inst) {
#ifndef NDEBUG
    if (inst == nullptr) return;
    const HwInstDesc* desc = inst->getHwInstDesc();
    if (desc == nullptr) return;

    const std::vector<StinkyRegister>& destRegs = inst->getDestRegs();
    const std::vector<StinkyRegister>& srcRegs = inst->getSrcRegs();
    size_t destIdx = 0;
    for (const HwInstDesc::OperandFieldDesc& field : desc->operandFields) {
        if (!field.isDest) continue;
        const size_t slot = destIdx++;
        if (!readsDestination(*inst, slot)) continue;

        if (slot >= destRegs.size()) {
            std::cerr << "Read-write operand missing from destRegs\n"
                      << "  Instruction: " << desc->mnemonic << ": ";
            inst->dump(std::cerr);
            assert(false && "Read-write operand missing from destRegs");
            continue;
        }

        const StinkyRegister& reg = destRegs[slot];
        if (!reg.isRegister()) continue;
        if (std::find(srcRegs.begin(), srcRegs.end(), reg) == srcRegs.end()) {
            std::cerr << "Read-write operand missing from srcRegs\n"
                      << "  Instruction: " << desc->mnemonic << ": ";
            inst->dump(std::cerr);
            std::cerr << "  Register: ";
            reg.dump(std::cerr);
            assert(false && "Read-write operand missing from srcRegs");
        }
    }
#endif
}

}  // namespace stinkytofu
