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
#ifndef _WIN32
#include <cxxabi.h>
#endif
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "AllHwMappings.hpp"
#include "code.hpp"
#include "container.hpp"
#include "instruction/branch.hpp"
#include "instruction/cmp.hpp"
#include "instruction/common.hpp"
#include "instruction/cvt.hpp"
#include "instruction/mem.hpp"
#include "instruction/mfma.hpp"
#include "stinkytofu/Config/Config.h"
#include "stinkytofu/Version.h"
#include "stinkytofu/analysis/asm/HazardVerifierPass.hpp"
#include "stinkytofu/bindings/python/LogicalModule.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HwRegHelpers.hpp"
#include "stinkytofu/ir/asm/ReadWriteOperands.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkySignature.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmEmitter.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/LegalizationUtils.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterAllocationConfig.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterBudget.hpp"
#include "stinkytofu/transforms/logical/LowerLogicalModulePipeline.hpp"

#ifdef ROCISA_HAVE_HELLOWORLD_STATIC_PLUGIN
#include "HelloWorldPass.hpp"  // declares stinkytofu::registerHelloWorldPassPlugin()
#endif

namespace nb = nanobind;

namespace stinkytofu {
static GirActionData girActionOf(const rocisa::GirActionData& src);
}

namespace rocisa {
// Scheduler-introspection seam for logical leaves (logical-IR migration).
//
// A LogicalLeaf classifies itself from its own logical opcode via the three
// opcode -> classification tables below. This is the end-state source of truth:
// the scheduler asks the logical IR "what are you?" and the logical IR answers
// from its opcode alone -- no rocisa instruction required. The tables are grown
// one region's opcodes at a time as emission is flipped to leaves; makeLogicalLeaf
// cross-checks every entry against the rocisa instruction the leaf replaces (see
// the oracle there), so a wrong or missing entry is caught immediately, and the
// tables can be trusted to subsume rocisa before the rocisa classes retire.
//
// Mismatch inventory (logical opcode name != rocisa class, so a table entry must
// be added explicitly when those regions are flipped) is recorded in the
// migration doc §10.5; none of those opcodes occur on the local-read path.
// A `logical_region` flips *every* dispatcher-built instruction in it to a leaf,
// not just the one op the region targets (e.g. localReadDo also emits SMovB32 /
// VMovB32 leaves). So these tables mirror rocisa's *whole* classification scheme:
// the default is the rocisa Instruction base answer (Other / None / 1), and only
// opcodes whose rocisa class overrides the base are listed. That way any plain
// Other instruction that incidentally becomes a leaf matches rocisa for free,
// while a genuinely special category the table is still missing (e.g. a stray
// LocalWrite / GlobalRead) trips the makeLogicalLeaf oracle instead of silently
// diverging. Enumerators are fully qualified because this namespace (rocisa) also
// has struct types of the same names, which would otherwise shadow the opcode.
static SchedCategory schedCategoryForOpcode(stinkytofu::logical::Opcode op) {
    namespace Logical = stinkytofu::logical;
    switch (op) {
        // --- local-read region: every LDS (DS) read -> LocalRead ---
        case Logical::DSLoadU8:
        case Logical::DSLoadI8:
        case Logical::DSLoadU16:
        case Logical::DSLoadI16:
        case Logical::DSLoadB16:
        case Logical::DSLoadB32:
        case Logical::DSLoadB64:
        case Logical::DSLoadB96:
        case Logical::DSLoadB128:
        case Logical::DSLoadB192:
        case Logical::DSLoad2B32:
        case Logical::DSLoad2B64:
        case Logical::DSLoadB96TrB6:
        case Logical::DSLoadB64TrB4:
        case Logical::DSLoadB64TrB8:
        case Logical::DSLoadB64TrB16:
        case Logical::DSLoadB128TrB16:
        case Logical::DSLoadD16HIU8:
        case Logical::DSLoadD16HIU16:
            return SchedCategory::LocalRead;
        // --- local-write region: every LDS (DS) write -> LocalWrite ---
        case Logical::DSStoreB8:
        case Logical::DSStoreB16:
        case Logical::DSStoreU16:
        case Logical::DSStoreB32:
        case Logical::DSStoreB64:
        case Logical::DSStoreB96:
        case Logical::DSStoreB128:
        case Logical::DSStoreB192:
        case Logical::DSStoreB256:
        case Logical::DSStore2B32:
        case Logical::DSStore2B64:
        case Logical::DSStoreB8HID16:
        case Logical::DSStoreD16HIB16:
        // ds_bpermute_b32 ([G] epilogue edge-shift, ShiftVectorComponentsMFMA):
        //     rocisa DSBPermuteB32 derives from DSStoreInstruction, so its
        //     schedCategory() is LocalWrite (LocalWriteInstruction base). It is a
        //     lane-cross permute, not a real LDS store, but the scheduler counts
        //     it as LocalWrite; mirror that here so the makeLogicalLeaf oracle
        //     matches when the edge-shift math is flipped. schedExactKind/
        //     schedWeight use the Instruction base (None/1) on both sides.
        case Logical::DSBPermuteB32:
            return SchedCategory::LocalWrite;
        // --- mfma region: matrix ops -> MFMA (matches rocisa
        //     {MFMA,SMFMA,MXMFMA}Instruction::schedCategory). All three rocisa
        //     classes override only schedCategory; schedExactKind/schedWeight use
        //     the Instruction base, so no entry is needed in those tables. ---
        case Logical::MFMA:
        case Logical::MXMFMA:
        case Logical::SMFMA:
            return SchedCategory::MFMA;
        // --- global-read region ([C3] non-TDM buffer-load): every MUBUF
        //     buffer_load -> GlobalRead, matching rocisa
        //     GlobalReadInstruction::schedCategory() which MUBUFReadInstruction
        //     inherits. (SMemLoad / flat GlobalLoad* are also GlobalRead in rocisa
        //     but are not flipped to leaves yet, so they need no case here.)
        //     GlobalReadInstruction overrides only schedCategory; schedExactKind/
        //     schedWeight use the Instruction base, so no entry in those tables. ---
        case Logical::BufferLoadB32:
        case Logical::BufferLoadB64:
        case Logical::BufferLoadB96:
        case Logical::BufferLoadB128:
        case Logical::BufferLoadD16U8:
        case Logical::BufferLoadD16HIU8:
        case Logical::BufferLoadD16B16:
        case Logical::BufferLoadD16HIB16:
            return SchedCategory::GlobalRead;
        // --- kernarg s_load (SMemLoadInstruction), [A] prologue P3-18. rocisa
        //     SMemLoadInstruction inherits GlobalReadInstruction, so schedCategory is
        //     GlobalRead (matching today's countGlobalRead); the leaf must match or the
        //     makeLogicalLeaf oracle trips. ArgumentLoader emits widths B32..B512.
        //     schedExactKind/schedWeight use the Instruction base -> no entry there.
        //     NOTE: deliberately NOT added to the prefetch leaf-detection lists
        //     (itemContainsPrefetchLoad / containsPrefetchLoad) -- rocisa
        //     isPrefetchLoadInst excludes SMemLoad, so a prologue s_load leaf must not
        //     count as a prefetch load either. ---
        case Logical::SLoadB32:
        case Logical::SLoadB64:
        case Logical::SLoadB128:
        case Logical::SLoadB256:
        case Logical::SLoadB512:
            return SchedCategory::GlobalRead;
        default:
            // rocisa Instruction::schedCategory() base answer. GlobalRead
            // opcodes get explicit cases as their regions flip.
            return SchedCategory::Other;
    }
}

static SchedExactKind schedExactKindForOpcode(stinkytofu::logical::Opcode op) {
    namespace Logical = stinkytofu::logical;
    switch (op) {
        // Metadata v_mov_b32 count (matches rocisa VMovB32::schedExactKind).
        case Logical::VMovB32:
            return SchedExactKind::VMovB32;
        // Exact DS-write widths the scheduler counts separately
        // (countDSStoreB128 / countDSStoreB192), matching rocisa
        // DSStoreB128/B192::schedExactKind.
        case Logical::DSStoreB128:
            return SchedExactKind::DSStoreB128;
        case Logical::DSStoreB192:
            return SchedExactKind::DSStoreB192;
        default:
            return SchedExactKind::None;
    }
}

static int schedWeightForOpcode(stinkytofu::logical::Opcode op) {
    namespace Logical = stinkytofu::logical;
    switch (op) {
        // b192/b256 ds ops lower to two physical ops -> weighted local-read /
        // local-write count 2 (matches rocisa DSLoadB192 / DSStoreB192 /
        // DSStoreB256::schedWeight).
        case Logical::DSLoadB192:
        case Logical::DSStoreB192:
        case Logical::DSStoreB256:
            return 2;
        default:
            return 1;
    }
}

SchedCategory LogicalLeaf::schedCategory() const {
    if (!logicalInst) return SchedCategory::None;
    return schedCategoryForOpcode(logicalInst->getOpcode());
}

SchedExactKind LogicalLeaf::schedExactKind() const {
    if (!logicalInst) return SchedExactKind::None;
    return schedExactKindForOpcode(logicalInst->getOpcode());
}

int LogicalLeaf::schedWeight() const {
    if (!logicalInst) return 1;
    return schedWeightForOpcode(logicalInst->getOpcode());
}

std::string LogicalLeaf::schedOpcodeName() const {
    if (!logicalInst) return "";
    return stinkytofu::logical::getOpcodeName(logicalInst->getOpcode());
}

// LDS mem-token forwarding (Phase 3 §10.2 A): mirror rocisa Instruction's
// setMemToken/getMemToken onto the wrapped logical instruction's memtoken field
// so a leaf is a drop-in for the post-construction inst.setMemToken(...) call in
// Component._emitLdsRead, and so getMemToken-based passes (postMainLoopBarrier...
// _getTokenList) read the leaf's tokens.
void LogicalLeaf::setMemToken(const std::shared_ptr<MemTokenData>& token) {
    if (!logicalInst) return;
    if (token)
        logicalInst->memtoken = token->tokens;
    else
        logicalInst->memtoken = std::nullopt;
}

std::shared_ptr<MemTokenData> LogicalLeaf::getMemToken() const {
    if (!logicalInst || !logicalInst->memtoken) return nullptr;
    return std::make_shared<MemTokenData>(*logicalInst->memtoken);
}

// GIR frame-action accessors (logical-IR migration). gir_to_rocisa._stamp_action
// stamps each anchor over the built module AFTER an eager leaf was frozen; forward
// the action onto the wrapped logical instruction's giraction (what ToStinkyAsmPass
// carries and GirFrameAnalysis consumes), converting rocisa's shape to StinkyTofu's
// via girActionOf -- byte-identical to the lazy rocisa->logical path. Mirror onto
// the rocisa instruction so clone() (cloneLeafDeep rebuilds the logical form from
// rocisaInst, which re-derives giraction in createLogicalFromRocisa) stays faithful.
void LogicalLeaf::setGirActionData(uint64_t actionId, uint64_t anchorAction, GirActionKind kind,
                                   const std::vector<GirAccess>& accesses) {
    if (rocisaInst) rocisaInst->setGirActionData(actionId, anchorAction, kind, accesses);
    if (logicalInst)
        logicalInst->giraction =
            stinkytofu::girActionOf(GirActionData{actionId, anchorAction, kind, accesses});
}

void LogicalLeaf::clearGirActionData() {
    if (rocisaInst) rocisaInst->clearGirActionData();
    if (logicalInst) logicalInst->giraction.reset();
}

std::shared_ptr<GirActionData> LogicalLeaf::getGirActionData() const {
    return rocisaInst ? rocisaInst->getGirActionData() : nullptr;
}

// Mutable waitcnt accessors (logical-IR migration, §7.5 -- first mutable leaf).
// swaitcnt is {vlcnt,vscnt,dlcnt,dscnt,kmcnt,maxLgkmcnt,maxVmcnt}; dscnt is [3].
// Writes update the logical form (what the lowering emits) and mirror onto the
// rocisa instruction so clone()/sched_rocisa_view see the rewritten value.
int LogicalLeaf::getWaitDscnt() const {
    if (logicalInst && logicalInst->swaitcnt) return (*logicalInst->swaitcnt)[3];
    if (const auto* w = dynamic_cast<const SWaitCnt*>(rocisaInst.get())) return w->dscnt;
    return -1;
}

void LogicalLeaf::setWaitDscnt(int v) {
    if (logicalInst) {
        if (!logicalInst->swaitcnt)
            logicalInst->swaitcnt = std::array<int, 7>{-1, -1, -1, -1, -1, -1, -1};
        (*logicalInst->swaitcnt)[3] = v;
    }
    if (auto* w = dynamic_cast<SWaitCnt*>(rocisaInst.get())) w->dscnt = v;
}

std::string LogicalLeaf::getLeafComment() const {
    if (logicalInst) return logicalInst->comment;
    return rocisaInst ? rocisaInst->comment : std::string();
}

void LogicalLeaf::setLeafComment(const std::string& c) {
    if (logicalInst) logicalInst->comment = c;
    if (rocisaInst) rocisaInst->comment = c;
}
}  // namespace rocisa

namespace {
using namespace rocisa;
using namespace stinkytofu;

// Module options of the removed cap / throttle ds_load pacing. Still accepted, no longer read.
bool isRemovedDsPacingOption(const std::string& key) {
    static const std::unordered_set<std::string> removed = {"DsReadPerCap",
                                                            "DsReadPerWmma",
                                                            "DsIssueCapSpanCycles",
                                                            "DsIssueCapMode",
                                                            "DsReadThrottleLatency",
                                                            "DsReadThrottleTransitionFactor",
                                                            "DsReadThrottleTransitionEntries",
                                                            "DsSlotFirst",
                                                            "BarrierHalfSlack"};
    return removed.count(key) > 0;
}

StinkyRegister toStinkyRegister(const Container* container, bool hasVgprMsb, GfxArchID arch);
StinkyRegister toStinkyRegister(const InstructionInput& input, bool hasVgprMsb, GfxArchID arch);

std::string itemToString(const rocisa::Item* item) {
    return item->toString();
}

static std::string formatModulePath(const std::vector<const std::string*>& moduleNames) {
    std::string out;
    for (size_t i = 0; i < moduleNames.size(); ++i) {
        if (i) out += '/';
        out += moduleNames[i] ? *moduleNames[i] : std::string("<null>");
    }
    return out;
}

// Forward decls (definitions appear below; convertFLATModifiers references them).
stinkytofu::MUBUFScope convertMUBUFScope(rocisa::CacheScope scope);
stinkytofu::TemporalHint convertTemporalHint(rocisa::TemporalHint th);

// Helper functions to convert rocisa modifiers to stinkytofu modifiers
stinkytofu::DSModifiers convertDSModifiers(const rocisa::DSModifiers& rocMod) {
    return stinkytofu::DSModifiers(rocMod.na, rocMod.offset, rocMod.offset0, rocMod.offset1,
                                   rocMod.gds);
}

stinkytofu::FLATModifiers convertFLATModifiers(const rocisa::FLATModifiers& rocMod,
                                               const std::map<std::string, int>& asmCaps) {
    bool hasGLCModifier = asmCaps.count("HasGLCModifier") && asmCaps.at("HasGLCModifier");
    bool hasSC0Modifier = asmCaps.count("HasSC0Modifier") && asmCaps.at("HasSC0Modifier");
    return stinkytofu::FLATModifiers(
        rocMod.offset12, rocMod.glc, rocMod.slc, rocMod.lds, rocMod.isStore, hasGLCModifier,
        hasSC0Modifier, convertMUBUFScope(rocMod.scope), convertTemporalHint(rocMod.th));
}

stinkytofu::MUBUFScope convertMUBUFScope(rocisa::CacheScope scope) {
    switch (scope) {
        case rocisa::CacheScope::SCOPE_CU:
            return stinkytofu::MUBUFScope::SCOPE_CU;
        case rocisa::CacheScope::SCOPE_SE:
            return stinkytofu::MUBUFScope::SCOPE_SE;
        case rocisa::CacheScope::SCOPE_DEV:
            return stinkytofu::MUBUFScope::SCOPE_DEV;
        case rocisa::CacheScope::SCOPE_SYS:
            return stinkytofu::MUBUFScope::SCOPE_SYS;
        default:
            return stinkytofu::MUBUFScope::SCOPE_NONE;
    }
}

// rocisa and StinkyTofu use the same ISA TH[2:0] encoding, but keep distinct enum
// types; map explicitly rather than static_cast so the two stay decoupled. Note
// TH_WB aliases TH_LU and TH_NT_WB aliases TH_RESERVED (same encoding), so only the
// canonical labels appear here.
stinkytofu::TemporalHint convertTemporalHint(rocisa::TemporalHint th) {
    switch (th) {
        case rocisa::TemporalHint::TH_RT:
            return stinkytofu::TemporalHint::TH_RT;
        case rocisa::TemporalHint::TH_NT:
            return stinkytofu::TemporalHint::TH_NT;
        case rocisa::TemporalHint::TH_HT:
            return stinkytofu::TemporalHint::TH_HT;
        case rocisa::TemporalHint::TH_LU:
            return stinkytofu::TemporalHint::TH_LU;
        case rocisa::TemporalHint::TH_NT_RT:
            return stinkytofu::TemporalHint::TH_NT_RT;
        case rocisa::TemporalHint::TH_RT_NT:
            return stinkytofu::TemporalHint::TH_RT_NT;
        case rocisa::TemporalHint::TH_NT_HT:
            return stinkytofu::TemporalHint::TH_NT_HT;
        case rocisa::TemporalHint::TH_RESERVED:
            return stinkytofu::TemporalHint::TH_RESERVED;
        default:
            return stinkytofu::TemporalHint::TH_NONE;
    }
}

stinkytofu::NonVolatile convertNonVolatile(rocisa::NonVolatile nv) {
    switch (nv) {
        case rocisa::NonVolatile::NV_NONE:
            return stinkytofu::NonVolatile::NV_NONE;
        case rocisa::NonVolatile::NV:
            return stinkytofu::NonVolatile::NV;
        default:
            return stinkytofu::NonVolatile::NV_NONE;
    }
}

stinkytofu::MUBUFModifiers convertMUBUFModifiers(const rocisa::MUBUFModifiers& rocMod,
                                                 const std::map<std::string, int>& asmCaps) {
    bool hasGLCModifier = asmCaps.count("HasGLCModifier") && asmCaps.at("HasGLCModifier");
    bool hasSC0Modifier = asmCaps.count("HasSC0Modifier") && asmCaps.at("HasSC0Modifier");
    stinkytofu::MUBUFScope scope = convertMUBUFScope(rocMod.scope);
    stinkytofu::TemporalHint th = convertTemporalHint(rocMod.th);
    stinkytofu::NonVolatile nv = convertNonVolatile(rocMod.nv);
    return stinkytofu::MUBUFModifiers(rocMod.offen, rocMod.offset12, rocMod.glc, rocMod.slc,
                                      rocMod.nt, rocMod.lds, rocMod.isStore, hasGLCModifier,
                                      hasSC0Modifier, scope, th, nv);
}

/// Returns true when vaddr is the MUBUF "off" keyword.
bool isOffVaddrContainer(const rocisa::Container* vaddr) {
    if (auto* regCont = dynamic_cast<const rocisa::RegisterContainer*>(vaddr)) {
        return regCont->isOff;
    }
    return false;
}

/// Build modifiers matching rocisa's MUBUF address form: real vaddr operands
/// use `offen`, while `off` keeps the no-vaddr form.
stinkytofu::MUBUFModifiers buildMUBUFModifiersForBufferOp(
    const std::optional<rocisa::MUBUFModifiers>& rocMubuf, const rocisa::Container* vaddr,
    const std::map<std::string, int>& asmCaps) {
    bool hasGLCModifier = asmCaps.count("HasGLCModifier") && asmCaps.at("HasGLCModifier");
    bool hasSC0Modifier = asmCaps.count("HasSC0Modifier") && asmCaps.at("HasSC0Modifier");

    stinkytofu::MUBUFModifiers mod = rocMubuf.has_value()
                                         ? convertMUBUFModifiers(rocMubuf.value(), asmCaps)
                                         : stinkytofu::MUBUFModifiers(
                                               /*offen=*/false, /*offset12=*/0, /*glc=*/false,
                                               /*slc=*/false, /*nt=*/false, /*lds=*/false,
                                               /*isStore=*/false, hasGLCModifier, hasSC0Modifier,
                                               stinkytofu::MUBUFScope::SCOPE_NONE);

    if (!mod.offen && !isOffVaddrContainer(vaddr)) {
        mod.offen = 1;
    }
    return mod;
}

stinkytofu::SMEMModifiers convertSMEMModifiers(const rocisa::SMEMModifiers& rocMod,
                                               const std::map<std::string, int>& asmCaps) {
    bool hasSCOPEModifier = asmCaps.count("HasSCOPEModifier") && asmCaps.at("HasSCOPEModifier");
    return stinkytofu::SMEMModifiers(rocMod.glc, rocMod.nv != rocisa::NonVolatile::NV_NONE,
                                     rocMod.offset, hasSCOPEModifier,
                                     convertMUBUFScope(rocMod.scope));
}

stinkytofu::GLOBALModifiers convertGLOBALModifiers(const rocisa::GLOBALModifiers& rocMod,
                                                   const std::map<std::string, int>& asmCaps) {
    bool hasGLCModifier = asmCaps.count("HasGLCModifier") && asmCaps.at("HasGLCModifier");
    bool hasSC0Modifier = asmCaps.count("HasSC0Modifier") && asmCaps.at("HasSC0Modifier");
    bool hasDLCModifier = asmCaps.count("HasDLCModifier") && asmCaps.at("HasDLCModifier");
    return stinkytofu::GLOBALModifiers(rocMod.offset, convertTemporalHint(rocMod.th),
                                       convertMUBUFScope(rocMod.scope), rocMod.glc, rocMod.slc,
                                       rocMod.dlc, rocMod.lds, rocMod.isStore, hasGLCModifier,
                                       hasSC0Modifier, hasDLCModifier);
}

stinkytofu::TENSORModifiers convertTENSORModifiers(const rocisa::TENSORModifiers& rocMod) {
    return stinkytofu::TENSORModifiers(convertMUBUFScope(rocMod.scope),
                                       convertTemporalHint(rocMod.th),
                                       convertNonVolatile(rocMod.nv), rocMod.isStore);
}

stinkytofu::SDelayAluData convertSDelayAluData(const rocisa::SDelayAlu* delayAluInst) {
    // Convert DelayALUType to SDelayAluData::InstType
    auto convertType = [](rocisa::DelayALUType type) -> SDelayAluData::InstType {
        switch (type) {
            case rocisa::DelayALUType::VALU:
                return SDelayAluData::InstType::VALU;
            case rocisa::DelayALUType::SALU:
                return SDelayAluData::InstType::SALU;
            case rocisa::DelayALUType::TRANS:
                return SDelayAluData::InstType::TRANS;
            default:
                return SDelayAluData::InstType::NO_DEP;
        }
    };

    auto params = delayAluInst->getParams();

    assert(params.size() >= 2 && "s_delay_alu should have at least 2 parameters");

    int instid0TypeInt = std::get<int>(params[0]);
    int instid0Cnt = std::get<int>(params[1]);

    SDelayAluData::InstType instid0Type =
        convertType(static_cast<rocisa::DelayALUType>(instid0TypeInt));

    if (!delayAluInst->hasInstID1()) {
        // Single dependency: {instid0type, instid0cnt}
        assert(params.size() == 2 && "s_delay_alu single dependency should have 2 parameters");
        return SDelayAluData(instid0Type, static_cast<int8_t>(instid0Cnt));
    }

    // Dual dependency: {instid0type, instid0cnt, instskipCnt, instid1type, instid1cnt}
    assert(params.size() == 5 && "s_delay_alu has 5 parameters");

    int instskipCnt = std::get<int>(params[2]);
    int instid1TypeInt = std::get<int>(params[3]);
    int instid1Cnt = std::get<int>(params[4]);

    SDelayAluData::InstType instid1Type =
        convertType(static_cast<rocisa::DelayALUType>(instid1TypeInt));

    return SDelayAluData(instid0Type, static_cast<int8_t>(instid0Cnt),
                         static_cast<int8_t>(instskipCnt), instid1Type,
                         static_cast<int8_t>(instid1Cnt));
}

stinkytofu::VOP3PModifiers convertVOP3PModifiers(const rocisa::VOP3PModifiers& rocMod) {
    return stinkytofu::VOP3PModifiers(rocMod.op_sel, rocMod.op_sel_hi, rocMod.byte_sel);
}

stinkytofu::DPPModifiers convertDPPModifiers(const rocisa::DPPModifiers& rocMod) {
    // rocisa's WaveSplitK reduction is the only producer; it sends
    //   row_shr   in {1, 2, 4, 8}      -> DppCtrl::ROW_SHR0 + n
    //   row_bcast in {15, 31}          -> DppCtrl::BCAST15 / BCAST31
    //   bound_ctrl in {0, 1}
    // Other fields stay at the rocisa "unset" sentinel (-1).
    constexpr int kUnset = -1;
    constexpr int kBcastLane15 = 15;  // row_bcast:15 -> DppCtrl::BCAST15
    constexpr int kBcastLane31 = 31;  // row_bcast:31 -> DppCtrl::BCAST31

    auto ctrl = stinkytofu::DppCtrl::NONE;
    if (rocMod.row_shr != kUnset) {
        auto candidate = stinkytofu::dppRowShr(rocMod.row_shr);
        if (candidate <= stinkytofu::DppCtrl::ROW_SHR_LAST) ctrl = candidate;
    } else if (rocMod.row_bcast == kBcastLane15) {
        ctrl = stinkytofu::DppCtrl::BCAST15;
    } else if (rocMod.row_bcast == kBcastLane31) {
        ctrl = stinkytofu::DppCtrl::BCAST31;
    } else if (rocMod.quad_perm.size() == 4) {
        ctrl = stinkytofu::dppQuadPerm(rocMod.quad_perm[0], rocMod.quad_perm[1],
                                       rocMod.quad_perm[2], rocMod.quad_perm[3]);
    } else if (rocMod.row_xmask != kUnset) {
        ctrl = stinkytofu::dppRowXmask(rocMod.row_xmask);
    }

    // bound_ctrl is {0, 1}. Anything else (unset -1, or stray) -> default 0.
    uint8_t boundCtrl = (rocMod.bound_ctrl == 1) ? 1 : 0;
    // rocisa has no row_mask/bank_mask field; pass default 0xF (all rows/banks active).
    return stinkytofu::DPPModifiers(ctrl, /*rowMask=*/0xF, /*bankMask=*/0xF, boundCtrl);
}

stinkytofu::SDWAModifiers convertSDWAModifiers(const rocisa::SDWAModifiers& rocMod) {
    return stinkytofu::SDWAModifiers(
        static_cast<stinkytofu::SDWAModifiers::SelectBit>(rocMod.dst_sel),
        static_cast<stinkytofu::SDWAModifiers::UnusedBit>(rocMod.dst_unused),
        static_cast<stinkytofu::SDWAModifiers::SelectBit>(rocMod.src0_sel),
        static_cast<stinkytofu::SDWAModifiers::SelectBit>(rocMod.src1_sel));
}

#ifndef NDEBUG
/// Every destination that reads itself must appear on both sides.
///
/// legalizeReadWriteSources puts the source there, so a failure means the
/// destination the field describes never reached destRegs at all.
void assertReadWriteSourcesPresent(const StinkyInstruction* inst) {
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
}
#endif

Legalized legalizeInstruction(StinkyInstruction* inst, rocisa::Instruction* rocisaInst,
                              AsmIRBuilder& irBuilder, GfxArchID archId,
                              const std::map<std::string, int>& asmCaps,
                              const std::map<std::string, int>& archCaps, bool hasVgprMsb) {
    // Attach implicit special registers (SCC/VCC/`EXEC) declared by HW flags
    // (Flags.def) to the instruction.
    legalizeImplicitSpecialRegisters(inst, getWaveFrontSize(archId));

    // A destination that keeps part of its old value is also a read, and not
    // every rocisa class lists it in getSrcParams(). This runs after
    // addModifiersToInstruction, which op_sel being half of the answer requires.
    legalizeReadWriteSources(inst);
#ifndef NDEBUG
    assertReadWriteSourcesPresent(inst);
#endif

    if (auto* swappc = dynamic_cast<rocisa::SSwapPCB64*>(rocisaInst)) {
        assert(isCall(*inst) && "SSwapPCB64 must lower to an IF_Call instruction");
        if (!swappc->calleeFuncs.empty()) {
            inst->addModifier<CallTargetData>(CallTargetData{swappc->calleeFuncs});
        }
        return {nullptr, nullptr};
    }

    if (isBranch(*inst)) {
        // Handle branch instructions
        rocisa::BranchInstruction* branchInst =
            dynamic_cast<rocisa::BranchInstruction*>(rocisaInst);
        assert(branchInst != nullptr && "This should be a rocisa Branch.");

        // SSetPCB64 records its long-branch target in a dedicated longBranchLabel
        // field (populated by the SLongBranch* helpers in rocisa extension.hpp)
        if (auto* setpc = dynamic_cast<rocisa::SSetPCB64*>(rocisaInst)) {
            if (!setpc->longBranchLabel.empty()) {
                inst->addModifier<LabelData>(LabelData{setpc->longBranchLabel});
            }
            return {nullptr, nullptr};
        }

        inst->addModifier<LabelData>(LabelData{branchInst->labelName});
        return {nullptr, nullptr};
    }

    if (inst->is(InstFlag::IF_VCmpX)) {
        return legalizeVCmpX(inst, irBuilder, archId, archCaps);
    }

    switch (inst->getUnifiedOpcode()) {
        case GFX::v_nop:
            return legalizeVNop(inst, irBuilder, archId);

        case GFX::ds_load_b192:
            return legalizeDSLoadB192(inst, irBuilder, archId);

        case GFX::ds_store_b192:
            return legalizeDSStoreB192(inst, irBuilder, archId);

        case GFX::ds_store_b256:
            return legalizeDSStoreB256(inst, irBuilder, archId);

        case GFX::s_waitcnt:
            return legalizeWaitCnt(inst, irBuilder, archId);

        case GFX::s_barrier:
            return legalizeBarrier(inst, irBuilder, archId);

        default:
            break;
    }
    return {nullptr, nullptr};
}

/// Create every StinkyInstruction that physically realizes one rocisa instruction.
std::vector<StinkyInstruction*> createStinkyInstructionsFromRocisa(rocisa::Instruction& inst,
                                                                   std::type_index rocisaTy,
                                                                   AsmIRBuilder& irBuilder,
                                                                   GfxArchID archId) {
    const HwInstDesc* hwInstDesc = getRocisaToMCID(rocisaTy, archId);

    if (hwInstDesc != nullptr) {
        // Direct mapping exists - create instruction directly
        StinkyInstruction* created = irBuilder.create(hwInstDesc);
        return created ? std::vector<StinkyInstruction*>{created}
                       : std::vector<StinkyInstruction*>{};
    }

    ConvertRocisaToHwInstFunc convFn = getConvertRocisaToHwInstFunc(rocisaTy, archId);
    if (convFn == nullptr) return {};
    return convFn(inst, irBuilder);
}

/// Add source and destination registers to StinkyInstruction
void addRegistersToInstruction(StinkyInstruction* stinkyInst, const rocisa::Instruction* inst,
                               const std::map<std::string, int>& asmCaps, bool hasVgprMsb,
                               GfxArchID archId) {
    // Skip adding registers for SDelayAlu - it uses SDelayAluData modifier instead
    if (stinkyInst->getUnifiedOpcode() == GFX::s_delay_alu) {
        return;
    }

    // Add destination registers
    for (const InstructionInput& dst : inst->getDstParams()) {
        StinkyRegister reg = toStinkyRegister(dst, hasVgprMsb, archId);
        if (reg.isValid()) {
            stinkyInst->addDestReg(reg);
        }
    }

    // Add source registers
    std::vector<InstructionInput> srcParams = inst->getSrcParams();

    // MUBUF atomics carry vdata as a read-write destination operand. rocisa
    // keeps that register in getSrcParams() for dependency tracking, but the
    // StinkyTofu instruction definition models D0 as RW and the assembly syntax
    // must not print vdata a second time as S0.
    if (dynamic_cast<const rocisa::BufferAtomicAddF32*>(inst) ||
        dynamic_cast<const rocisa::BufferAtomicCmpswapB32*>(inst) ||
        dynamic_cast<const rocisa::BufferAtomicCmpswapB64*>(inst)) {
        if (!srcParams.empty()) {
            srcParams.erase(srcParams.begin());
        }
    }

    // Adjust source parameters for VLShiftLeftAddU32 CompositeInstruction
    // VLShiftLeftAddU32 stores parameters as: {src0, src1, shift}
    // _VLShiftLeftAddU32 stores parameters as: {src0, shift, src1}
    // Assembly format is: v_lshl_add_u32 dst, src0, shift, src1
    if (typeid(*inst) == typeid(rocisa::VLShiftLeftAddU32)) {
        auto it = asmCaps.find("HasAddLshl");
        bool hasAddLshl = (it != asmCaps.end() && it->second);
        if (hasAddLshl) {
            // VLShiftLeftAddU32 order is src0, src1, shift
            // Need to swap to get: src0, shift, src1
            std::swap(srcParams[1], srcParams[2]);
        }
    }

    for (size_t i = 0; i < srcParams.size(); ++i) {
        StinkyRegister reg = toStinkyRegister(srcParams[i], hasVgprMsb, archId);
        if (reg.isValid()) {
            stinkyInst->addSrcReg(reg);
        }
    }
}

/// Helper to extract neg_lo/neg_hi modifiers from instruction string
///
/// Searches for patterns like:
///   neg_lo:[x,x] or neg_lo:[x,x,x]
///   neg_hi:[x,x] or neg_hi:[x,x,x]
/// where x is a digit
///
/// \param instString The instruction string to search
/// \return MFMANegBits with per-source negLo/negHi arrays and numSrcs populated
static MFMANegBits extractNegModifiers(const std::string& instString) {
    MFMANegBits bits;

    auto parseArray = [&](const std::string& prefix, std::array<uint8_t, 3>& arr) -> int {
        size_t pos = instString.find(prefix);
        if (pos == std::string::npos) return 0;
        size_t start = instString.find('[', pos);
        size_t end = instString.find(']', pos);
        if (start == std::string::npos || end == std::string::npos || end <= start) return 0;
        auto inner = std::string_view(instString).substr(start + 1, end - start - 1);
        int count = 0;
        for (size_t i = 0; i < inner.size() && count < 3; ++i) {
            if (inner[i] >= '0' && inner[i] <= '1') {
                arr[count++] = static_cast<uint8_t>(inner[i] - '0');
            }
        }
        return count;
    };

    int loSrcs = parseArray("neg_lo:", bits.negLo);
    int hiSrcs = parseArray("neg_hi:", bits.negHi);
    bits.numSrcs = static_cast<uint8_t>(std::max(loSrcs, hiSrcs));

    return bits;
}

/// Helper to extract matrix/scale formats from instruction string.
/// Matches: matrix_a_fmt:xxx matrix_b_fmt:yyy [matrix_a_scale_fmt:z] [matrix_b_scale_fmt:w]
///      or: matrix_a_scale_fmt:z [matrix_b_scale_fmt:w]
static MatrixFmtModifiers extractMatrixFormats(std::string_view instString) {
    MatrixFmtModifiers fmts;

    auto extractValue = [&](const char* prefix) -> std::string_view {
        size_t pos = instString.find(prefix);
        if (pos == std::string_view::npos) return {};
        size_t valStart = pos + std::string_view(prefix).size();
        size_t valEnd = instString.find_first_of(" \t\n\r", valStart);
        if (valEnd == std::string_view::npos) valEnd = instString.size();
        return instString.substr(valStart, valEnd - valStart);
    };

    auto aFmtVal = extractValue("matrix_a_fmt:");
    auto bFmtVal = extractValue("matrix_b_fmt:");
    if (!aFmtVal.empty()) fmts.fmtA = parseMatrixFmt(aFmtVal);
    if (!bFmtVal.empty()) fmts.fmtB = parseMatrixFmt(bFmtVal);

    auto aScaleVal = extractValue("matrix_a_scale_fmt:");
    auto bScaleVal = extractValue("matrix_b_scale_fmt:");
    if (!aScaleVal.empty()) fmts.scaleFmtA = parseMatrixScaleFmt(aScaleVal);
    if (!bScaleVal.empty()) fmts.scaleFmtB = parseMatrixScaleFmt(bScaleVal);

    auto aScaleSel = extractValue("matrix_a_scale:");
    auto bScaleSel = extractValue("matrix_b_scale:");
    if (!aScaleSel.empty()) fmts.scaleSelA = parseMatrixScaleSel(aScaleSel);
    if (!bScaleSel.empty()) fmts.scaleSelB = parseMatrixScaleSel(bScaleSel);

    return fmts;
}

/// Helper to handle MXMFMA instruction modifiers
void handleMXMFMAModifiers(StinkyInstruction* stinkyInst, const std::string& instString) {
    // MXMFMA takes no A/B negate; the only negate it carries is negAcc.
    auto fmts = extractMatrixFormats(instString);
    if (!fmts.empty()) {
        stinkyInst->addModifier<MatrixFmtModifiers>(fmts);
        stinkyInst->resolveMatrixFmtOverrides();
    }
    MFMAModifiers mod;
    mod.negBits = extractNegModifiers(instString);
    stinkyInst->addModifier<MFMAModifiers>(mod);
}

/// Helper to handle MFMA instruction modifiers
void handleMFMAModifiers(StinkyInstruction* stinkyInst, const std::string& instString) {
    auto fmts = extractMatrixFormats(instString);
    if (!fmts.empty()) {
        stinkyInst->addModifier<MatrixFmtModifiers>(fmts);
        stinkyInst->resolveMatrixFmtOverrides();
    }

    MFMAModifiers mod;
    mod.negBits = extractNegModifiers(instString);
    stinkyInst->addModifier<MFMAModifiers>(mod);
}

/// Helper to handle SMFMA instruction modifiers
void handleSMFMAModifiers(StinkyInstruction* stinkyInst, const std::string& instString) {
    MFMAModifiers mod;
    mod.negBits = extractNegModifiers(instString);
    stinkyInst->addModifier<MFMAModifiers>(mod);
}

/// Helper to handle global_prefetch_b8 (gl2-prefetch) temporal-hint / cache-scope
/// modifiers. Read directly from rocisa's GLOBALModifiers (via getModifier()).
void handleGlobalPrefetchModifier(StinkyInstruction* stinkyInst,
                                  const rocisa::GlobalPrefetchB8* inst) {
    const std::optional<rocisa::GLOBALModifiers>& gm = inst->getModifier();
    if (!gm) return;

    stinkytofu::TemporalHint th = convertTemporalHint(gm->th);
    stinkytofu::MUBUFScope scope = convertMUBUFScope(gm->scope);
    if (th == stinkytofu::TemporalHint::TH_NONE && scope == stinkytofu::MUBUFScope::SCOPE_NONE &&
        gm->offset == 0) {
        return;
    }
    stinkyInst->addModifier<stinkytofu::GLOBALModifiers>(
        stinkytofu::GLOBALModifiers(gm->offset, th, scope));
}

/// Helper to handle SWaitCnt instruction modifiers
void handleSWaitCntModifiers(StinkyInstruction* stinkyInst, const rocisa::SWaitCnt* waitCntInst,
                             const std::map<std::string, int>& asmCaps) {
    auto itLgkm = asmCaps.find("MaxLgkmcnt");
    int maxLgkmcnt = itLgkm != asmCaps.end() ? itLgkm->second : -1;
    auto itVm = asmCaps.find("MaxVmcnt");
    int maxVmcnt = itVm != asmCaps.end() ? itVm->second : -1;
    SWaitCntData waitCntData(waitCntInst->vlcnt, waitCntInst->vscnt, -1, waitCntInst->dscnt,
                             waitCntInst->kmcnt, maxLgkmcnt, maxVmcnt);
    stinkyInst->addModifier<SWaitCntData>(waitCntData);
}

/// Helper to handle _SWaitDscnt instruction modifiers
void handleSWaitDscntModifiers(StinkyInstruction* stinkyInst,
                               const rocisa::_SWaitDscnt* waitCntInst,
                               const std::map<std::string, int>& asmCaps) {
    auto it = asmCaps.find("MaxDscnt");
    int maxDscnt = it != asmCaps.end() ? it->second : waitCntInst->getDscnt();
    int dscnt = std::min(waitCntInst->getDscnt(), maxDscnt);
    if (auto sWaitCntData = stinkyInst->getModifier<SWaitCntData>()) {
        sWaitCntData->dscnt = dscnt;
    } else {
        SWaitCntData waitCntData;
        waitCntData.dscnt = dscnt;
        stinkyInst->addModifier<SWaitCntData>(waitCntData);
    }
}

/// Helper to handle _SWaitLoadcnt instruction modifiers
void handleSWaitLoadcntModifiers(StinkyInstruction* stinkyInst,
                                 const rocisa::_SWaitLoadcnt* waitLoadcntInst,
                                 const std::map<std::string, int>& asmCaps) {
    auto it = asmCaps.find("MaxLoadcnt");
    int maxLoadcnt = it != asmCaps.end() ? it->second : waitLoadcntInst->getLoadcnt();
    int loadcnt = std::min(waitLoadcntInst->getLoadcnt(), maxLoadcnt);
    if (auto sWaitCntData = stinkyInst->getModifier<SWaitCntData>()) {
        sWaitCntData->vlcnt = loadcnt;
    } else {
        SWaitCntData waitCntData;
        waitCntData.vlcnt = loadcnt;
        stinkyInst->addModifier<SWaitCntData>(waitCntData);
    }
}

/// Derive true16 ".l"/".h" selects from operand halfSelect and attach a
/// True16Modifiers so the suffixes survive lowering.
void attachTrue16ModifiersFromOperands(StinkyInstruction* stinkyInst,
                                       const std::shared_ptr<rocisa::Container>& dst,
                                       const std::shared_ptr<rocisa::Container>& dst1,
                                       const std::vector<InstructionInput>& srcs) {
    // rocisa and stinkytofu share the same HighBitSel values (NONE=-1, LOW=0, HIGH=1).
    auto regHalf = [](const rocisa::Container* cont) -> stinkytofu::HighBitSel {
        auto* reg = dynamic_cast<const rocisa::RegisterContainer*>(cont);
        if (reg && reg->halfSelect.has_value()) {
            return static_cast<stinkytofu::HighBitSel>(static_cast<int>(*reg->halfSelect));
        }
        return stinkytofu::HighBitSel::NONE;
    };
    auto inputHalf = [&](const InstructionInput& in) -> stinkytofu::HighBitSel {
        if (auto pptr = std::get_if<std::shared_ptr<rocisa::Container>>(&in)) {
            return regHalf(pptr->get());
        }
        return stinkytofu::HighBitSel::NONE;
    };

    stinkytofu::HighBitSel dst0 = regHalf(dst.get());
    stinkytofu::HighBitSel dstHi = regHalf(dst1.get());
    std::vector<stinkytofu::HighBitSel> srcSels;
    for (const auto& src : srcs) {
        srcSels.push_back(inputHalf(src));
    }

    // No operand tagged -> legacy / non-true16 op; emit no true16 modifier.
    bool any = dst0 != stinkytofu::HighBitSel::NONE || dstHi != stinkytofu::HighBitSel::NONE;
    for (auto s : srcSels) {
        any = any || s != stinkytofu::HighBitSel::NONE;
    }
    if (!any) {
        return;
    }

    // Assert that source count is within the 2-bit encoding limit (max 6 sources)
    assert(srcSels.size() <= 6 &&
           "True16Modifiers: source count must be <= 6 for uint16_t 2-bit encoding");

    stinkyInst->addModifier<stinkytofu::True16Modifiers>(
        stinkytofu::True16Modifiers(dst0, dstHi, srcSels));
}

/// The GLOBALStoreInstruction subclasses whose rocisa GLOBALModifiers are translated:
/// the SADDR returning atomics and global_store_b32/b64/b128, not the
/// global_store_async_from_lds_* family.
const rocisa::GLOBALStoreInstruction* globalStoreWithModifiers(const rocisa::Instruction* inst) {
    if (dynamic_cast<const rocisa::GLOBALAtomicSaddrInstruction*>(inst) ||
        dynamic_cast<const rocisa::GlobalStoreB32*>(inst) ||
        dynamic_cast<const rocisa::GlobalStoreB64*>(inst) ||
        dynamic_cast<const rocisa::GlobalStoreB128*>(inst)) {
        return static_cast<const rocisa::GLOBALStoreInstruction*>(inst);
    }
    return nullptr;
}

/// Add modifiers to StinkyInstruction (DS, FLAT, MUBUF, SMEM, WaitCnt, DelayAlu)
void addModifiersToInstruction(StinkyInstruction* stinkyInst, const rocisa::Instruction* inst,
                               const std::map<std::string, int>& asmCaps) {
#define TRY_ADD_MOD(RocisaInstType, modField, StinkyModType, converter)                 \
    if (auto typed = dynamic_cast<const RocisaInstType*>(inst)) {                       \
        if (typed->modField.has_value()) {                                              \
            stinkyInst->addModifier<StinkyModType>(converter(typed->modField.value())); \
        }                                                                               \
    }

#define HANDLE_INST_TYPE(RocisaInstType, handlerCall)                 \
    if (auto typedInst = dynamic_cast<const RocisaInstType*>(inst)) { \
        handlerCall;                                                  \
    }

    // clang-format off
        // Chain all memory instruction types (mutually exclusive)
        TRY_ADD_MOD(DSLoadInstruction, ds, stinkytofu::DSModifiers, convertDSModifiers)
        else TRY_ADD_MOD(DSStoreInstruction, ds, stinkytofu::DSModifiers, convertDSModifiers)
        else TRY_ADD_MOD(FLATReadInstruction, flat, stinkytofu::FLATModifiers,
            [&](const auto& mod) { return convertFLATModifiers(mod, asmCaps); })
        else TRY_ADD_MOD(FLATStoreInstruction, flat, stinkytofu::FLATModifiers,
            [&](const auto& mod) { return convertFLATModifiers(mod, asmCaps); })
        else TRY_ADD_MOD(GLOBALLoadInstruction, modifier, stinkytofu::GLOBALModifiers,
            [&](const auto& mod) { return convertGLOBALModifiers(mod, asmCaps); })
        else TRY_ADD_MOD(rocisa::TensorLoadToLds, tensor, stinkytofu::TENSORModifiers, convertTENSORModifiers)
        else TRY_ADD_MOD(rocisa::TensorStoreFromLds, tensor, stinkytofu::TENSORModifiers, convertTENSORModifiers)
        else if (auto typed = dynamic_cast<const MUBUFReadInstruction*>(inst)) {
            stinkyInst->addModifier<stinkytofu::MUBUFModifiers>(
                buildMUBUFModifiersForBufferOp(typed->mubuf, typed->vaddr.get(), asmCaps));
        }
        else if (auto typed = dynamic_cast<const MUBUFStoreInstruction*>(inst)) {
            stinkyInst->addModifier<stinkytofu::MUBUFModifiers>(
                buildMUBUFModifiersForBufferOp(typed->mubuf, typed->vaddr.get(), asmCaps));
        }
        else if (auto typed = globalStoreWithModifiers(inst)) {
            if (typed->modifier.has_value()) {
                stinkyInst->addModifier<stinkytofu::GLOBALModifiers>(
                    convertGLOBALModifiers(typed->modifier.value(), asmCaps));
            }
        }
        else TRY_ADD_MOD(SMemLoadInstruction, smem, stinkytofu::SMEMModifiers,
            [&](const auto& mod) { return convertSMEMModifiers(mod, asmCaps); })
        else TRY_ADD_MOD(SMemStoreInstruction, smem, stinkytofu::SMEMModifiers,
            [&](const auto& mod) { return convertSMEMModifiers(mod, asmCaps); })
        else TRY_ADD_MOD(SMemAtomicDecInstruction, smem, stinkytofu::SMEMModifiers,
            [&](const auto& mod) { return convertSMEMModifiers(mod, asmCaps); })
        else
        {
            // No memory modifier matched
            TRY_ADD_MOD(CommonInstruction, vop3, stinkytofu::VOP3PModifiers, convertVOP3PModifiers)
            TRY_ADD_MOD(CommonInstruction, sdwa, stinkytofu::SDWAModifiers, convertSDWAModifiers)
            TRY_ADD_MOD(CommonInstruction, dpp, stinkytofu::DPPModifiers, convertDPPModifiers)

            // true16: 16-bit operands carry their half-word select as a .l/.h suffix
            // on the register. Attach generically; no-op when no operand is tagged,
            // so packed (v_pk_*) and 32-bit ops are unaffected.
            HANDLE_INST_TYPE(rocisa::CommonInstruction,
                             attachTrue16ModifiersFromOperands(stinkyInst, typedInst->dst,
                                                               typedInst->dst1, typedInst->srcs))

            // VOP/SOP instructions - these can overlap with CommonInstruction base class
            HANDLE_INST_TYPE(rocisa::MXMFMAInstruction, handleMXMFMAModifiers(stinkyInst, itemToString(inst)))
            else HANDLE_INST_TYPE(rocisa::MFMAInstruction, handleMFMAModifiers(stinkyInst, itemToString(inst)))
            else HANDLE_INST_TYPE(rocisa::SMFMAInstruction, handleSMFMAModifiers(stinkyInst, itemToString(inst)))

            // Control/Synchronization instructions, separate from VOP/SOP
            else HANDLE_INST_TYPE(rocisa::SDelayAlu,
                                stinkyInst->addModifier<SDelayAluData>(convertSDelayAluData(typedInst)))
            else HANDLE_INST_TYPE(rocisa::SWaitCnt, handleSWaitCntModifiers(stinkyInst, typedInst, asmCaps))
            else HANDLE_INST_TYPE(rocisa::_SWaitDscnt, handleSWaitDscntModifiers(stinkyInst, typedInst, asmCaps))
            else HANDLE_INST_TYPE(rocisa::_SWaitLoadcnt, handleSWaitLoadcntModifiers(stinkyInst, typedInst, asmCaps))

            // global_wb / global_inv: device-scope memory fences with no
            // register operands. The only encoded modifier is the cache
            // scope, which we attach as a dedicated CacheScopeModifiers so
            // MUBUFModifiers can evolve independently without affecting
            // fence emission.
            else HANDLE_INST_TYPE(rocisa::GlobalWb,
                                stinkyInst->addModifier<stinkytofu::CacheScopeModifiers>(
                                    stinkytofu::CacheScopeModifiers(
                                        convertMUBUFScope(typedInst->scope))))
            else HANDLE_INST_TYPE(rocisa::GlobalInv,
                                stinkyInst->addModifier<stinkytofu::CacheScopeModifiers>(
                                    stinkytofu::CacheScopeModifiers(
                                        convertMUBUFScope(typedInst->scope))))

            // global_prefetch_b8 (gl2-prefetch): temporal hint + cache scope.
            else HANDLE_INST_TYPE(rocisa::GlobalPrefetchB8,
                                handleGlobalPrefetchModifier(stinkyInst, typedInst))
        }
    // clang-format on

#undef TRY_ADD_MOD
#undef HANDLE_INST_TYPE

    // Always add comment if present
    if (!inst->comment.empty()) {
        stinkyInst->addModifier<CommentData>(CommentData{inst->comment});
    }
}

// Transitional (logical-IR migration): set while a LogicalLeaf is built eagerly
// at emission time (see DeferLeafVgprSymbolicGuard). A leaf's symbolic VGPR
// operand has no final index yet --- the `.set` that binds its name is replayed
// positionally only during the later lowering walk, so resolving it here (via
// RegName::getTotalIdx() -> rocisa's per-thread vgprIdx map) would bake a stale
// base. Instead we emit the all-ones placeholder (rocisa regIdx == -1) and keep
// the symbolic name, letting resolveSymbolicOperands(resolveUnresolvedSentinel=
// true) in LowerLogicalModulePipeline fill in the stream-correct index --- the
// same path named SGPR leaf operands already take. Drop once LogicalIR owns
// symbolic registers resolved only at final lowering.
static thread_local bool g_deferLeafVgprSymbolic = false;

struct DeferLeafVgprSymbolicGuard {
    bool prev;
    DeferLeafVgprSymbolicGuard() : prev(g_deferLeafVgprSymbolic) {
        g_deferLeafVgprSymbolic = true;
    }
    ~DeferLeafVgprSymbolicGuard() {
        g_deferLeafVgprSymbolic = prev;
    }
};

/// Convert a rocisa::Container to StinkyRegister
///
/// This function takes a rocisa::Container pointer and converts it to a
/// StinkyRegister. It handles RegisterContainer types by extracting the
/// register type, index, and number of registers.
///
/// \param container Pointer to rocisa::Container to convert
/// \param hasVgprMsb Whether VGPR MSB is supported (affects register offset for VGPRs > 255)
/// \return StinkyRegister representing the container, or invalid register if conversion fails
StinkyRegister toStinkyRegister(const rocisa::Container* container, bool hasVgprMsb,
                                GfxArchID arch) {
    // gfx1250 logical-IR migration (Phase 4, HolderToGpr port): a deferred
    // index-Holder (resolveBase >= 0, holderType == 0) carries its activation temp
    // base on the operand; the base + idx add is done HERE in the converter
    // (lowering front) instead of Python assignGpr/HolderToGpr. The result is the
    // same numeric register, so byte-identical with the native path that resolves
    // via getCopiedRC. HolderContainer IS a RegisterContainer, so this must run
    // before the RegisterContainer branch below (which would misread holderIdx as
    // the physical index). On the native path holders are already plain
    // RegisterContainers here (getCopiedRC), so this branch only fires on the
    // activation logicalize path.
    if (const rocisa::HolderContainer* holder =
            dynamic_cast<const rocisa::HolderContainer*>(container)) {
        if (const auto physicalIdx = holder->getDeferredPhysicalIdx()) {
            RegType regType = stringToRegType(holder->regType);
            StinkyRegister reg{regType, static_cast<uint32_t>(*physicalIdx),
                               static_cast<uint16_t>(holder->regNum)};
            reg.reg.isMinus = holder->isMinus ? 1 : 0;
            reg.reg.isAbs = holder->isAbs ? 1 : 0;
            return reg;
        }
        // resolveBase unset / name-based holder: fall through to the
        // RegisterContainer branch (named holders resolve via their symbolic name).
    }

    if (const rocisa::RegisterContainer* regCont =
            dynamic_cast<const rocisa::RegisterContainer*>(container)) {
        // isOff=true signals the MUBUF "off" keyword (no address register).
        // rocisa emits "off" for this case; produce a literal string so the
        // emitter writes "off" instead of treating it as a named VGPR.
        if (regCont->isOff) {
            return StinkyRegister("off");
        }

        RegType regType = stringToRegType(regCont->regType);

        int physicalIdx = regCont->regIdx;
        if (regCont->regName && regType == RegType::V) {
            // Inside eager leaf construction, leave the all-ones placeholder (-1)
            // instead of resolving now: the binding `.set` is replayed positionally
            // only during the later lowering walk, so resolveSymbolicOperands fixes
            // this in stream order (see g_deferLeafVgprSymbolic). The symbolic name
            // is still recorded below, which is what the resolver keys on.
            physicalIdx = g_deferLeafVgprSymbolic ? -1 : regCont->regName->getTotalIdx();
        }

        StinkyRegister reg{regType, static_cast<uint32_t>(physicalIdx),
                           static_cast<uint16_t>(regCont->regNum)};

        reg.reg.isMinus = regCont->isMinus ? 1 : 0;
        reg.reg.isAbs = regCont->isAbs ? 1 : 0;

        // No bank bias in reg.offset here: it is derived from the index, which
        // allocation rewrites. InsertVgprMsbPass derives it from the final index.

        // Capture symbolic register name if available
        // In rocisa, the symbolic name includes the type prefix and all offsets
        // (e.g., "vgprLocalWriteAddrA+0" or "vgprValuA_X0_I0+4")
        if (regCont->regName.has_value()) {
            // regName->toString() includes the base name and all offsets
            std::string fullName = regCont->getCompleteRegNameWithType();
            reg.setSymbolicName(fullName);
        }

        return reg;
    }
    if (const rocisa::VCC* vccCont = dynamic_cast<const rocisa::VCC*>(container)) {
        RegType regType = stringToRegType(vccCont->toString());
        return StinkyRegister(regType, 0, 1);
    }
    if (const rocisa::EXEC* execCont = dynamic_cast<const rocisa::EXEC*>(container)) {
        RegType regType = stringToRegType(execCont->toString());
        return StinkyRegister(regType, 0, 1);
    }
    if (const rocisa::HWRegContainer* hwregContainer =
            dynamic_cast<const rocisa::HWRegContainer*>(container)) {
        uint16_t id = HwReg::parseId(arch, hwregContainer->reg).value_or(0);
        uint16_t offset =
            hwregContainer->value.size() > 0 ? static_cast<uint16_t>(hwregContainer->value[0]) : 0;
        uint16_t size =
            hwregContainer->value.size() > 1 ? static_cast<uint16_t>(hwregContainer->value[1]) : 32;
        return StinkyRegister::Hwreg(id, offset, size);
    }
    return StinkyRegister{};
}

/// Convert a rocisa::InstructionInput to StinkyRegister
///
/// This overload handles InstructionInput variants which can contain:
/// - shared_ptr<Container> (converted via RegisterContainer)
/// - int literals
/// - double literals
/// - string literals
///
/// \param input The InstructionInput variant to convert
/// \param hasVgprMsb Whether VGPR MSB is supported
/// \return StinkyRegister representing the input value
StinkyRegister toStinkyRegister(const InstructionInput& input, bool hasVgprMsb, GfxArchID arch) {
    if (auto pptr = std::get_if<std::shared_ptr<rocisa::Container>>(&input)) {
        return toStinkyRegister(pptr->get(), hasVgprMsb, arch);
    } else if (const int* literalInt = std::get_if<int>(&input)) {
        return StinkyRegister(*literalInt);
    } else if (const double* literalDouble = std::get_if<double>(&input)) {
        return StinkyRegister(*literalDouble);
    } else if (const std::string* literalString = std::get_if<std::string>(&input)) {
        // Try to convert numeric strings to integers
        if (!literalString->empty()) {
            size_t start = 0;

            // Check for optional leading minus sign
            if ((*literalString)[0] == '-') {
                start = 1;
                if (literalString->length() == 1) {
                    return StinkyRegister(*literalString);
                }
            }

            // Check if all remaining characters are digits
            for (size_t i = start; i < literalString->length(); ++i)
                if (!std::isdigit(static_cast<unsigned char>((*literalString)[i])))
                    return StinkyRegister(*literalString);

            int value = std::atoi(literalString->c_str());
            return StinkyRegister(value);
        }
        return StinkyRegister(*literalString);
    }

    return StinkyRegister{};
}

/// Convert rocisa::SignatureValueKind to stinkytofu::SignatureValueKind
stinkytofu::SignatureValueKind convertSignatureValueKind(rocisa::SignatureValueKind kind) {
    switch (kind) {
        case rocisa::SignatureValueKind::SIG_GLOBALBUFFER:
            return stinkytofu::SignatureValueKind::SIG_GLOBALBUFFER;
        case rocisa::SignatureValueKind::SIG_VALUE:
            return stinkytofu::SignatureValueKind::SIG_VALUE;
        default:
            return stinkytofu::SignatureValueKind::SIG_VALUE;
    }
}

/// Convert rocisa::SignatureBase to stinkytofu::SignatureBase
std::shared_ptr<stinkytofu::SignatureBase> toStinkySignature(const rocisa::SignatureBase& rocisaSig,
                                                             const std::array<int, 3>& isaVersion,
                                                             int wavefrontSize) {
    // Extract kernel descriptor info
    const auto& kd = rocisaSig.kernelDescriptor;

    // Extract code metadata info
    const auto& cm = rocisaSig.codeMeta;

    // Use wavefrontSize passed from Python (kernel["WavefrontSize"])

    // Create stinkytofu signature
    auto stinkySig = std::make_shared<stinkytofu::SignatureBase>(
        rocisaSig.name, isaVersion, cm.kernArgsVersion, cm.codeObjectVersion, kd.groupSegSize,
        kd.sgprWorkGroup, kd.vgprWorkItem, cm.flatWgSize, wavefrontSize, kd.originalTotalVgprs,
        kd.totalAgprs, kd.totalSgprs, kd.numSgprPreload);

    // Convert arguments
    for (const auto& arg : cm.argList) {
        stinkySig->addArg(arg.name, convertSignatureValueKind(arg.valueKind), arg.valueType,
                          arg.addrSpaceQual);
    }

    // Note: Optimization config (ThreadTile, WaveGroup, VectorWidth, etc.) is now passed
    // directly from Python via toStinkyTofuModule's parameters and set via setOptimizationConfig()

    return stinkySig;
}

/**
 * @brief Visitor function type for processing each item in the rocisa::Module
 * @param item The current item being processed
 * @param moduleNames The hierarchical module names of the current item
 */
using ItemVisitor =
    std::function<void(rocisa::Item*, const std::vector<const std::string*>& moduleNames)>;
enum class ModuleSubtreeAction { Recurse, SkipSubtree };
using ModuleEnter = std::function<ModuleSubtreeAction(
    const rocisa::Module&, const std::vector<const std::string*>& moduleNames)>;
using ModuleLeave =
    std::function<void(const rocisa::Module&, const std::vector<const std::string*>& moduleNames)>;

/**
 * @brief traversal rocisa::Module with DFS path and process each item
 * @param module The rocisa::Module to traverse
 * @param parentModuleNames The hierarchical module names of the parent items
 * @param visitor The visitor to process each item
 */
void traverseModule(const rocisa::Module& module,
                    const std::vector<const std::string*>& parentModuleNames, ItemVisitor visitor,
                    ModuleEnter onEnter = nullptr, ModuleLeave onLeave = nullptr) {
    std::vector<const std::string*> moduleNames(parentModuleNames);
    moduleNames.push_back(&module.name);
    for (auto& item : module.itemList) {
        if (const auto subModule = dynamic_cast<const rocisa::Module*>(item.get())) {
            ModuleSubtreeAction action = ModuleSubtreeAction::Recurse;
            if (onEnter) {
                action = onEnter(*subModule, moduleNames);
            }
            if (action != ModuleSubtreeAction::SkipSubtree) {
                traverseModule(*subModule, moduleNames, visitor, onEnter, onLeave);
                if (onLeave) onLeave(*subModule, moduleNames);
            }
        } else {
            visitor(item.get(), moduleNames);
        }
    }
}

// rocisa native tree -> logical IR -> lowerLogicalModuleToAsm (composite expansion
// + ToStinkyAsmPass). import rocisa is unchanged; this only replaces the direct
// rocisa -> asm visitor behind ModuleOptions::LowerViaLogicalIR.
std::string rocisaClassName(const rocisa::Instruction& inst) {
#ifndef _WIN32
    // Itanium C++ ABI demangling (libstdc++ / libc++abi on Linux); MSVC ABI has
    // no equivalent of cxxabi.h, and typeid(...).name() under MSVC is already
    // human-readable, so no demangling is needed there.
    int status = 0;
    std::unique_ptr<char, decltype(&std::free)> demangled(
        abi::__cxa_demangle(typeid(inst).name(), nullptr, nullptr, &status), &std::free);
    std::string full = (status == 0 && demangled) ? demangled.get() : typeid(inst).name();
#else
    std::string full = typeid(inst).name();
#endif
    const auto pos = full.rfind("::");
    return pos == std::string::npos ? full : full.substr(pos + 2);
}

int asmCap(const std::map<std::string, int>& caps, const char* key) {
    const auto it = caps.find(key);
    return it == caps.end() ? 0 : it->second;
}

void setTrue16FromCommon(LogicalInstruction* logical, const rocisa::CommonInstruction* common) {
    using StHalf = stinkytofu::HighBitSel;
    auto regHalf = [](const rocisa::Container* cont) -> StHalf {
        auto* reg = dynamic_cast<const rocisa::RegisterContainer*>(cont);
        if (reg && reg->halfSelect.has_value()) {
            return static_cast<StHalf>(static_cast<int>(*reg->halfSelect));
        }
        return StHalf::NONE;
    };
    auto inputHalf = [&](const InstructionInput& in) -> StHalf {
        if (auto pptr = std::get_if<std::shared_ptr<rocisa::Container>>(&in)) {
            return regHalf(pptr->get());
        }
        return StHalf::NONE;
    };
    StHalf dst0 = regHalf(common->dst.get());
    StHalf dstHi = regHalf(common->dst1.get());
    std::vector<StHalf> srcSels;
    srcSels.reserve(common->srcs.size());
    for (const auto& src : common->srcs) srcSels.push_back(inputHalf(src));
    bool any = dst0 != StHalf::NONE || dstHi != StHalf::NONE;
    for (auto sel : srcSels) any = any || sel != StHalf::NONE;
    if (!any) return;
    logical->true16 = True16Modifiers(dst0, dstHi, srcSels);
}

// gfx1250 logical-IR migration (W1): the *un-gated* per-matrix input formats for a
// f8f6f4-family WMMA, keyed on the fine-grained rocisa InstType. This is the neutral
// "decode the two operand element types" step: it carries no arch gating, so
// ToStinkyAsmPass can apply the gate (which rocisa mfma.hpp bakes into getArgStr /
// wmmaInputPermuteStr via fp8Fmt / variant checks) in lowering from the forwarded
// asmCaps + variant + toggle. Non f8f6f4-family types leave both empty (the data
// default), so lowering emits no matrix_*_fmt for them -- matching the pre-migration
// behaviour, where parsing the printed instruction simply found nothing. Pairs mirror
// mfma.hpp's HasWMMA_f8f6f4 switch; the case set is shared by the MFMA (S1) and MXMFMA
// (S2) branches, whose rocisa switches are identical.
void rawMatrixFmtsFromInstType(rocisa::InstType t, std::string& fmtA, std::string& fmtB) {
    using IT = rocisa::InstType;
    auto set = [&](const char* a, const char* b) {
        fmtA = a;
        fmtB = b;
    };
    switch (t) {
        case IT::INST_F8:
            set("MATRIX_FMT_FP8", "MATRIX_FMT_FP8");
            break;
        case IT::INST_BF8:
            set("MATRIX_FMT_BF8", "MATRIX_FMT_BF8");
            break;
        case IT::INST_F8_BF8:
            set("MATRIX_FMT_FP8", "MATRIX_FMT_BF8");
            break;
        case IT::INST_BF8_F8:
            set("MATRIX_FMT_BF8", "MATRIX_FMT_FP8");
            break;
        case IT::INST_F6:
            set("MATRIX_FMT_FP6", "MATRIX_FMT_FP6");
            break;
        case IT::INST_BF6:
            set("MATRIX_FMT_BF6", "MATRIX_FMT_BF6");
            break;
        case IT::INST_F6_B6:
            set("MATRIX_FMT_FP6", "MATRIX_FMT_BF6");
            break;
        case IT::INST_B6_F6:
            set("MATRIX_FMT_BF6", "MATRIX_FMT_FP6");
            break;
        case IT::INST_F4:
            set("MATRIX_FMT_FP4", "MATRIX_FMT_FP4");
            break;
        case IT::INST_F8_F4:
            set("MATRIX_FMT_FP8", "MATRIX_FMT_FP4");
            break;
        case IT::INST_F4_F8:
            set("MATRIX_FMT_FP4", "MATRIX_FMT_FP8");
            break;
        case IT::INST_F6_F4:
            set("MATRIX_FMT_FP6", "MATRIX_FMT_FP4");
            break;
        case IT::INST_F4_F6:
            set("MATRIX_FMT_FP4", "MATRIX_FMT_FP6");
            break;
        case IT::INST_F8_F6:
            set("MATRIX_FMT_FP8", "MATRIX_FMT_FP6");
            break;
        case IT::INST_F6_F8:
            set("MATRIX_FMT_FP6", "MATRIX_FMT_FP8");
            break;
        case IT::INST_F8_B6:
            set("MATRIX_FMT_FP8", "MATRIX_FMT_BF6");
            break;
        case IT::INST_B6_F8:
            set("MATRIX_FMT_BF6", "MATRIX_FMT_FP8");
            break;
        case IT::INST_B8_F4:
            set("MATRIX_FMT_BF8", "MATRIX_FMT_FP4");
            break;
        case IT::INST_F4_B8:
            set("MATRIX_FMT_FP4", "MATRIX_FMT_BF8");
            break;
        case IT::INST_B6_F4:
            set("MATRIX_FMT_BF6", "MATRIX_FMT_FP4");
            break;
        case IT::INST_F4_B6:
            set("MATRIX_FMT_FP4", "MATRIX_FMT_BF6");
            break;
        case IT::INST_B8_F6:
            set("MATRIX_FMT_BF8", "MATRIX_FMT_FP6");
            break;
        case IT::INST_F6_B8:
            set("MATRIX_FMT_FP6", "MATRIX_FMT_BF8");
            break;
        case IT::INST_B8_B6:
            set("MATRIX_FMT_BF8", "MATRIX_FMT_BF6");
            break;
        case IT::INST_B6_B8:
            set("MATRIX_FMT_BF6", "MATRIX_FMT_BF8");
            break;
        default:
            fmtA.clear();
            fmtB.clear();
            break;
    }
}

void fillLogicalOperands(LogicalInstruction* logical, const rocisa::Instruction* inst,
                         const std::map<std::string, int>& asmCaps, bool hasVgprMsb,
                         GfxArchID archId) {
    if (dynamic_cast<const rocisa::SDelayAlu*>(inst) ||
        dynamic_cast<const rocisa::SWaitCnt*>(inst) ||
        dynamic_cast<const rocisa::_SWaitCnt*>(inst) ||
        dynamic_cast<const rocisa::_SWaitLoadcnt*>(inst) ||
        dynamic_cast<const rocisa::_SWaitDscnt*>(inst) ||
        dynamic_cast<const rocisa::_SWaitKMcnt*>(inst) ||
        dynamic_cast<const rocisa::_SWaitCntVscnt*>(inst) ||
        dynamic_cast<const rocisa::_SWaitStorecnt*>(inst) ||
        dynamic_cast<const rocisa::SBarrier*>(inst) ||
        dynamic_cast<const rocisa::SWaitAlu*>(inst)) {
        return;
    }

    if (const auto* mfma = dynamic_cast<const rocisa::MFMAInstruction*>(inst)) {
        if (mfma->acc) {
            StinkyRegister dst = toStinkyRegister(mfma->acc.get(), hasVgprMsb, archId);
            if (dst.isValid()) logical->dests.push_back(dst);
        }
        if (mfma->a) {
            StinkyRegister src = toStinkyRegister(mfma->a.get(), hasVgprMsb, archId);
            if (src.isValid()) logical->srcs.push_back(src);
        }
        if (mfma->b) {
            StinkyRegister src = toStinkyRegister(mfma->b.get(), hasVgprMsb, archId);
            if (src.isValid()) logical->srcs.push_back(src);
        }
        StinkyRegister acc2 = mfma->acc2.has_value()
                                  ? toStinkyRegister(*mfma->acc2, hasVgprMsb, archId)
                                  : StinkyRegister(mfma->acc2_imm);
        if (acc2.isValid()) logical->srcs.push_back(acc2);
        return;
    }

    for (const InstructionInput& dst : inst->getDstParams()) {
        StinkyRegister reg = toStinkyRegister(dst, hasVgprMsb, archId);
        if (reg.isValid()) logical->dests.push_back(reg);
    }

    std::vector<InstructionInput> srcParams = inst->getSrcParams();
    if (dynamic_cast<const rocisa::BufferAtomicAddF32*>(inst) ||
        dynamic_cast<const rocisa::BufferAtomicCmpswapB32*>(inst) ||
        dynamic_cast<const rocisa::BufferAtomicCmpswapB64*>(inst)) {
        if (!srcParams.empty()) srcParams.erase(srcParams.begin());
    }
    if (typeid(*inst) == typeid(rocisa::VLShiftLeftAddU32) && asmCap(asmCaps, "HasAddLshl")) {
        if (srcParams.size() >= 3) std::swap(srcParams[1], srcParams[2]);
    }
    for (const InstructionInput& src : srcParams) {
        StinkyRegister reg = toStinkyRegister(src, hasVgprMsb, archId);
        if (reg.isValid()) logical->srcs.push_back(reg);
    }
}

void applyLogicalPayload(LogicalInstruction* logical, const rocisa::Instruction* inst,
                         const std::map<std::string, int>& asmCaps) {
    if (const auto* mfma = dynamic_cast<const rocisa::MFMAInstruction*>(inst)) {
        const int m = mfma->variant.size() > 0 ? mfma->variant[0] : 0;
        const int n = mfma->variant.size() > 1 ? mfma->variant[1] : 0;
        const int k = mfma->variant.size() > 2 ? mfma->variant[2] : 0;
        const int blocks = mfma->variant.size() > 3 ? mfma->variant[3] : 1;
        // gfx1250 logical-IR migration (W1): carry only the neutral, un-gated
        // per-matrix input formats. The arch-dependent verdicts -- scaled
        // (forceScaledWMMA), the trailing scale operands, neg_lo width, and whether
        // the matrix_*_fmt modifier is emitted at all -- are no longer baked in
        // here; ToStinkyAsmPass re-derives them from the forwarded asmCaps + variant
        // + the gfx1250-strict toggle. So scaled/scaleOperands/negSrcs are left at
        // their defaults (lowering ignores the stored values), and fmtA/fmtB hold the
        // raw operand formats rather than rocisa's already-gated matrix_*_fmt text.
        std::string fmtA;
        std::string fmtB;
        rawMatrixFmtsFromInstType(mfma->instType, fmtA, fmtB);
        // Throws on a negAcc request rocisa does not print (with neg, or on a form other than a
        // WMMA with an f16, bf16 or f32 accumulator), as printing the instruction does -- the
        // validation the dropped toString() call used to trigger. The negAcc verdict itself is
        // forwarded raw (mfma->negAcc) and re-derived in lowering by mfmaNegAccError.
        mfma->checkNegate();
        logical->setSpecialData(
            new MFMAData(mfma->typeConvert(mfma->instType), mfma->typeConvert(mfma->accType), m, n,
                         k, blocks, mfma->mfma1k, mfma->neg, mfma->reuseA, mfma->reuseB, fmtA, fmtB,
                         /*scaled=*/false, /*scaleOperands=*/false, /*negSrcs=*/0, mfma->negAcc));
    } else if (const auto* mxmfma = dynamic_cast<const rocisa::MXMFMAInstruction*>(inst)) {
        const int m = mxmfma->variant.size() > 0 ? mxmfma->variant[0] : 0;
        const int n = mxmfma->variant.size() > 1 ? mxmfma->variant[1] : 0;
        const int k = mxmfma->variant.size() > 2 ? mxmfma->variant[2] : 0;
        // gfx1250 logical-IR migration (W1 S2): carry only the neutral, un-gated
        // per-matrix input formats, decoded from the fine InstType -- mirroring what
        // W1 S1 did for the MFMA branch. rocisa MXMFMAInstruction::wmmaInputPermuteStr
        // bakes the emit gate into the printed text (variant[2]>64 for the
        // fp8/bf8/f6/mixed pairs, variant[0]/[1]<32 for pure f4); ToStinkyAsmPass now
        // re-applies that gate in lowering (emitMxMatrixFmt) from these raw formats +
        // m/n/k, so we no longer parse the already-gated matrix_*_fmt text out of
        // toString().
        std::string fmtA;
        std::string fmtB;
        rawMatrixFmtsFromInstType(mxmfma->instType, fmtA, fmtB);
        // rocisa MXMFMAInstruction maps the per-matrix MX scale datatype to
        // matrix_{a,b}_scale_fmt: INST_F8 -> E4M3 (2), INST_E5M3 -> E5M3 (1),
        // anything else -> no modifier. ToStinkyAsmPass re-derives the enum from
        // these strings (scaleFmtFromStr), so emit the tokens it recognizes.
        auto scaleTypeStr = [](rocisa::InstType t) -> std::string {
            if (t == rocisa::InstType::INST_F8) return "fp8";
            if (t == rocisa::InstType::INST_E5M3) return "e5m3";
            return "";
        };
        auto* mxData = new MXMFMAData(
            mxmfma->typeConvert(), "f32", scaleTypeStr(mxmfma->mxScaleAType),
            scaleTypeStr(mxmfma->mxScaleBType), m, n, k, mxmfma->block, mxmfma->reuseA,
            mxmfma->reuseB, fmtA, fmtB, mxmfma->mxScaleASel, mxmfma->mxScaleBSel);
        mxData->negAcc = mxmfma->negAcc;
        logical->setSpecialData(mxData);
    } else if (const auto* smfma = dynamic_cast<const rocisa::SMFMAInstruction*>(inst)) {
        const int m = smfma->variant.size() > 0 ? smfma->variant[0] : 0;
        const int n = smfma->variant.size() > 1 ? smfma->variant[1] : 0;
        const int k = smfma->variant.size() > 2 ? smfma->variant[2] : 0;
        const int blocks = smfma->variant.size() > 3 ? smfma->variant[3] : 1;
        logical->setSpecialData(new SMFMAData(smfma->typeConvert(smfma->instType),
                                              smfma->typeConvert(smfma->accType), m, n, k, blocks,
                                              smfma->mfma1k, smfma->neg));
    } else if (const auto* barrier = dynamic_cast<const rocisa::SBarrier*>(inst)) {
        logical->setSpecialData(new SBarrierLogicalData(barrier->getSeparate(), barrier->getWait(),
                                                        barrier->getClusterBarrier(),
                                                        barrier->getTensorcnt()));
    } else if (const auto* waitAlu = dynamic_cast<const rocisa::SWaitAlu*>(inst)) {
        logical->setSpecialData(new SWaitAluLogicalData(
            waitAlu->getVaVdst(), waitAlu->getVaSdst(), waitAlu->getVaSsrc(), waitAlu->getHoldCnt(),
            waitAlu->getVmVsrc(), waitAlu->getVaVcc(), waitAlu->getSaSdst()));
    } else if (const auto* delay = dynamic_cast<const rocisa::SDelayAlu*>(inst)) {
        logical->sdelayalu = convertSDelayAluData(delay);
    } else if (const auto* setpc = dynamic_cast<const rocisa::SSetPCB64*>(inst)) {
        if (!setpc->longBranchLabel.empty()) logical->longBranchLabel = setpc->longBranchLabel;
    } else if (const auto* swappc = dynamic_cast<const rocisa::SSwapPCB64*>(inst)) {
        // s_swappc_b64 carries its possible callee entry labels. Path 1 attaches
        // these as CallTargetData in legalizeInstruction; carry them through logical
        // IR so ToStinkyAsmPass can reattach the same modifier. Calls have no label
        // operand fallback (getCallTargets reads only CallTargetData), so this is
        // mandatory for the asm IR to match path 1.
        if (!swappc->calleeFuncs.empty()) logical->callTargets = swappc->calleeFuncs;
    }

    std::array<int, 7> counts{-1, -1, -1, -1, -1, -1, -1};
    if (asmCaps.count("MaxLgkmcnt")) counts[5] = asmCaps.at("MaxLgkmcnt");
    if (asmCaps.count("MaxVmcnt")) counts[6] = asmCaps.at("MaxVmcnt");
    bool hasWait = false;
    if (const auto* wait = dynamic_cast<const rocisa::SWaitCnt*>(inst)) {
        counts[0] = wait->vlcnt;
        counts[1] = wait->vscnt;
        counts[3] = wait->dscnt;
        counts[4] = wait->kmcnt;
        // Native dedup sees SWaitCnt after setupInstructions(). Eager leaves
        // still carry the composite, so use the same counter capability here.
        logical->splitCounterWait = !asmCap(asmCaps, "SeparateVscnt") &&
                                    asmCap(asmCaps, "SeparateVMcnt") &&
                                    asmCap(asmCaps, "SeparateLGKMcnt");
        hasWait = true;
    } else if (const auto* wait = dynamic_cast<const rocisa::_SWaitCnt*>(inst)) {
        counts[2] = wait->getLgkmcnt();
        counts[0] = wait->getVmcnt();
        hasWait = true;
    } else if (const auto* wait = dynamic_cast<const rocisa::_SWaitLoadcnt*>(inst)) {
        const int cap = asmCap(asmCaps, "MaxLoadcnt");
        counts[0] = cap > 0 ? std::min(wait->getLoadcnt(), cap) : wait->getLoadcnt();
        logical->splitCounterWait = true;
        hasWait = true;
    } else if (const auto* wait = dynamic_cast<const rocisa::_SWaitDscnt*>(inst)) {
        const int cap = asmCap(asmCaps, "MaxDscnt");
        counts[3] = cap > 0 ? std::min(wait->getDscnt(), cap) : wait->getDscnt();
        logical->splitCounterWait = true;
        hasWait = true;
    } else if (const auto* wait = dynamic_cast<const rocisa::_SWaitKMcnt*>(inst)) {
        counts[4] = wait->getKmcnt();
        logical->splitCounterWait = true;
        hasWait = true;
    } else if (const auto* wait = dynamic_cast<const rocisa::_SWaitCntVscnt*>(inst)) {
        counts[1] = wait->getVscnt();
        hasWait = true;
    } else if (const auto* wait = dynamic_cast<const rocisa::_SWaitStorecnt*>(inst)) {
        // gfx12 legalizeWaitCnt emits s_wait_storecnt from the vscnt slot.
        counts[1] = wait->getStorecnt();
        logical->splitCounterWait = true;
        hasWait = true;
    }
    if (hasWait) logical->swaitcnt = counts;

    if (const auto* typed = dynamic_cast<const rocisa::DSLoadInstruction*>(inst)) {
        if (typed->ds) logical->ds = convertDSModifiers(*typed->ds);
    } else if (const auto* typed = dynamic_cast<const rocisa::DSStoreInstruction*>(inst)) {
        if (typed->ds) logical->ds = convertDSModifiers(*typed->ds);
    } else if (const auto* typed = dynamic_cast<const rocisa::FLATReadInstruction*>(inst)) {
        if (typed->flat) logical->flat = convertFLATModifiers(*typed->flat, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::FLATStoreInstruction*>(inst)) {
        if (typed->flat) logical->flat = convertFLATModifiers(*typed->flat, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::GLOBALLoadInstruction*>(inst)) {
        if (typed->modifier) logical->global = convertGLOBALModifiers(*typed->modifier, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::TensorLoadToLds*>(inst)) {
        if (typed->tensor) logical->tensor = convertTENSORModifiers(*typed->tensor);
    } else if (const auto* typed = dynamic_cast<const rocisa::TensorStoreFromLds*>(inst)) {
        if (typed->tensor) logical->tensor = convertTENSORModifiers(*typed->tensor);
    } else if (const auto* typed = dynamic_cast<const rocisa::MUBUFReadInstruction*>(inst)) {
        logical->mubuf = buildMUBUFModifiersForBufferOp(typed->mubuf, typed->vaddr.get(), asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::MUBUFStoreInstruction*>(inst)) {
        logical->mubuf = buildMUBUFModifiersForBufferOp(typed->mubuf, typed->vaddr.get(), asmCaps);
    } else if (const auto* typed = globalStoreWithModifiers(inst)) {
        if (typed->modifier) logical->global = convertGLOBALModifiers(*typed->modifier, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::SMemLoadInstruction*>(inst)) {
        if (typed->smem) logical->smem = convertSMEMModifiers(*typed->smem, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::SMemStoreInstruction*>(inst)) {
        if (typed->smem) logical->smem = convertSMEMModifiers(*typed->smem, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::SMemAtomicDecInstruction*>(inst)) {
        if (typed->smem) logical->smem = convertSMEMModifiers(*typed->smem, asmCaps);
    } else if (const auto* typed = dynamic_cast<const rocisa::CommonInstruction*>(inst)) {
        if (typed->vop3) logical->vop3 = convertVOP3PModifiers(*typed->vop3);
        if (typed->sdwa) logical->sdwa = convertSDWAModifiers(*typed->sdwa);
        if (typed->dpp) logical->dpp = convertDPPModifiers(*typed->dpp);
        setTrue16FromCommon(logical, typed);
    } else if (const auto* typed = dynamic_cast<const rocisa::GlobalWb*>(inst)) {
        logical->cacheScope = CacheScopeModifiers(convertMUBUFScope(typed->scope));
    } else if (const auto* typed = dynamic_cast<const rocisa::GlobalInv*>(inst)) {
        logical->cacheScope = CacheScopeModifiers(convertMUBUFScope(typed->scope));
    } else if (const auto* typed = dynamic_cast<const rocisa::GlobalPrefetchB8*>(inst)) {
        if (const auto& gm = typed->getModifier()) {
            logical->global = stinkytofu::GLOBALModifiers(gm->offset, convertTemporalHint(gm->th),
                                                          convertMUBUFScope(gm->scope));
        }
    }

    if (auto memToken = inst->getMemToken()) logical->memtoken = memToken->tokens;
    // The action has to survive the logical detour; the frame passes read it off the asm.
    if (auto girAction = inst->getGirActionData())
        logical->giraction = stinkytofu::girActionOf(*girAction);
}

logical::Opcode logicalOpcodeFor(const rocisa::Instruction& inst, const std::string& className) {
    if (dynamic_cast<const rocisa::MFMAInstruction*>(&inst)) return logical::MFMA;
    if (dynamic_cast<const rocisa::MXMFMAInstruction*>(&inst)) return logical::MXMFMA;
    if (dynamic_cast<const rocisa::SMFMAInstruction*>(&inst)) return logical::SMFMA;
    if (dynamic_cast<const rocisa::SWaitCnt*>(&inst) ||
        dynamic_cast<const rocisa::_SWaitCnt*>(&inst) ||
        dynamic_cast<const rocisa::_SWaitLoadcnt*>(&inst) ||
        dynamic_cast<const rocisa::_SWaitDscnt*>(&inst) ||
        dynamic_cast<const rocisa::_SWaitKMcnt*>(&inst) ||
        dynamic_cast<const rocisa::_SWaitCntVscnt*>(&inst) ||
        dynamic_cast<const rocisa::_SWaitStorecnt*>(&inst)) {
        return logical::SWaitCnt;
    }
    // The rocisa class is SSchedulingFence but the logical opcode dropped the
    // leading S (logical::SchedulingFence), so parseOpcode(className) cannot find
    // it by name. Map it explicitly, mirroring the MFMA / SWaitCnt cases above, so
    // the fence is carried into the logical IR and lowered by ToStinkyAsmPass
    // instead of throwing "no logical opcode for rocisa::SSchedulingFence".
    if (dynamic_cast<const rocisa::SSchedulingFence*>(&inst)) {
        return logical::SchedulingFence;
    }
    // Capability-neutral mixed-precision MAC: the writer emits one VMixMacF32
    // instead of hard-selecting VFmaMixF32/VMadMixF32 by asmCaps. It is the same
    // logical operation as v_fma_mix_f32, so it reuses that logical opcode; the
    // gfx1250 .def lowers it back to v_fma_mix_f32 (byte-identical), while the
    // rocisa str path (non-StinkyTofu archs) already resolved the mnemonic in the
    // VMixMacF32 ctor. Mirrors the SSchedulingFence class-name-mismatch mapping.
    if (dynamic_cast<const rocisa::VMixMacF32*>(&inst)) {
        return logical::VFmaMixF32;
    }
    return logical::parseOpcode(className.c_str());
}

std::shared_ptr<LogicalInstruction> createLogicalFromRocisa(
    const rocisa::Instruction& inst, const std::map<std::string, int>& asmCaps, bool hasVgprMsb,
    GfxArchID archId) {
    const std::string className = rocisaClassName(inst);
    const logical::Opcode opcode = logicalOpcodeFor(inst, className);
    if (opcode == logical::UNKNOWN) {
        throw std::runtime_error("no logical opcode for rocisa::" + className);
    }
    LogicalInstruction* logical = IRBase::createIR<LogicalInstruction>(opcode);
    logical->comment = inst.comment;
    // gfx1250 logical-IR (stage-2): carry the exp-coeff hex marker from Python so
    // LogicalPeepholePass::rewriteExpCoeffToHex converts the same exps ConvertCoeffToHex would.
    logical->hexExpCoeff = inst.hexExpCoeff;
    fillLogicalOperands(logical, &inst, asmCaps, hasVgprMsb, archId);
    applyLogicalPayload(logical, &inst, asmCaps);
    return makeLogicalInstructionShared(logical);
}

bool itemContainsPrefetchLoad(const rocisa::Item* item) {
    if (dynamic_cast<const rocisa::MUBUFReadInstruction*>(item) ||
        dynamic_cast<const rocisa::GLOBALLoadInstruction*>(item) ||
        dynamic_cast<const rocisa::FLATReadInstruction*>(item) ||
        dynamic_cast<const rocisa::TensorLoadToLds*>(item)) {
        return true;
    }
    // logical-IR migration: a prefetch load emitted as a LogicalLeaf (e.g. the
    // gfx1250 TDM tensor_load_to_lds) is not any rocisa load type, so the
    // dynamic_casts above miss it. This introspection decides pgrStart -> the
    // loopWithPrefetch group boundary that drives software-pipeline/prefetch
    // placement; missing the leaf shifts that boundary and diverges the asm.
    // Recognize the leaf by its logical opcode, mirroring the Python seam's
    // sched_is_tensor_load_to_lds. The gfx1250 TDM load is TensorLoadToLds; the
    // [C3] non-TDM path flips the MUBUF buffer_load opcodes below (kept in sync with
    // schedCategoryForOpcode's BufferLoad* -> GlobalRead cases and ir._MIGRATED).
    // NOTE: opcode, not is(InstFlag::IF_MUBUFLoad): createLogicalFromRocisa builds a
    // leaf's logical node via createIR<LogicalInstruction>(opcode), which does NOT
    // apply the tablegen per-opcode flag factory, so flags_ is empty on a converted
    // leaf and is(IF_MUBUFLoad) would always be false. getOpcode() is reliable (it is
    // what schedCategoryForOpcode / the makeLogicalLeaf oracle use). Extend further as
    // GLOBAL / FLAT reads are flipped to leaves.
    if (const auto* leaf = dynamic_cast<const rocisa::LogicalLeaf*>(item)) {
        namespace Logical = stinkytofu::logical;
        if (!leaf->logical()) return false;
        const auto op = leaf->logical()->getOpcode();
        return op == Logical::TensorLoadToLds || op == Logical::BufferLoadB32 ||
               op == Logical::BufferLoadB64 || op == Logical::BufferLoadB96 ||
               op == Logical::BufferLoadB128 || op == Logical::BufferLoadD16U8 ||
               op == Logical::BufferLoadD16HIU8 || op == Logical::BufferLoadD16B16 ||
               op == Logical::BufferLoadD16HIB16;
    }
    if (const auto* mod = dynamic_cast<const rocisa::Module*>(item)) {
        for (const auto& child : mod->itemList) {
            if (itemContainsPrefetchLoad(child.get())) return true;
        }
    }
    return false;
}

bool itemContainsNamedModule(const rocisa::Item* item, const std::string& name) {
    if (const auto* mod = dynamic_cast<const rocisa::Module*>(item)) {
        if (mod->name == name) return true;
        for (const auto& child : mod->itemList) {
            if (itemContainsNamedModule(child.get(), name)) return true;
        }
    }
    return false;
}

struct LogicalLowerCtx {
    const std::map<std::string, int>& asmCaps;
    bool hasVgprMsb;
    GfxArchID archId;
    // GirFrameContractImportPass aborts on a contract with no actions, so count them here too.
    int64_t* actionTags = nullptr;
};

void appendLogicalItem(PyLogicalModule& lm, const rocisa::Item* item, const LogicalLowerCtx& ctx,
                       bool noSgprDedup);

void appendLogicalModule(PyLogicalModule& lm, const rocisa::Module& module, bool root,
                         const LogicalLowerCtx& ctx) {
    int pgrStart = -1;
    int loopBody = -1;
    int epiStart = -1;
    int epiEnd = -1;
    if (root) {
        for (int i = 0; i < static_cast<int>(module.itemList.size()); ++i) {
            const rocisa::Item* item = module.itemList[i].get();
            if (pgrStart == -1 && itemContainsPrefetchLoad(item)) pgrStart = i;
            if (const auto* sub = dynamic_cast<const rocisa::Module*>(item)) {
                if (sub->name == "loopBody") loopBody = i;
            }
            if (itemContainsNamedModule(item, "GlobalWriteElements")) {
                if (epiStart == -1) epiStart = i;
                epiEnd = i;
            }
        }
    }
    const bool hasPgr = root && pgrStart != -1 && loopBody != -1 && pgrStart <= loopBody;
    const bool hasEpi = root && epiStart != -1 && epiEnd != -1 && epiStart <= epiEnd;

    for (int i = 0; i < static_cast<int>(module.itemList.size()); ++i) {
        if (hasEpi && i == epiStart) {
            lm.beginGroup("globalWriteEpilogue");
            lm.addTextBlock("");
        }
        if (hasPgr && i == pgrStart) lm.beginGroup("loopWithPrefetch");
        appendLogicalItem(lm, module.itemList[i].get(), ctx, module.isNoOpt());
        if (hasPgr && i == loopBody) lm.endGroup("loopWithPrefetch");
        if (hasEpi && i == epiEnd) {
            lm.addTextBlock("");
            lm.endGroup("globalWriteEpilogue");
        }
    }
}

void appendLogicalItem(PyLogicalModule& lm, const rocisa::Item* item, const LogicalLowerCtx& ctx,
                       bool noSgprDedup) {
    if (const auto* text = dynamic_cast<const rocisa::TextBlock*>(item)) {
        lm.addTextBlock(text->text);
        return;
    }
    if (const auto* label = dynamic_cast<const rocisa::Label*>(item)) {
        lm.addLabel(label->getLabelName(), static_cast<uint16_t>(label->alignment), label->comment);
        return;
    }
    if (const auto* valueSet = dynamic_cast<const rocisa::ValueSet*>(item)) {
        const std::string text = valueSet->toString();
        const auto pos = text.rfind(',');
        std::string value;
        if (pos != std::string::npos) {
            value = text.substr(pos + 1);
            const auto first = value.find_first_not_of(" \t\n\r");
            const auto last = value.find_last_not_of(" \t\n\r");
            if (first != std::string::npos) value = value.substr(first, last - first + 1);
        }
        lm.addSetDirective(valueSet->name, value);
        return;
    }
    if (const auto* valueIf = dynamic_cast<const rocisa::ValueIf*>(item)) {
        lm.addIfDirective(valueIf->value);
        return;
    }
    if (const auto* valueEndif = dynamic_cast<const rocisa::ValueEndif*>(item)) {
        lm.addEndifDirective(valueEndif->comment);
        return;
    }
    if (dynamic_cast<const rocisa::Macro*>(item) ||
        dynamic_cast<const rocisa::MacroInstruction*>(item)) {
        lm.addTextBlock(item->toString());
        return;
    }
    if (const auto* sub = dynamic_cast<const rocisa::Module*>(item)) {
        if (sub->isCallable) {
            const std::string name = sub->callableName.empty() ? sub->name : sub->callableName;
            lm.beginCallable(name);
            appendLogicalModule(lm, *sub, false, ctx);
            lm.endCallable(name);
            return;
        }
        if (!sub->name.empty()) lm.beginGroup(sub->name);
        appendLogicalModule(lm, *sub, false, ctx);
        if (!sub->name.empty()) lm.endGroup(sub->name);
        return;
    }
    // Carrier leaf: the logical instruction is already built, so pass it straight
    // through instead of converting a rocisa instruction. This is what makes a
    // mixed rocisa/logical tree lower correctly on the logical-IR path.
    //
    // A leaf's symbolic VGPR operands intentionally carry the all-ones placeholder
    // index rather than an eagerly-resolved one (see g_deferLeafVgprSymbolic at
    // toStinkyRegister): the .set that binds the name is replayed positionally
    // only later in the lowering pipeline, so resolveSymbolicOperands(migration)
    // in LowerLogicalModulePipeline fills in the stream-correct index before any
    // consumer (e.g. SetMatrixReusePass) keys on it.
    if (const auto* leaf = dynamic_cast<const rocisa::LogicalLeaf*>(item)) {
        if (ctx.actionTags != nullptr && leaf->getGirActionData()) ++*ctx.actionTags;
        auto logical = leaf->logical();
        if (noSgprDedup) {
            // NoOpt is a property of this occurrence, not of the source leaf.
            logical = makeLogicalInstructionShared(logical->cloneLogical());
            logical->noSgprDedup = true;
        }
        lm.add(std::move(logical));
        return;
    }
    const auto* inst = dynamic_cast<const rocisa::Instruction*>(item);
    if (inst == nullptr) {
        throw std::runtime_error("rocisa item has no logical-IR form: " + item->toString());
    }
    if (ctx.actionTags != nullptr && inst->getGirActionData()) ++*ctx.actionTags;
    auto logical = createLogicalFromRocisa(*inst, ctx.asmCaps, ctx.hasVgprMsb, ctx.archId);
    logical->noSgprDedup = noSgprDedup;
    lm.add(std::move(logical));
}

std::shared_ptr<StinkyAsmModule> lowerRocisaModuleViaLogical(
    const rocisa::Module& module, std::array<int, 3> arch, const std::string& moduleName,
    const StinkyAsmModule::ModuleOptions& moduleOptions) {
    const std::map<std::string, int> asmCaps = rocisa::rocIsa::getInstance().getAsmCaps();
    int64_t actionTags = 0;
    const LogicalLowerCtx ctx{asmCaps, asmCap(asmCaps, "HasVgprMSB") != 0,
                              resolveArchId(arch, moduleOptions.ArchName), &actionTags};
    PyLogicalModule logical(moduleName.empty() ? module.name : moduleName);
    appendLogicalModule(logical, module, true, ctx);
    std::shared_ptr<StinkyAsmModule> asmModule =
        lowerLogicalModuleToAsm(logical, arch, moduleOptions);
    if (asmModule && actionTags > 0)
        asmModule->setPluginDataI64("gir.action_tag_count", actionTags);
    return asmModule;
}

}  // anonymous namespace

namespace rocisa {
using namespace stinkytofu;

// Deep copy of a logical leaf (logical-IR migration). See LogicalLeaf::clone() in
// code.hpp for why a shared logicalInst is unsafe: it is an intrusive-list node
// (IRBase) that can occupy only one list position, so two copies sharing it make
// the lowering drop the instruction from the earlier copy. Rebuild an INDEPENDENT
// logical form from the leaf's own rocisa instruction via the exact makeLogicalLeaf
// path (createLogicalFromRocisa under DeferLeafVgprSymbolicGuard) so the clone
// lowers byte-identically to the original.
static LogicalLeaf* cloneLeafDeep(const LogicalLeaf& self) {
    if (!self.rocisaInst) {
        // No rocisa origin to rebuild from (logical-IR migration W1 S3+S4: a leaf
        // built directly as logical IR carries no transitional rocisaInst). Give
        // the copy its OWN independent logical node via a native deep copy, so a
        // replicated body (unrolled loop) does not share this node and trip the
        // single-list-position hazard -- the same hazard the rocisa rebuild below
        // avoids, but without needing a rocisa instruction or the converter. A leaf
        // with no logicalInst either has nothing to rebuild -> shallow copy.
        if (self.logicalInst) {
            auto* leaf = new LogicalLeaf(
                stinkytofu::makeLogicalInstructionShared(self.logicalInst->cloneLogical()),
                self.name);
            leaf->leafArch = self.leafArch;
            leaf->leafArchName = self.leafArchName;
            // Carry the scheduler source-register seam across the clone (matrix
            // leaves have no rocisaInst to re-derive it from). The containers are
            // read-only for dependency analysis, so sharing the shared_ptrs with
            // the original is safe; a replicated loop body still gets its own leaf.
            leaf->schedSrcRegs = self.schedSrcRegs;
            return leaf;
        }
        return new LogicalLeaf(self);
    }
    const auto asmCaps = rocisa::rocIsa::getInstance().getAsmCaps();
    const bool hasVgprMsb = asmCap(asmCaps, "HasVgprMSB") != 0;
    const GfxArchID archId = resolveArchId(self.leafArch, self.leafArchName);
    // Mirror makeLogicalLeaf exactly: defer symbolic VGPR resolution so the clone's
    // operands stay as the all-ones placeholder and are bound positionally later.
    DeferLeafVgprSymbolicGuard deferLeafVgprSymbolic;
    auto clonedRocisa = std::dynamic_pointer_cast<rocisa::Instruction>(self.rocisaInst->clone());
    auto freshLogical = createLogicalFromRocisa(*clonedRocisa, asmCaps, hasVgprMsb, archId);
    // Carry across post-construction state the lowering relies on but that the
    // rocisa instruction does not encode: the LDS mem token (set via setMemToken
    // after the leaf was built, see Component._emitLdsRead).
    if (self.logicalInst && self.logicalInst->memtoken)
        freshLogical->memtoken = self.logicalInst->memtoken;
    auto* leaf = new LogicalLeaf(freshLogical, self.name);
    leaf->rocisaInst = clonedRocisa;
    leaf->leafArch = self.leafArch;
    leaf->leafArchName = self.leafArchName;
    return leaf;
}

std::shared_ptr<Item> LogicalLeaf::clone() const {
    return std::shared_ptr<Item>(cloneLeafDeep(*this));
}
}  // namespace rocisa

namespace stinkytofu {

//: rocisa's per-instruction GIR facts, in StinkyTofu's shape. Used only by this converter.
static GirActionData girActionOf(const rocisa::GirActionData& src) {
    std::vector<GirAccessData> accesses;
    accesses.reserve(src.accesses.size());
    for (const rocisa::GirAccess& a : src.accesses)
        accesses.push_back(GirAccessData{a.isWrite, a.operand, a.ring, a.genId, a.gdelta,
                                         a.absolute, a.crossAgent});
    // The cast is only safe while the two enums agree enumerator by enumerator; they are declared
    // in different repositories, so pin each one rather than trusting the numbering.
    static_assert(static_cast<uint8_t>(rocisa::GirActionKind::Other) ==
                  static_cast<uint8_t>(GirActionKind::Other));
    static_assert(static_cast<uint8_t>(rocisa::GirActionKind::Ds) ==
                  static_cast<uint8_t>(GirActionKind::Ds));
    static_assert(static_cast<uint8_t>(rocisa::GirActionKind::Tensor) ==
                  static_cast<uint8_t>(GirActionKind::Tensor));
    static_assert(static_cast<uint8_t>(rocisa::GirActionKind::Wmma) ==
                  static_cast<uint8_t>(GirActionKind::Wmma));
    static_assert(static_cast<uint8_t>(rocisa::GirActionKind::Fence) ==
                  static_cast<uint8_t>(GirActionKind::Fence));
    static_assert(static_cast<uint8_t>(rocisa::GirActionKind::Anchor) ==
                  static_cast<uint8_t>(GirActionKind::Anchor));
    return GirActionData{src.actionId, src.anchorAction, static_cast<GirActionKind>(src.kind),
                         std::move(accesses)};
}
static std::shared_ptr<StinkyAsmModule> toStinkyTofuModule(
    const rocisa::Module& module, std::array<int, 3> arch, const std::string& moduleName,
    const StinkyAsmModule::ModuleOptions& moduleOptions) {
    if (moduleOptions.LowerViaLogicalIR) {
        return lowerRocisaModuleViaLogical(module, arch, moduleName, moduleOptions);
    }
    // Resolve the GfxArchID from this kernel's ISA triple. Steppings that share a triple (e.g.
    // gfx1250 v0/v1 on {12,5,0}) are indistinguishable by triple alone, so the lookup returns the
    // first-registered stepping. ModuleOptions.ArchName carries the concrete stepping to pick
    // instead -- but only to disambiguate *within the same triple*. In a multi-arch build (e.g.
    // gfx942;gfx1250v0) ArchName is set build-wide, so we must not retag a kernel of a different
    // arch: honor the name only when the named arch's triple matches this kernel's triple.
    // resolveArchId() is shared with the logical-IR path (ToStinkyAsmPass) so both select the same
    // per-arch cost table.
    GfxArchID archId = resolveArchId(arch, moduleOptions.ArchName);

    // VgprMsbMode is auto-probed by Backend::configurePassManager() when it
    // sees VgprMsbMode::None, so no need to read it from rocisa caps here.
    StinkyAsmModule stinkyAsmModule(moduleName, arch, moduleOptions);

    // Add instruction groups registered by the target backend.
    if (auto* pipeline = BackendRegistry::getArchPipeline(arch)) {
        for (const auto& groupName : pipeline->groupNames) {
            stinkyAsmModule.addGroup(groupName);
        }
    }

    // TODO: We can create BasicBlocks when visiting Labels.
    BasicBlock* currentBB = stinkyAsmModule.getFunction().getEntryBlock();

    // Create IRBuilder for lower-level instruction creation
    AsmIRBuilder irBuilder(*currentBB, archId);

    std::vector<BasicBlock*> bbStack;
    bbStack.push_back(currentBB);

    // Callable names are Function symbols. rocisa duplicate activation canonicalization must run
    // before conversion, so any duplicate callable name reaching this point is a producer bug.
    std::unordered_map<std::string, std::string> callableDefPathByName;

    // Process each item
    std::map<std::string, int> asmCaps = rocisa::rocIsa::getInstance().getAsmCaps();
    std::map<std::string, int> archCaps = rocisa::rocIsa::getInstance().getArchCaps();
    bool hasVgprMsb = asmCaps.count("HasVgprMSB") && asmCaps.at("HasVgprMSB");

    auto processItem = [&](rocisa::Item* item, const std::vector<const std::string*>& moduleNames) {
        const auto instsCountBefore = currentBB->size();

        // Handle text blocks
        if (rocisa::TextBlock* textBlock = dynamic_cast<rocisa::TextBlock*>(item)) {
            AsmDirective* directive = IRBase::createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::TEXTBLOCK;
            directive->value = textBlock->text;
            currentBB->appendIR(directive);
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // Handle labels
        if (rocisa::Label* rocLabel = dynamic_cast<rocisa::Label*>(item)) {
            StinkyInstruction* labelInst =
                irBuilder.createLabel(rocLabel->getLabelName(), rocLabel->alignment);

            // Add comment if present
            if (!rocLabel->comment.empty()) {
                labelInst->addModifier<CommentData>(CommentData{rocLabel->comment});
            }

            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // Handle ValueSet directives
        if (rocisa::ValueSet* valueSet = dynamic_cast<rocisa::ValueSet*>(item)) {
            AsmDirective* directive = IRBase::createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::SET;
            directive->name = ".set";
            directive->symbol = valueSet->name;
            std::string itemString = itemToString(item);

            // get the last value after the last comma
            size_t pos = itemString.rfind(',');
            if (pos != std::string::npos) {
                directive->value = itemString.substr(pos + 1);
                directive->value.erase(0, directive->value.find_first_not_of(" \t\n\r"));
                directive->value.erase(directive->value.find_last_not_of(" \t\n\r") + 1);
            }

            currentBB->appendIR(directive);
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // Handle macro directives
        if (rocisa::Macro* macro = dynamic_cast<rocisa::Macro*>(item)) {
            AsmDirective* directive = IRBase::createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::MACRO;
            directive->name = ".macro";
            directive->symbol = macro->name;
            directive->value = itemToString(item);
            currentBB->appendIR(directive);
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // Handle ValueIf directives
        if (rocisa::ValueIf* valueIf = dynamic_cast<rocisa::ValueIf*>(item)) {
            AsmDirective* directive = IRBase::createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::IF;
            directive->name = ".if";
            directive->symbol = valueIf->value;
            directive->value = itemToString(item);
            currentBB->appendIR(directive);
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // Handle ValueEndif directives
        if (rocisa::ValueEndif* valueEndif = dynamic_cast<rocisa::ValueEndif*>(item)) {
            AsmDirective* directive = IRBase::createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::ENDIF;
            directive->name = ".endif";
            directive->comment = valueEndif->comment;
            directive->value = itemToString(item);
            currentBB->appendIR(directive);
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // Handle macro instruction calls
        if (auto* macroInst = dynamic_cast<rocisa::MacroInstruction*>(item)) {
            AsmDirective* directive = IRBase::createIR<AsmDirective>();
            directive->kind = AsmDirectiveKind::TEXTBLOCK;
            directive->comment = macroInst->comment;
            directive->value = itemToString(item);
            currentBB->appendIR(directive);
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
            return;
        }

        // A LogicalLeaf has ONLY a logical form (see code.hpp LogicalLeaf doc): a
        // tree that contains one MUST be lowered through LowerViaLogicalIR. Reaching
        // this direct rocisa->asm converter means the eager leaf-flip gate (ir.py,
        // gated on TENSILELITE_LOGICALIR_TRIAL + region + logical ISA) fired while
        // LowerViaLogicalIR was off -- two independent gates that got out of sync.
        // A leaf is not a rocisa::Instruction, so it would otherwise fall through to
        // the generic "non-instruction" skip below and be SILENTLY DROPPED (the WMMA
        // / load / wait would just vanish from the kernel). Fail loud: a dropped
        // instruction is a wrong kernel, not a warning.
        if (dynamic_cast<rocisa::LogicalLeaf*>(item)) {
            report_fatal_error(
                "LogicalLeaf reached the direct rocisa->asm converter "
                "(LowerViaLogicalIR=False). A tree containing logical leaves must be "
                "lowered via LowerViaLogicalIR; the eager leaf flip "
                "(TENSILELITE_LOGICALIR_TRIAL) ran without it. Enable LowerViaLogicalIR "
                "or disable the trial flip. Item: " +
                itemToString(item));
        }

        // Handle instructions
        rocisa::Instruction* inst = dynamic_cast<rocisa::Instruction*>(item);
        if (inst == nullptr) {
            // TODO: Remove this once we have a better way to handle non-instruction items
            std::cout << "Skipping non-instruction item: " << itemToString(item) << std::endl;
            return;
        }
        assert(dynamic_cast<rocisa::SSetVgprMsb*>(inst) == nullptr &&
               "SSetVgprMsb should not be created directly in TensileLite");

        // Create every physical realization, keeping the first as the syntax/operand carrier.
        std::type_index rocisaTy = std::type_index(typeid(*inst));
        std::vector<StinkyInstruction*> stinkyInsts =
            createStinkyInstructionsFromRocisa(*inst, rocisaTy, irBuilder, archId);
        assert(!stinkyInsts.empty() &&
               "Failed to create StinkyInstruction(s) from rocisa instruction");
        StinkyInstruction* stinkyInst = stinkyInsts.front();

        // Add registers (sources and destinations) to the instruction
        addRegistersToInstruction(stinkyInst, inst, asmCaps, hasVgprMsb, archId);

        // Add modifiers (DS, FLAT, MUBUF, SMEM, WaitCnt, comments)
        addModifiersToInstruction(stinkyInst, inst, asmCaps);

        if (auto memToken = inst->getMemToken()) {
            stinkyInst->addModifier<MemTokenData>(MemTokenData{memToken->tokens});
        }
        auto girAction = inst->getGirActionData();
        if (girAction) {
            stinkyAsmModule.setPluginDataI64(
                "gir.action_tag_count",
                stinkyAsmModule.getPluginDataI64("gir.action_tag_count", 0) + 1);
            for (StinkyInstruction* realized : stinkyInsts)
                realized->addModifier<GirActionData>(girActionOf(*girAction));
        }

        // Same rule as the logical-IR path (LowerLogicalModulePipeline): an instruction inside
        // the noDsSpread group carries NoDsSpreadData.
        const bool noDsSpread = std::any_of(
            moduleNames.begin(), moduleNames.end(),
            [](const std::string* name) { return name && *name == kNoDsSpreadGroupName; });
        if (noDsSpread) {
            for (StinkyInstruction* realized : stinkyInsts)
                realized->addModifier<NoDsSpreadData>(NoDsSpreadData{});
        }

        Legalized legalizedInsts =
            legalizeInstruction(stinkyInst, inst, irBuilder, archId, asmCaps, archCaps, hasVgprMsb);

        if (legalizedInsts.first != nullptr) {
            StinkyInstruction* currentStinkyInst = legalizedInsts.first;
            while (currentStinkyInst != legalizedInsts.last->getNext()) {
                if (noDsSpread && currentStinkyInst->getModifier<NoDsSpreadData>() == nullptr) {
                    currentStinkyInst->addModifier<NoDsSpreadData>(NoDsSpreadData{});
                }
                if (girAction) {
                    if (auto* existing = currentStinkyInst->getModifier<GirActionData>()) {
                        *existing = girActionOf(*girAction);
                    } else {
                        currentStinkyInst->addModifier<GirActionData>(girActionOf(*girAction));
                    }
                }
                stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
                currentStinkyInst = static_cast<StinkyInstruction*>(currentStinkyInst->getNext());
            }
        } else {
            stinkyAsmModule.updateInstructionGroups(moduleNames, instsCountBefore);
        }
    };

    ModuleEnter onModuleEnter =
        [&](const rocisa::Module& subMod,
            const std::vector<const std::string*>& names) -> ModuleSubtreeAction {
        if (!subMod.isCallable) {
            return ModuleSubtreeAction::Recurse;
        }

        const std::string fnName = subMod.callableName.empty() ? subMod.name : subMod.callableName;
        const std::string path = formatModulePath(names);
        const std::string defPath =
            path.empty() ? subMod.name : path + std::string("/") + subMod.name;

        const auto it = callableDefPathByName.find(fnName);
        if (it != callableDefPathByName.end()) {
            report_fatal_error("Duplicate isCallable rocisa Module for '" + fnName +
                               "'. First definition at '" + it->second +
                               "', conflicting definition at '" + defPath +
                               "'. Duplicate activation functions should be canonicalized by "
                               "rocisa removeDuplicatedFunction before StinkyTofu conversion.");
        }
        callableDefPathByName.emplace(fnName, defPath);

        // Mark where this callable function body belongs in the final linear ASM
        // stream. FlattenCalleesPass consumes the marker for SwPrefetch's legacy
        // single-stream view. Function name is stored in LabelData.
        irBuilder.setInsertionPoint(*currentBB);
        irBuilder.createFunctionAsmPlacementMarker(fnName);

        Function& callable = stinkyAsmModule.createFunction(fnName, /*isCallable=*/true);
        BasicBlock* callableEntry = callable.getEntryBlock();
        assert(callableEntry && "createFunction must provide an entry block");
        bbStack.push_back(callableEntry);
        currentBB = callableEntry;
        irBuilder.setInsertionPoint(*currentBB);
        return ModuleSubtreeAction::Recurse;
    };

    ModuleLeave onModuleLeave = [&](const rocisa::Module& subMod,
                                    const std::vector<const std::string*>& /*names*/) {
        if (!subMod.isCallable) return;
        assert(bbStack.size() > 1 && "onModuleLeave underflow (callable Function not pushed)");
        bbStack.pop_back();
        currentBB = bbStack.back();
        irBuilder.setInsertionPoint(*currentBB);
    };

    // Check whether a rocisa Instruction is a global/buffer/flat load or tensor load.
    // Excludes SMemLoadInstruction (s_load) which also inherits from GlobalReadInstruction.
    auto isPrefetchLoadInst = [](const rocisa::Instruction* inst) -> bool {
        // NOLINTNEXTLINE(misc-redundant-expression)
        return dynamic_cast<const rocisa::MUBUFReadInstruction*>(inst) ||
               dynamic_cast<const rocisa::GLOBALLoadInstruction*>(inst) ||
               dynamic_cast<const rocisa::FLATReadInstruction*>(inst) ||
               dynamic_cast<const rocisa::TensorLoadToLds*>(inst);
    };

    // Recursively check whether an item contains a prefetch load instruction.
    std::function<bool(const rocisa::Item*)> containsPrefetchLoad =
        [&](const rocisa::Item* item) -> bool {
        if (const auto* inst = dynamic_cast<const rocisa::Instruction*>(item))
            return isPrefetchLoadInst(inst);
        // logical-IR migration: a prefetch load emitted as a LogicalLeaf is not a
        // rocisa Instruction; recognize it by logical opcode so the auto-detected
        // loopWithPrefetch region is unchanged. Mirror of itemContainsPrefetchLoad
        // in the sibling lowerer -- keep both opcode sets in sync (TDM
        // TensorLoadToLds + [C3] non-TDM MUBUF buffer_load). Opcode, not
        // is(IF_MUBUFLoad): a converted leaf's logical flags_ is empty (see the
        // sibling for the full rationale), so the flag check would never match.
        if (const auto* leaf = dynamic_cast<const rocisa::LogicalLeaf*>(item)) {
            if (!leaf->logical()) return false;
            const auto op = leaf->logical()->getOpcode();
            return op == logical::TensorLoadToLds || op == logical::BufferLoadB32 ||
                   op == logical::BufferLoadB64 || op == logical::BufferLoadB96 ||
                   op == logical::BufferLoadB128 || op == logical::BufferLoadD16U8 ||
                   op == logical::BufferLoadD16HIU8 || op == logical::BufferLoadD16B16 ||
                   op == logical::BufferLoadD16HIB16;
        }
        if (const auto* mod = dynamic_cast<const rocisa::Module*>(item)) {
            for (const auto& child : mod->itemList)
                if (containsPrefetchLoad(child.get())) return true;
        }
        return false;
    };

    // Auto-detect the loopWithPrefetch region: from the first global read or
    // tensor load item up to and including Module("loopBody").
    int pgrStartIdx = -1;
    int loopBodyIdx = -1;
    for (int i = 0; i < static_cast<int>(module.itemList.size()); ++i) {
        const auto& item = module.itemList[i];
        if (pgrStartIdx == -1 && containsPrefetchLoad(item.get())) {
            pgrStartIdx = i;
        }
        if (const auto* subMod = dynamic_cast<const rocisa::Module*>(item.get())) {
            if (subMod->name == "loopBody") {
                loopBodyIdx = i;  // keep updating loop bodies
            }
        }
    }

    const bool hasPGR = (pgrStartIdx != -1 && loopBodyIdx != -1 && pgrStartIdx <= loopBodyIdx);
    static const std::string kPGR = "loopWithPrefetch";

    // Recursively check whether an item is, or contains, a Module named \p name.
    std::function<bool(const rocisa::Item*, const std::string&)> containsModule =
        [&](const rocisa::Item* item, const std::string& name) -> bool {
        if (const auto* mod = dynamic_cast<const rocisa::Module*>(item)) {
            if (mod->name == name) return true;
            for (const auto& child : mod->itemList)
                if (containsModule(child.get(), name)) return true;
        }
        return false;
    };

    // Tag every top-level item whose subtree holds Module("GlobalWriteElements"),
    // from the first such item through the last. Covers both the main store
    // epilogue and the separate GSU-split OptNLL store.
    int epilogueStartIdx = -1;
    int epilogueEndIdx = -1;
    for (int i = 0; i < static_cast<int>(module.itemList.size()); ++i) {
        if (containsModule(module.itemList[i].get(), "GlobalWriteElements")) {
            if (epilogueStartIdx == -1) epilogueStartIdx = i;
            epilogueEndIdx = i;
        }
    }
    const bool hasEpilogue =
        (epilogueStartIdx != -1 && epilogueEndIdx != -1 && epilogueStartIdx <= epilogueEndIdx);
    static const std::string kEpilogue = "globalWriteEpilogue";

    // Traverse top-level items, injecting the loopWithPrefetch group name
    // for items in the detected prefetch region [pgrStartIdx, loopBodyIdx]
    // (spans all main-loop bodies when present).
    for (int i = 0; i < static_cast<int>(module.itemList.size()); ++i) {
        const auto& item = module.itemList[i];
        const bool inPGR = hasPGR && (i >= pgrStartIdx && i <= loopBodyIdx);
        const bool inEpilogue = hasEpilogue && (i >= epilogueStartIdx && i <= epilogueEndIdx);

        std::vector<const std::string*> base;
        if (inEpilogue) base.push_back(&kEpilogue);
        if (inPGR) base.push_back(&kPGR);
        base.push_back(&module.name);

        if (const auto* subMod = dynamic_cast<const rocisa::Module*>(item.get())) {
            const ModuleSubtreeAction enterAct = onModuleEnter(*subMod, base);
            if (enterAct != ModuleSubtreeAction::SkipSubtree) {
                traverseModule(*subMod, base, processItem, onModuleEnter, onModuleLeave);
                onModuleLeave(*subMod, base);
            }
        } else {
            processItem(item.get(), base);
        }
    }

    return std::make_shared<StinkyAsmModule>(std::move(stinkyAsmModule));
}

}  // namespace stinkytofu

namespace {
/**
 * @brief Convert a Python sequence (tuple or list) to a std::array<int, 3>
 * @param arch_obj The Python sequence (tuple or list)
 * @return The std::array<int, 3> [major, minor, stepping]
 */
std::array<int, 3> convertArch(nb::object arch_obj) {
    // Convert Python sequence (tuple or list) to std::array
    if (!nb::isinstance<nb::sequence>(arch_obj)) {
        throw std::invalid_argument(
            "arch must be a tuple or list of 3 integers [major, minor, stepping]");
    }

    auto arch_seq = nb::cast<nb::sequence>(arch_obj);
    if (nb::len(arch_seq) != 3) {
        throw std::invalid_argument("arch must have exactly 3 elements [major, minor, stepping]");
    }

    return {nb::cast<int>(arch_seq[0]), nb::cast<int>(arch_seq[1]), nb::cast<int>(arch_seq[2])};
}

}  // anonymous namespace

/// Initialize StinkyTofu Python bindings
///
/// This function binds the rocisa to StinkyTofu utilities to Python, allowing
/// Python code to convert rocisa to StinkyTofu IR.
///
/// \param m The nanobind module to add bindings to
void init_stinkytofu(nb::module_ m) {  // NOLINT(misc-use-internal-linkage)
    // rocisa was compiled against whichever stinkytofu/Version.h it saw at build
    // time (STINKYTOFU_FULL_VERSION, a compile-time macro expansion in this TU).
    // stinkytofu::getRuntimeVersion() instead reports the truth about whatever
    // stinkytofu is actually loaded/linked right now — a separately-installed
    // shared lib, a vendored copy, or (in a static build) the same binary this
    // function itself lives in. A mismatch means a different stinkytofu build
    // than the one rocisa was compiled against is present at runtime; rocisa
    // does not support running against a different stinkytofu build, so fail
    // loudly at import time rather than risk silent ABI/behavior drift.
    if (!stinkytofu::versionsMatch(STINKYTOFU_FULL_VERSION, stinkytofu::getRuntimeVersion())) {
        throw std::runtime_error(
            std::string("rocisa was built against stinkytofu ") + STINKYTOFU_FULL_VERSION +
            " but " + stinkytofu::getRuntimeVersion() +
            " is loaded at runtime — rebuild rocisa against a matching stinkytofu.");
    }

    // Pipeline extension point enum
    nb::enum_<PipelineExtensionPoint>(m, "PipelineExtensionPoint")
        .value("BeforeRegionPasses", PipelineExtensionPoint::BeforeRegionPasses)
        .value("InnerRegionBegin", PipelineExtensionPoint::InnerRegionBegin)
        .value("InnerRegionEnd", PipelineExtensionPoint::InnerRegionEnd)
        .value("AfterRegionPasses", PipelineExtensionPoint::AfterRegionPasses);

    m.def("loadPlugin", &PassBuilder::loadPlugin, nb::arg("path"),
          "Load a plugin shared library (.so/.dll) that exports registerPlugin()");
    m.def("loadPluginsFromDirectory", &PassBuilder::loadPluginsFromDirectory, nb::arg("dirPath"),
          "Load all plugin shared libraries (.so/.dll) from a directory");
    m.def("stinkytofuExamplePluginPath", &PassBuilder::examplePluginPath,
          "Absolute path to StinkyTofu's bundled example plugin, or \"\" if it was not built. "
          "For tests/demos; consumers with their own plugins pass their path to loadPlugin().");

#ifdef ROCISA_HAVE_HELLOWORLD_STATIC_PLUGIN
    m.def("registerExamplePlugin", &stinkytofu::registerHelloWorldPassPlugin,
          "Register StinkyTofu's built-in example HelloWorldPass, compiled directly into "
          "rocisa (LLVM-style static-plugin pattern). Only available when rocisa was built "
          "with ROCISA_BUILD_HELLOWORLD_STATIC_PLUGIN=ON.");
#endif

    // Bind isSupportedByStinkyTofu to check if the architecture is supported by StinkyTofu
    m.def(
        "isSupportedByStinkyTofu",
        [](nb::object arch_obj) {
            std::array<int, 3> archArray = convertArch(arch_obj);
            return BackendRegistry::getArchPipeline(archArray) != nullptr;
        },
        nb::arg("arch"), "Check if the architecture is supported by StinkyTofu");
    m.def(
        "parseRegisterAllocationConfig",
        [](nb::object value) -> std::pair<std::string, int> {
            std::string text;
            if (nb::isinstance<nb::str>(value))
                text = nb::cast<std::string>(value);
            else if (nb::isinstance<nb::int_>(value))
                text = std::to_string(nb::cast<long long>(value));
            else
                throw nb::type_error(
                    "a register allocation config is a mode 0..3 or a comma-separated string");
            Expected<RegisterAllocationConfig> config =
                parseRegisterAllocationConfig(text, RegisterAllocationDialect::Kernel);
            if (config.hasError()) throw nb::value_error(config.getError().c_str());
            return {canonicalRegisterAllocationConfig(*config), static_cast<int>(config->mode)};
        },
        nb::arg("value"),
        "Parse a StinkyTofuRegisterAllocation value: a mode 0..3, or a comma-separated "
        "string such as 'apply,classes=vs'. Returns (canonical, mode), where canonical is the "
        "shortest spelling of the same configuration -- the mode alone for a mode-only "
        "config, '0' for mode off. Raises ValueError naming what does not parse.");
    m.def("getRegisteredArchKeys", &BackendRegistry::getRegisteredArchKeys,
          "Return a list of arch name strings for all registered StinkyTofu backends (e.g. "
          "[\"gfx1250\"]).");
    m.def(
        "isMnemonicSupportedByStinkyTofu",
        [](const std::string& mnemonic, nb::object arch_obj) {
            std::array<int, 3> archArray = convertArch(arch_obj);
            const auto* info =
                ArchHelper::getInstance().getArchInfo(archArray[0], archArray[1], archArray[2]);
            if (!info) return false;
            const auto& map = info->getMnemonicToIsaOpcodeMap();
            return map.find(mnemonic) != map.end();
        },
        nb::arg("mnemonic"), nb::arg("arch"),
        "Check if StinkyTofu has a hardware instruction definition for the mnemonic on this "
        "architecture. Lets rocisa ask before emitting an instruction StinkyTofu cannot lower.");
    // Wrapper class to add signature support to StinkyAsmModule
    class StinkyAsmModuleWithSignature {
       private:
        std::shared_ptr<StinkyAsmModule> module_;
        std::shared_ptr<stinkytofu::SignatureBase> signature_;

       public:
        StinkyAsmModuleWithSignature(std::shared_ptr<StinkyAsmModule> module,
                                     std::shared_ptr<stinkytofu::SignatureBase> signature)
            : module_(module), signature_(signature) {}

        // Forward all StinkyAsmModule methods
        void runOptimizationPipeline() {
            module_->runOptimizationPipeline();
            // StinkyTofu is built without exceptions; raise the verifier's verdict here, so
            // only this kernel fails.
            if (auto report =
                    module_->getFunction().getStringMetaData(stinkytofu::kHazardVerifierReportKey))
                throw std::runtime_error(*report);
        }

        std::string getName() const {
            return module_->getName();
        }

        void setOutputName(const std::string& name) {
            module_->setOutputName(name);
        }

        std::string getOutputName() const {
            return module_->getOutputName();
        }

        void setOutputDir(const std::string& dir) {
            module_->setOutputDir(dir);
        }

        std::string getOutputDir() const {
            return module_->getOutputDir();
        }

        size_t numFunctions() const {
            return module_->numFunctions();
        }

        std::vector<std::string> getFunctionNames() const {
            std::vector<std::string> names;
            for (const auto* function : module_->getFunctions()) {
                if (function) names.push_back(function->getName());
            }
            return names;
        }

        bool hasFunction(const std::string& name) const {
            return module_->getFunction(name) != nullptr;
        }

        // Override emitAssembly to include signature.
        // KeepSignatureOnEmit: a pre-pipeline dump also calls this. refreshSgprCount
        // only ever lowers the declared count, so that dump would drop SGPRs the
        // later pipeline still needs. The plugin flag emits the same text, then
        // puts the declaration back.
        std::string emitAssembly() const {
            const bool keepSignature = module_->getPluginDataI64("KeepSignatureOnEmit", 0) != 0;
            int savedVgprs = 0;
            int savedAgprs = 0;
            int savedSgprs = 0;
            int64_t savedBytes = -1;
            if (keepSignature && signature_) {
                const stinkytofu::SignatureKernelDescriptor& kd = signature_->kernelDescriptor;
                savedVgprs = kd.originalTotalVgprs;
                savedAgprs = kd.totalAgprs;
                savedSgprs = kd.totalSgprs;
                savedBytes = kd.totalInstructionBytes;
            }
            std::string result;
            if (signature_) {
                int64_t totalBytes = module_->getTotalInstructionBytes();
                if (totalBytes >= 0) signature_->setTotalInstructionBytes(totalBytes);
                refreshSgprCount();
                refreshVgprCount();
                result = signature_->toString();
            }
            result += module_->emitAssembly();
            if (keepSignature && signature_) {
                signature_->setGprs(savedVgprs, savedAgprs, savedSgprs);
                signature_->setTotalInstructionBytes(savedBytes);
            }
            return result;
        }

        /// A pass that rewrites operands invalidates the declared SGPR count, so
        /// it is taken from the final code here rather than trusted from the
        /// producer. Prefetch can also add SGPRs after compact, so the count is
        /// both lowered and raised to match what the emitted code uses.
        void refreshSgprCount() const {
            stinkytofu::SignatureKernelDescriptor& kd = signature_->kernelDescriptor;
            uint32_t required = 0;
            for (const auto* function : module_->getFunctions()) {
                if (function == nullptr) continue;
                required = std::max(required, stinkytofu::requiredSgprCount(
                                                  *function, kd.numSgprPreload, kd.sgprWorkGroup));
            }
            if (required == 0 || static_cast<int>(required) == kd.totalSgprs) return;
            signature_->setGprs(kd.totalVgprs, kd.totalAgprs, static_cast<int>(required));
        }

        /// The same for VGPRs: allocation rewrites operands, so the producer's
        /// pool stops describing the code, and the hardware reserves what the
        /// descriptor declares. Both directions, since a colouring may need
        /// more than was reserved. A requirement past the addressable limit
        /// throws rather than being clamped, since no descriptor expresses it.
        void refreshVgprCount() const {
            const stinkytofu::SignatureKernelDescriptor& kd = signature_->kernelDescriptor;
            // How many registers the enabled workitem-id dimensions occupy is
            // the target's convention, not the field's. False on a target this
            // build does not know, which over-declares rather than under.
            const auto* info = archInfo();
            const bool packedWorkitemId = info != nullptr && info->packedWorkitemId != 0;
            uint32_t required = 0;
            for (const auto* function : module_->getFunctions()) {
                if (function == nullptr) continue;
                required = std::max(required, stinkytofu::requiredVgprCount(
                                                  *function, kd.vgprWorkItem, packedWorkitemId));
            }
            if (required == 0) return;

            // An architecture this build does not know has no limit to check
            // against, rather than a limit of zero.
            if (info != nullptr && required > info->maxVGPR) {
                throw std::runtime_error(
                    "kernel needs " + std::to_string(required) +
                    " VGPRs after register allocation but the architecture addresses only " +
                    std::to_string(info->maxVGPR));
            }
            signature_->setDeclaredVgprs(static_cast<int>(required));
        }

        /// The architecture this module was lifted for, or null when it is not
        /// one this build knows. Looked up by triple, which returns null on an
        /// unknown target instead of asserting the way GfxArchID resolution does.
        const stinkytofu::ArchHelper::ArchInfo* archInfo() const {
            for (const auto* function : module_->getFunctions()) {
                if (function == nullptr) continue;
                const std::array<int, 3>& isa = function->getGemmTileConfig().arch;
                const auto* info = stinkytofu::ArchHelper::getInstance().getArchInfo(
                    static_cast<uint32_t>(isa[0]), static_cast<uint32_t>(isa[1]),
                    static_cast<uint32_t>(isa[2]));
                if (info != nullptr) return info;
            }
            return nullptr;
        }

        /// SGPRs the descriptor declares, as `.amdhsa_next_free_sgpr`.
        ///
        /// The producer's estimate before emitAssembly(), which is then set to
        /// what the emitted code actually uses. Ask afterwards to find out
        /// whether a re-allocated kernel fits its budget.
        int getDeclaredSgprCount() const {
            return signature_ ? signature_->kernelDescriptor.getNextFreeSgpr() : 0;
        }

        /// VGPRs the descriptor declares, as `.amdhsa_next_free_vgpr`.
        ///
        /// The counterpart of getDeclaredSgprCount(), with one caveat a caller
        /// judging an occupancy from it has to know: where AGPRs share the
        /// register file this field covers both classes, and setDeclaredVgprs
        /// declines to touch it, so the answer there is the producer's own
        /// number rather than anything allocation arrived at.
        int getDeclaredVgprCount() const {
            return signature_ ? signature_->kernelDescriptor.getNextFreeVgpr() : 0;
        }

        // Plugin data forwarding
        void setPluginDataI64(const std::string& key, int64_t value) {
            module_->setPluginDataI64(key, value);
        }
        int64_t getPluginDataI64(const std::string& key, int64_t defaultVal = 0) const {
            return module_->getPluginDataI64(key, defaultVal);
        }
        void setGirFrameContract(const GirFrameContract& contract) {
            module_->setGirFrameContract(declareGirFrameContract(contract));
        }

        void setPluginDataStr(const std::string& key, const std::string& value) {
            module_->setPluginDataStr(key, value);
        }
        std::string getPluginDataStr(const std::string& key,
                                     const std::string& defaultVal = "") const {
            return module_->getPluginDataStr(key, defaultVal);
        }

        void registerPassAtExtensionPoint(PipelineExtensionPoint ep, const std::string& passName) {
            module_->getPassBuilder().registerAtExtensionPoint(
                ep, [passName](PassManager& PM, StinkyAsmModule& module) {
                    auto pass = PassBuilder::createPassByName(passName, module);
                    if (pass) PM.addPass(std::move(pass));
                });
        }

        // Provide access to underlying module if needed
        std::shared_ptr<StinkyAsmModule> getModule() const {
            return module_;
        }
    };

    // The frame contract carries ONLY what belongs to no instruction -- the generation table and
    // the phi edges.  Actions and the storage they touch ride on the instructions themselves, so
    // they never appear here.  Built as a struct, never encoded, so there is no text format for a
    // writer and a reader to disagree about.
    nb::class_<GirFrameContract>(m, "GirFrameContract")
        .def(nb::init<>())
        .def(
            "addGeneration",
            [](GirFrameContract& c, int id, int ring, int entry) {
                c.generations[id] = GirGenerationSpec{id, ring, entry};
            },
            nb::arg("id"), nb::arg("ring"), nb::arg("entry"))
        .def(
            "addIncoming",
            [](GirFrameContract& c, uint64_t dst, uint64_t src, int gen, int value, bool relative) {
                c.incomings.push_back(GirFrameIncomingSpec{dst, src, gen, value, relative});
            },
            nb::arg("dst"), nb::arg("src"), nb::arg("gen"), nb::arg("value"), nb::arg("relative"))
        .def(
            "addRequires",
            [](GirFrameContract& c, uint64_t dst, uint64_t src, int gen,
               const std::vector<int>& values) {
                c.requires_.push_back(GirFrameRequiresSpec{dst, src, gen, values});
            },
            nb::arg("dst"), nb::arg("src"), nb::arg("gen"), nb::arg("values"))
        .def(
            "addEdge",
            [](GirFrameContract& c, uint64_t src, uint64_t dst, bool back) {
                c.cfgEdges.push_back(GirFrameEdgeSpec{src, dst, back});
            },
            nb::arg("src"), nb::arg("dst"), nb::arg("back"))
        .def(
            "addText",
            [](GirFrameContract& c, uint64_t anchor, int gen, int phase) {
                c.texts.push_back(GirFrameTextSpec{anchor, gen, phase});
            },
            nb::arg("anchor"), nb::arg("gen"), nb::arg("phase"))
        .def(
            "addDivergentLabel",
            [](GirFrameContract& c, const std::string& label) {
                c.divergentLabels.push_back(label);
            },
            nb::arg("label"));

    // Bind CloneSpec so Python can construct entries for ModuleOptions::CloneList.
    // Used by Tensile to declare per-kernel region-clone jobs (e.g. InitCIterWmma).
    nb::class_<CloneSpec>(m, "CloneSpec")
        .def(nb::init<std::string, std::string>(), nb::arg("name"), nb::arg("startLabel"))
        .def_rw("name", &CloneSpec::name)
        .def_rw("startLabel", &CloneSpec::startLabel);

    // Bind the wrapper class
    nb::class_<StinkyAsmModuleWithSignature>(m, "StinkyAsmModule")
        .def("runOptimizationPipeline", &StinkyAsmModuleWithSignature::runOptimizationPipeline)
        .def("emitAssembly", &StinkyAsmModuleWithSignature::emitAssembly)
        .def("getDeclaredSgprCount", &StinkyAsmModuleWithSignature::getDeclaredSgprCount,
             "SGPRs the descriptor declares (.amdhsa_next_free_sgpr). Ask after emitAssembly() "
             "for the count the emitted code uses rather than the producer's estimate")
        .def("getDeclaredVgprCount", &StinkyAsmModuleWithSignature::getDeclaredVgprCount,
             "VGPRs the descriptor declares (.amdhsa_next_free_vgpr). Ask after emitAssembly() "
             "for the count the emitted code uses rather than the producer's estimate; where "
             "AGPRs share the register file the field covers both and is left as the producer "
             "set it")
        .def("getName", &StinkyAsmModuleWithSignature::getName)
        .def("setOutputName", &StinkyAsmModuleWithSignature::setOutputName,
             "Set full kernel name for output files (e.g. cost file); should match .o basename")
        .def("getOutputName", &StinkyAsmModuleWithSignature::getOutputName)
        .def("setOutputDir", &StinkyAsmModuleWithSignature::setOutputDir,
             "Set output dir for cost file: comparison_output/<yaml_name>; file at "
             "<dir>/<kernel_name>/aggregated_instruction_cost.txt")
        .def("getOutputDir", &StinkyAsmModuleWithSignature::getOutputDir)
        .def("numFunctions", &StinkyAsmModuleWithSignature::numFunctions,
             "Number of Functions in the lowered module (entry + callable functions)")
        .def("getFunctionNames", &StinkyAsmModuleWithSignature::getFunctionNames,
             "List every Function name in this module (entry first, then callable functions)")
        .def("hasFunction", &StinkyAsmModuleWithSignature::hasFunction, nb::arg("name"),
             "Return true when the lowered module contains a Function with the given name")
        .def("getModule", &StinkyAsmModuleWithSignature::getModule)
        .def("setPluginDataI64", &StinkyAsmModuleWithSignature::setPluginDataI64, nb::arg("key"),
             nb::arg("value"), "Set an integer plugin data value accessible by plugin passes")
        .def("getPluginDataI64", &StinkyAsmModuleWithSignature::getPluginDataI64, nb::arg("key"),
             nb::arg("defaultVal") = 0, "Get an integer plugin data value")
        .def("setPluginDataStr", &StinkyAsmModuleWithSignature::setPluginDataStr, nb::arg("key"),
             nb::arg("value"), "Set a string plugin data value accessible by plugin passes")
        .def("setGirFrameContract", &StinkyAsmModuleWithSignature::setGirFrameContract,
             nb::arg("contract"), "Hand over the GIR frame contract as a struct")
        .def("getPluginDataStr", &StinkyAsmModuleWithSignature::getPluginDataStr, nb::arg("key"),
             nb::arg("defaultVal") = "", "Get a string plugin data value")
        .def("registerPassAtExtensionPoint",
             &StinkyAsmModuleWithSignature::registerPassAtExtensionPoint, nb::arg("extensionPoint"),
             nb::arg("passName"), "Register a named C++ pass at a pipeline extension point");

    // Bind toStinkyTofuModule with signature support
    m.def(
        "toStinkyTofuModule",
        [](const rocisa::Module& module, nb::object arch_obj, const std::string& moduleName,
           const rocisa::SignatureBase& signature, nb::object options_obj) {
            // Convert architecture to std::array<int, 3> [major, minor, stepping]
            std::array<int, 3> archArray = convertArch(arch_obj);

            // Override with options dict if provided
            StinkyAsmModule::ModuleOptions moduleOptions{};
            // Sentinels: DsReadOrder / Rule3 lead default to -1 (= unset) via ModuleOptions;
            // Gfx1250Backend resolves an unset Rule3 lead through
            // SchedulingKnobHeuristics. DsReadOrder keeps an explicit -1 here because 0 is
            // a valid enumerator (ProgramOrder) and must not mean "not provided".
            moduleOptions.DsReadOrder = -1;
            if (nb::isinstance<nb::dict>(options_obj)) {
                nb::dict options = nb::cast<nb::dict>(options_obj);
                // Yaml may pass DsCatchUpMode as "Manual" or "Auto", but the module option is an
                // int (0 or 1), so rewrite a recognized token before the options are read.
                if (options.contains("DsCatchUpMode")) {
                    std::string token;
                    if (nb::try_cast<std::string>(options["DsCatchUpMode"], token)) {
                        if (const auto mode = stinkytofu::parseDsCatchUpModeToken(token)) {
                            options["DsCatchUpMode"] = *mode;
                        } else {
                            std::cerr << "[StinkyTofu] WARNING: module option 'DsCatchUpMode' "
                                         "expects Manual or Auto and is ignored\n";
                            options.attr("pop")("DsCatchUpMode");
                        }
                    }
                }

                bool hasSetOptions = false;
                std::unordered_set<std::string> knownOptions;

            // Set stinky module options from valid options in the options dict
// A key that is unknown or has the wrong type is reported instead of silently ignored: a
// stale build or a typo would otherwise run an experiment without the requested option.
#define SET_MODULE_OPTION(name, type)                                  \
    knownOptions.insert(#name);                                        \
    if (options.contains(#name)) {                                     \
        if (nb::try_cast<type>(options[#name], moduleOptions.name))    \
            hasSetOptions = true;                                      \
        else                                                           \
            std::cerr << "[StinkyTofu] WARNING: module option '" #name \
                         "' has the wrong type and is ignored\n";      \
    }

#define DEBUG_SET_MODULE_OPTION(name, type)                                                  \
    if (options.contains(#name) && nb::try_cast<type>(options[#name], moduleOptions.name)) { \
        std::cout << "Setting " << #name << " to " << moduleOptions.name << std::endl;       \
        hasSetOptions = true;                                                                \
    }

                MODULE_OPTIONS_LIST(SET_MODULE_OPTION)
#define SET_MODULE_OPTION_WITH_DEFAULT(name, type, value) SET_MODULE_OPTION(name, type)
                MODULE_OPTIONS_WITH_DEFAULTS_LIST(SET_MODULE_OPTION_WITH_DEFAULT)
#undef SET_MODULE_OPTION_WITH_DEFAULT
#undef SET_MODULE_OPTION
#undef DEBUG_SET_MODULE_OPTION
                for (auto kv : options) {
                    const std::string key = nb::cast<std::string>(kv.first);
                    if (key == "WmmaBarrierCoverCycles")
                        std::cerr << "[StinkyTofu] WARNING: module option '" << key
                                  << "' was removed; a barrier issues when its threshold is met, "
                                  << "and the option is ignored\n";
                    else if (key == "WmmaQueueDepth")
                        std::cerr << "[StinkyTofu] WARNING: module option '" << key
                                  << "' was removed; the WMMA queue depth is the hardware's (5 "
                                  << "for v_wmma_scale*, 8 otherwise), and the option is ignored\n";
                    else if (isRemovedDsPacingOption(key))
                        std::cerr
                            << "[StinkyTofu] WARNING: module option '" << key
                            << "' was removed with the legacy ds_load pacing and is ignored\n";
                    else if (!knownOptions.count(key))
                        std::cerr << "[StinkyTofu] WARNING: unknown module option '" << key
                                  << "' is ignored (stale build or typo?)\n";
                }
            }

            auto stinkyModule =
                stinkytofu::toStinkyTofuModule(module, archArray, moduleName, moduleOptions);

            // Convert signature to StinkyTofu format, using the wavefrontSize passed from Python
            auto stinkySig = toStinkySignature(signature, archArray, moduleOptions.wavefrontSize);

            // Expose per-wave VGPR allocation on the Function.
            stinkyModule->getFunction().setMetaData(
                kSigTotalVgprsMetaKey,
                static_cast<uint64_t>(stinkySig->kernelDescriptor.totalVgprs));

            // And where the dispatch stops filling scalars, which tells a live-in
            // the hardware wrote from one merely read early. Absent when the
            // descriptor does not settle the line, which keeps every live-in
            // pinned.
            if (const std::optional<uint32_t> dispatchFilled =
                    stinkytofu::settledDispatchFilledSgprCount(
                        stinkySig->kernelDescriptor.numSgprPreload,
                        stinkySig->kernelDescriptor.sgprWorkGroup)) {
                stinkyModule->getFunction().setMetaData(kSigDispatchFilledSgprsMetaKey,
                                                        static_cast<uint64_t>(*dispatchFilled));
            }

            // Set optimization config
            std::array<int, 2> tt = {moduleOptions.TileA0, moduleOptions.TileB0};
            std::array<int, 2> sg = {moduleOptions.SubGroup0, moduleOptions.SubGroup1};
            std::array<int, 2> wg = {moduleOptions.WaveGroup0, moduleOptions.WaveGroup1};

            stinkySig->setOptimizationConfig(
                tt, sg, wg, moduleOptions.VectorWidthA, moduleOptions.VectorWidthB,
                moduleOptions.GlobalReadVectorWidthA, moduleOptions.GlobalReadVectorWidthB,
                moduleOptions.DirectToLdsA, moduleOptions.DirectToLdsB,
                moduleOptions.UseSgprForGRO);

            // Create and return wrapper with both
            return std::make_shared<StinkyAsmModuleWithSignature>(stinkyModule, stinkySig);
        },
        nb::arg("module"), nb::arg("arch"), nb::arg("moduleName") = "", nb::arg("signature"),
        nb::arg("options") = nb::none(),
        "Convert a rocisa.Module to a StinkyTofu StinkyAsmModule with signature support. "
        "The returned object's emitAssembly() will include both signature and instructions. "
        "Options may be passed via the 'options' dict (keys: TileA0, TileB0, TileM0, NumGRA, "
        "NumGRB, NumGRM, wavefrontSize, etc.); dict values override individual parameters.");

    // Debug-only: build the StinkyTofu logical IR for a rocisa.Module and return
    // it as text. This mirrors lowerRocisaModuleViaLogical up to the point where
    // the logical IR exists, but stops before lowering it to asm. KernelWriter
    // calls this under the ENABLE_DEBUG_STINKYTOFU_LOGICAL env var to dump the
    // logical IR the same way ENABLE_DEBUG_STINKYTOFU_ASM dumps the emitted asm.
    m.def(
        "dumpLogicalModuleText",
        [](const rocisa::Module& module, nb::object arch_obj, const std::string& moduleName,
           const std::string& archName) {
            std::array<int, 3> archArray = convertArch(arch_obj);
            const std::map<std::string, int> asmCaps = rocisa::rocIsa::getInstance().getAsmCaps();
            // Resolve archId with the concrete stepping (StinkyTofuArchName), same as
            // the real lowering and makeLogicalLeaf, so the dumped logical IR faithfully
            // represents what is lowered for arch-sensitive opcodes (and so eager-leaf
            // and lazy trees dump identically). Empty falls back to the base triple.
            const LogicalLowerCtx ctx{asmCaps, asmCap(asmCaps, "HasVgprMSB") != 0,
                                      resolveArchId(archArray, archName)};
            PyLogicalModule logical(moduleName.empty() ? module.name : moduleName);
            appendLogicalModule(logical, module, true, ctx);
            std::ostringstream oss;
            logical.dump(oss);
            return oss.str();
        },
        nb::arg("module"), nb::arg("arch"), nb::arg("moduleName") = "", nb::arg("archName") = "",
        "Build the StinkyTofu logical IR for a rocisa.Module and return it as text "
        "(debug helper for ENABLE_DEBUG_STINKYTOFU_LOGICAL). archName is the concrete "
        "stepping (StinkyTofuArchName) so the dump matches the real lowering.");

    // Lower a single freshly built rocisa instruction to StinkyTofu logical IR and
    // wrap it in a rocisa.LogicalLeaf carrier, so a codegen region can emit logical
    // IR while still handing a rocisa.Item back into the rocisa module tree. The
    // lowering reuses the exact createLogicalFromRocisa() path the lazy converter
    // runs at toStinkyTofuModule() time, so a leaf is byte-identical to converting
    // the same rocisa instruction later. asmCaps / HasVgprMSB are read from the
    // global rocIsa; archId is resolved from the caller-supplied archName so it
    // matches the lazy converter's resolveArchId(arch, moduleOptions.ArchName).
    m.def(
        "makeLogicalLeaf",
        [](const rocisa::Instruction& inst, nb::object arch_obj,
           const std::string& archName) -> std::shared_ptr<rocisa::Item> {
            const std::array<int, 3> archArray = convertArch(arch_obj);
            const std::map<std::string, int> asmCaps = rocisa::rocIsa::getInstance().getAsmCaps();
            const bool hasVgprMsb = asmCap(asmCaps, "HasVgprMSB") != 0;
            // Resolve archId with the SAME concrete stepping name the lazy converter
            // (toStinkyTofuModule / ToStinkyAsmPass) uses, so an arch-sensitive opcode
            // (e.g. MFMA/WMMA on a colliding gfx1250 stepping) lowers identically to
            // the rocisa it replaces. An empty name falls back to the base triple.
            auto archId = resolveArchId(archArray, archName);
            // Leaf-only: symbolic VGPR operands must stay unresolved (all-ones
            // placeholder) so resolveSymbolicOperands binds them positionally in the
            // lowering pipeline, instead of baking a stale index from the global
            // vgprIdx map at emission time (see g_deferLeafVgprSymbolic).
            DeferLeafVgprSymbolicGuard deferLeafVgprSymbolic;
            auto logicalInst = createLogicalFromRocisa(inst, asmCaps, hasVgprMsb, archId);
            auto leaf = std::make_shared<rocisa::LogicalLeaf>(logicalInst, rocisaClassName(inst));
            // Remember the arch this leaf was built for so LogicalLeaf::clone()
            // can rebuild an independent logical form from rocisaInst (see
            // cloneLeafDeep). archArray + archName are exactly what resolveArchId
            // keyed on above, so the rebuilt leaf is byte-identical.
            leaf->leafArch = archArray;
            leaf->leafArchName = archName;
            // Transitional: keep the rocisa instruction this leaf replaced, so
            // rocisa in-tree passes that predate the logical IR (insertDelayAlu)
            // can treat the leaf as that instruction and stay byte-identical to
            // the lazy path (see rocisa::LogicalLeaf::rocisaInst). The Python caller
            // drops its reference once this returns, so own a clone.
            //
            // W1 S3+S4 (+ SMFMA/MXMFMA follow-up): the whole matrix-mul family
            // (MFMA / SMFMA / MXMFMA) carries NO rocisaInst. Their scheduler
            // classification is fully opcode-based (LogicalLeaf::schedCategory /
            // schedExactKind / schedWeight read logical->getOpcode(); all three
            // share the MatrixMul entry in schedCategoryForOpcode, no rocisa
            // needed), and their clone is logical-native (LogicalInstruction::
            // cloneLogical + cloneSpecialData, which already deep-copy MFMAData/
            // SMFMAData/MXMFMAData, via cloneLeafDeep's no-rocisaInst branch).
            // Lowering is self-contained in ToStinkyAsmPass (generate{MFMA,SMFMA,
            // MXMFMA}Mnemonic + per-opcode getArgStr), so the leaf is a pure
            // logical node with no rocisa EMISSION bridge -- retiring rocisa
            // {MFMA,SMFMA,MXMFMA}Instruction::toString/preStr/getCode on the
            // gfx1250+non-subtile+StinkyTofu path (the rocisa classes themselves
            // stay, still used on non-gfx1250 / subtile / trial-off). The one
            // scheduler site that DOES need the raw operands -- hasDependency's
            // read/write overlap test -- is served NOT by sched_rocisa_view but
            // by the schedSrcRegs seam captured just below, so no rocisaInst is
            // needed for it. Other opcodes keep the bridge until their in-tree
            // passes likewise move onto the logical IR.
            const auto opcode = logicalInst->getOpcode();
            const bool isMatrixMul = opcode == stinkytofu::logical::MFMA ||
                                     opcode == stinkytofu::logical::SMFMA ||
                                     opcode == stinkytofu::logical::MXMFMA;
            if (!isMatrixMul) {
                leaf->rocisaInst = std::dynamic_pointer_cast<rocisa::Instruction>(inst.clone());
            } else {
                // Matrix leaf keeps NO rocisaInst (pure logical emission, see the
                // W1 S3+S4 note above). But the Python scheduler's hasDependency
                // (KernelWriter) still needs this instruction's SOURCE registers to
                // test read/write overlap against an LDS load. Capture them here
                // onto the leaf's schedSrcRegs seam -- the register-operand part of
                // the §2.3 introspection seam -- in the exact order and set the
                // scheduler read off the rocisa instruction before the flip
                // (.a, .b [, .metadata | , .mxsa, .mxsb]). Own independent clones:
                // the Python caller drops its reference to `inst` on return. These
                // are operand containers only (never the retired MFMAInstruction),
                // used solely for dependency analysis, never emission.
                auto capture = [&](const std::shared_ptr<rocisa::RegisterContainer>& r) {
                    if (r) leaf->schedSrcRegs.push_back(r->clone2());
                };
                if (const auto* m = dynamic_cast<const rocisa::MFMAInstruction*>(&inst)) {
                    capture(m->a);
                    capture(m->b);
                } else if (const auto* s = dynamic_cast<const rocisa::SMFMAInstruction*>(&inst)) {
                    capture(s->a);
                    capture(s->b);
                    capture(s->metadata);
                } else if (const auto* x = dynamic_cast<const rocisa::MXMFMAInstruction*>(&inst)) {
                    capture(x->a);
                    capture(x->b);
                    capture(x->mxsa);
                    capture(x->mxsb);
                }
            }
            // Oracle (logical-IR migration): the leaf classifies itself from its
            // own logical opcode (schedCategoryForOpcode et al.). While the rocisa
            // classes still exist, cross-check that self-classification against the
            // rocisa instruction the leaf replaces. A mismatch means the opcode is
            // missing from the table (or is one of the §10.5 non-identity cases) --
            // fail loudly with the exact opcode so the entry can be added, instead
            // of silently diverging in the scheduler. Once every flipped region's
            // opcodes are in the tables and this never fires, the oracle (and the
            // rocisa classification it checks against) can be removed.
            const std::string opName = stinkytofu::logical::getOpcodeName(logicalInst->getOpcode());
            if (leaf->schedCategory() != inst.schedCategory() ||
                leaf->schedExactKind() != inst.schedExactKind() ||
                leaf->schedWeight() != inst.schedWeight()) {
                throw std::runtime_error(
                    "LogicalLeaf scheduler-classification table disagrees with rocisa for opcode "
                    "'" +
                    opName + "' (rocisa class " + rocisaClassName(inst) +
                    "): add it to schedCategoryForOpcode/schedExactKindForOpcode/"
                    "schedWeightForOpcode (see migration doc §10.5).");
            }
            return leaf;
        },
        nb::arg("inst"), nb::arg("arch"), nb::arg("archName") = "",
        "Lower a rocisa instruction to StinkyTofu logical IR and wrap it in a "
        "rocisa.LogicalLeaf carrier (byte-identical to converting it lazily). Lets a "
        "codegen region build logical IR while still returning a rocisa.Item into the tree. "
        "archName is the concrete stepping (StinkyTofuArchName) so archId matches the lazy "
        "converter for arch-sensitive opcodes.");
}
