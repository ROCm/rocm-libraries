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

#include "stinkytofu/transforms/logical/LowerLogicalModulePipeline.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include "stinkytofu/bindings/python/LogicalModule.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/core/Types.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/ToolchainCaps.hpp"
#include "stinkytofu/ir/asm/AsmSetSymbolMap.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/logical/LogicalInstructions.hpp"
#include "stinkytofu/pipeline/BackendRegistry.hpp"
#include "stinkytofu/transforms/logical/CompositeInstructionLoweringPass.hpp"
#include "stinkytofu/transforms/logical/LogicalPeepholePass.hpp"
#include "stinkytofu/transforms/logical/ToStinkyAsmPass.hpp"

namespace stinkytofu {

namespace {

// rocISA resets its SGPR graph for legacy _SWaitCnt / _SWaitCntVscnt, not for
// separate load/store/DS/KM waits. A legacy wait can legalize to the same opcode
// as a split wait, so consult the original wait data when it is available.
bool isSgprDedupWaitBoundary(const StinkyInstruction& inst) {
    if (!isWaitCnt(inst)) return false;
    if (const auto* wait = inst.getModifier<SWaitCntData>()) return !wait->splitCounterWait;
    return inst.getUnifiedOpcode() == GFX::s_waitcnt;
}

// Logical lowering is the only dedup stage on this route. Work after spelling
// symbolic SGPRs as physical indices so it makes the same decisions for both
// native instructions and eager leaves. Direct conversion still uses rocISA's
// own graph pass.
void removeDuplicateSgprAssignment(Function& func) {
    struct Assignment {
        StinkyRegister value;
        size_t sourceVersion;
    };
    std::unordered_map<uint32_t, Assignment> assignValue;
    std::unordered_map<uint32_t, size_t> writeVersion;

    auto reset = [&] {
        assignValue.clear();
        writeVersion.clear();
    };
    auto isSgpr = [](const StinkyRegister& r) {
        return r.isRegister() && r.reg.type == RegType::S;
    };
    auto knownLane = [&](const StinkyRegister& r) {
        return isSgpr(r) && r.reg.num == 1 && !r.isVirtualReg();
    };

    auto invalidateLanes = [&](const StinkyRegister& r) {
        if (!isSgpr(r)) return;
        if (r.isVirtualReg()) {
            // Includes unresolved .set names (the all-ones index). An unknown
            // write can clobber any tracked lane; do not delete a restore.
            reset();
            return;
        }
        for (uint32_t k = 0; k < r.reg.num; ++k) {
            assignValue.erase(r.reg.idx + k);
            ++writeVersion[r.reg.idx + k];
        }
    };

    for (BasicBlock& bb : func) {
        for (auto it = bb.begin(); it != bb.end();) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) {
                // A symbolic immediate can change value after a .set. Numeric
                // immediates and resolved register indices are not affected.
                const auto* dir = dyn_cast<AsmDirective>(it.getNodePtr());
                if (dir && dir->kind == AsmDirectiveKind::SET) {
                    for (auto held = assignValue.begin(); held != assignValue.end();) {
                        if (held->second.value.dataType == StinkyRegister::Type::LiteralString)
                            held = assignValue.erase(held);
                        else
                            ++held;
                    }
                }
                ++it;
                continue;
            }

            if (isBranch(*inst) || isCall(*inst) || isLabel(*inst) ||
                isSgprDedupWaitBoundary(*inst)) {
                reset();
                ++it;
                continue;
            }

            if (inst->getModifier<NoSgprDedupData>()) {
                // rocISA marks all SGPR operands of a NoOpt instruction as
                // resets, even read-only operands. Preserve the instruction.
                for (const auto& reg : inst->getDestRegs()) invalidateLanes(reg);
                for (const auto& reg : inst->getSrcRegs()) invalidateLanes(reg);
                ++it;
                continue;
            }

            if (inst->getUnifiedOpcode() == GFX::s_mov_b32 && inst->getNumDestRegs() >= 1 &&
                inst->getNumSrcRegs() >= 1) {
                // Copy operands out before any erase below invalidates `inst`.
                const StinkyRegister dst = inst->getDestReg(0);
                const StinkyRegister src = inst->getSrcReg(0);
                const bool sgprSource = knownLane(src);
                const size_t sourceVersion = sgprSource ? writeVersion[src.reg.idx] : 0;
                const bool trackable =
                    knownLane(dst) && (sgprSource || (src.isValid() && !src.isRegister()));

                if (trackable) {
                    const auto held = assignValue.find(dst.reg.idx);
                    if (held != assignValue.end() && held->second.value == src &&
                        held->second.sourceVersion == sourceVersion) {
                        // Lane already holds this exact value: drop the duplicate move.
                        const CommentData* c = inst->getModifier<CommentData>();
                        if (c != nullptr && !c->comment.empty()) {
                            AsmDirective* dir = IRBase::createIR<AsmDirective>();
                            dir->kind = AsmDirectiveKind::TEXTBLOCK;
                            // Byte-for-byte the rocisa slash50(comment + " (dup assign opt.)").
                            dir->value = std::string(50, ' ') + " // " + c->comment +
                                         " (dup assign opt.)" + "\n";
                            bb.insertIR(it, dir);
                        }
                        it = bb.eraseIR(it);
                        if (sgprSource) assignValue[src.reg.idx] = {src, sourceVersion};
                        continue;
                    }
                }
                invalidateLanes(dst);
                if (trackable) assignValue[dst.reg.idx] = {src, sourceVersion};
                if (sgprSource) {
                    // Track the source lane like the native graph, but only
                    // reuse a register copy while its source has not changed.
                    assignValue[src.reg.idx] = {src, writeVersion[src.reg.idx]};
                }
                ++it;
                continue;
            }

            // Any other instruction writing an sgpr makes those lanes unknown.
            for (const StinkyRegister& d : inst->getDestRegs()) invalidateLanes(d);
            ++it;
        }
    }
}

// gfx1250 logical-IR migration (Phase 4): asm-layer port of KernelWriter's
// remapMXScaleInterleave (KernelWriter.py). MXScaleVgprInterleave lays the MXSA
// and MXSB scale VGPRs on disjoint banks: every scale reference that lands in
// piece k > 0 of its block must point at that piece's own symbol
// (vgprValuMXS<tc>_X*_I*_P<k>) instead of the shared BASE symbol + a large
// offset. The Python pass does this operand rewrite on the rocisa tree; a logical
// leaf (MXMFMA, packs) converted eagerly was built before it ran, so its scale
// operands still read the BASE symbol. This reproduces the rewrite on the lowered
// asm operands.
//
// `planSerialized` is "<base>=<pieceSize>;..." (KernelWriter serializes one entry
// per interleaved MXS block, base name WITHOUT the "vgpr" prefix). A scale operand
// carries the full symbolic name "vgprValuMXSA_X0_I0+<off>" (rocisa
// RegName::toString concatenates every offset as "+N"); strip "vgpr", split the
// base off the first '+', sum the offsets, then k,local = divmod(off, pieceSize)
// and -- for k > 0 -- rename to "vgprValuMXSA_X0_I0_P<k>+<local>", byte-for-byte
// what the Python pass + rocisa conversion produce on the lazy path. Piece 0 keeps
// the base symbol, and an already-remapped "..._P<k>" name (lazy path, or a second
// run) is not a known base, so both are left untouched -- the pass is idempotent.
void remapMxScaleInterleaveSymbols(Function& func, const std::string& planSerialized) {
    if (planSerialized.empty()) return;

    std::unordered_map<std::string, int> pieceByBase;
    for (size_t i = 0; i < planSerialized.size();) {
        size_t semi = planSerialized.find(';', i);
        if (semi == std::string::npos) semi = planSerialized.size();
        const std::string entry = planSerialized.substr(i, semi - i);
        i = semi + 1;
        const size_t eq = entry.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        const int size = std::atoi(entry.c_str() + eq + 1);
        if (size > 0) pieceByBase[entry.substr(0, eq)] = size;
    }
    if (pieceByBase.empty()) return;

    // Rewrite one operand, or return nullopt when it is not an interleaved MXS
    // scale reference that lands in piece k > 0.
    auto remapOperand = [&](const StinkyRegister& reg) -> std::optional<StinkyRegister> {
        if (!reg.isRegister() || !reg.hasSymbolicName()) return std::nullopt;
        const std::string sym = reg.getSymbolicName();  // "vgprValuMXSA_X0_I0+4"
        static const std::string kPrefix = "vgpr";
        if (sym.compare(0, kPrefix.size(), kPrefix) != 0) return std::nullopt;
        const std::string body = sym.substr(kPrefix.size());
        const size_t firstPlus = body.find('+');
        const std::string base =
            (firstPlus == std::string::npos) ? body : body.substr(0, firstPlus);
        auto it = pieceByBase.find(base);
        if (it == pieceByBase.end()) return std::nullopt;  // not interleaved, or already "..._P<k>"
        const int size = it->second;
        int offset = 0;
        for (size_t p = firstPlus; p != std::string::npos && p < body.size();) {
            const size_t next = body.find('+', p + 1);
            offset += std::atoi(body.c_str() + p + 1);
            p = next;
        }
        const int num = reg.reg.num > 0 ? static_cast<int>(reg.reg.num) : 1;
        const int k = offset / size;
        const int local = offset % size;
        // A reference must stay inside one piece (mirror of the Python assert).
        if (local + num > size) {
            std::cerr << "logical-IR migration: MXScaleVgprInterleave reference crosses a " << size
                      << "-VGPR piece: " << sym << "\n";
            std::abort();
        }
        if (k == 0) return std::nullopt;  // piece 0 keeps the base symbol, as in Python.
        StinkyRegister updated = reg;
        updated.setSymbolicName(kPrefix + base + "_P" + std::to_string(k) + "+" +
                                std::to_string(local));
        return updated;
    };

    for (BasicBlock& bb : func) {
        for (IRBase& ir : bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr) continue;
            for (size_t o = 0; o < inst->getNumDestRegs(); ++o)
                if (auto up = remapOperand(inst->getDestRegs()[o])) inst->setDestReg(o, *up);
            for (size_t o = 0; o < inst->getNumSrcRegs(); ++o)
                if (auto up = remapOperand(inst->getSrcRegs()[o])) inst->setSrcReg(o, *up);
        }
    }
}

}  // namespace

void runLogicalLoweringPipeline(Function& func, const GemmTileConfig& config,
                                const AsmCapsConfig& caps, bool removeDupAssign,
                                const std::string& mxScaleInterleavePlan) {
    PassManager pm;
    pm.setGemmTileConfig(config);
    pm.setAsmCapsConfig(caps);
    // gfx1250 logical-IR migration (Phase 4, stage 2): run the high-level peephole
    // on the still-logical IR, restricted to ONLY the faithful activation fusion
    // families (createLogicalPeepholePass filters createAllPatterns() by name), so
    // the more aggressive patterns stay dormant. On the trial path the Python side
    // (Activation.postProcess) now SKIPS CombineInstructions and ConvertCoeffToHex
    // for composite activations, handing both to this pipeline: the faithful
    // patterns reproduce FuseInstruction (sequence-aware, on the in-place self-ops)
    // and convertExpCoeffToHex reproduces ConvertCoeffToHex (fold-then-hex order).
    // The result is byte-identical to the pure-rocisa baseline.
    pm.addPass(
        createLogicalPeepholePass({"ActivationFaithfulAddFMA_F32", "ActivationFaithfulAddFMA_F16",
                                   "ActivationFaithfulMulMul_F32", "ActivationFaithfulMulMul_F16"},
                                  /*convertExpCoeffToHex=*/true));
    pm.addPass(createCompositeInstructionLoweringPass());
    pm.addPass(createToStinkyAsmPass());
    pm.run(func);

    // gfx1250 logical-IR migration (Phase 4): asm-layer port of KernelWriter's
    // in-path remapMXScaleInterleave. On the native/lazy path that pass runs on
    // the rocisa tree (in Python, before conversion) and rewrites every MXS scale
    // operand's symbolic name to its interleave piece; an eagerly-converted
    // logical leaf was built BEFORE that pass, so its scale operands still carry
    // the base symbol. Re-run the identical rewrite here, over the whole asm
    // function once operands are concrete, so the leaf path matches the Python
    // path. Must run BEFORE resolveSymbolicOperands so the deferred (-1) leaf
    // index is resolved from the piece symbol. Empty plan (non-interleave kernel)
    // => no-op, leaving every other kernel byte-identical.
    remapMxScaleInterleaveSymbols(func, mxScaleInterleavePlan);

    // gfx1250 logical-IR migration (Step A): now that ToStinkyAsmPass has lowered
    // the function to asm-form StinkyInstructions, resolve symbolic SGPR operand
    // names to their physical `.set` index -- the logical-layer counterpart of
    // rocisa's convertTextVariablesToRegisters, which runs on the rocisa tree
    // before toStinkyTofuModule on the native path. A mixed-tree logical leaf is
    // converted from rocisa eagerly at build time -- before that rocisa pass --
    // so its named SGPR operands still carry the unresolved placeholder index and
    // would otherwise emit as s[sgprName] instead of sN. Scoped to that
    // placeholder (resolveUnresolvedSentinel), so native operands (already
    // resolved) and real virtual registers are untouched: for a kernel with no
    // logical leaves this changes nothing, keeping the native path byte-identical.
    std::vector<SymbolicOperandFix> symbolicFixes;
    resolveSymbolicOperands(func, symbolicFixes, /*resolveUnresolvedSentinel=*/true);

    // Dedup after resolveSymbolicOperands, mirroring the native pass order.
    // The writer defers native dedup when selecting logical lowering.
    if (removeDupAssign) removeDuplicateSgprAssignment(func);
}

namespace {

GemmTileConfig configFromOptions(std::array<int, 3> arch,
                                 const StinkyAsmModule::ModuleOptions& opts) {
    GemmTileConfig cfg;
    cfg.arch = arch;
    // Carry the concrete stepping identity so ToStinkyAsmPass can disambiguate
    // steppings that share an ISA triple (e.g. gfx1250 vs gfx1250v0) and select
    // the matching per-arch cost table, mirroring rocisa's toStinkyTofuModule.
    cfg.archName = opts.ArchName;
    cfg.TileA0 = static_cast<uint32_t>(opts.TileA0);
    cfg.TileB0 = static_cast<uint32_t>(opts.TileB0);
    cfg.TileM0 = static_cast<uint32_t>(opts.TileM0);
    cfg.NumGRA = opts.NumGRA;
    cfg.NumGRB = opts.NumGRB;
    cfg.NumGRM = opts.NumGRM;
    cfg.NumWaves = opts.numWaves();
    return cfg;
}

// Mirror of Backend::configurePassManager(): take the explicitly requested mode
// when TensileLite forwarded rocisa's asmCaps, else auto-probe via comgr. The
// asm-side pipeline derives its caps this way, and ToStinkyAsmPass must see the
// same verdict or a split ds_* half crossing a VGPR MSB bank loses its offset.
AsmCapsConfig capsFromOptions(std::array<int, 3> arch, const StinkyAsmModule::ModuleOptions& opts) {
    auto msbVal = opts.VgprMsbMode;
    if (msbVal < 0 || msbVal > static_cast<int>(VgprMsbMode::Msb16)) msbVal = 0;

    AsmCapsConfig caps;
    caps.vgprMsbMode = static_cast<VgprMsbMode>(msbVal);
    if (caps.vgprMsbMode == VgprMsbMode::None) {
        caps = ToolchainCaps::probe(resolveArchId(arch, opts.ArchName));
    }
    caps.requiresXCntForVolatileVMEM = opts.RequiresXCntForVolatileVMEM;
    caps.enableXnackReplay = opts.EnableXnackReplay;
    caps.requiresVNopAfterTensorOp = opts.RequiresVNopAfterTensorOp;

    // gfx1250 logical-IR migration (W1): the MFMA/WMMA-family caps the
    // rocisa->logical converter used to read directly off the rocisa asmCaps map.
    // KernelWriter forwards the same bits through ModuleOptions so ToStinkyAsmPass
    // can re-derive the MFMA mnemonic / scale-operand / matrix-fmt verdicts.
    caps.hasMFMA = opts.HasMFMA != 0;
    caps.hasWMMA_V1 = opts.HasWMMA_V1 != 0;
    caps.hasWMMA_V3 = opts.HasWMMA_V3 != 0;
    caps.hasWMMA_f8f6f4 = opts.HasWMMA_f8f6f4 != 0;
    // Not an isaVersion fact: the v0/strict stepping shares ISA (12,5,0) with base
    // gfx1250, so it can only be told apart by the build arch name -- the same
    // signal KernelWriter uses to drive rocIsa::setForceScaledWMMA.
    caps.forceScaledWMMA = (opts.ArchName == "gfx1250-strict");
    return caps;
}

}  // anonymous namespace

std::shared_ptr<StinkyAsmModule> lowerLogicalModuleToAsm(
    PyLogicalModule& module, std::array<int, 3> arch,
    const StinkyAsmModule::ModuleOptions& moduleOptions) {
    auto asmModule = std::make_shared<StinkyAsmModule>(module.getName(), arch, moduleOptions);

    // Register instruction groups from the target backend's pipeline.
    if (auto* pipeline = BackendRegistry::getArchPipeline(arch)) {
        for (const auto& groupName : pipeline->groupNames) {
            asmModule->addGroup(groupName);
        }
    }

    Function& func = asmModule->getFunction();
    BasicBlock* entryBB = func.getEntryBlock();
    assert(entryBB && "StinkyAsmModule must have an entry basic block");

    // Honor the concrete stepping identity (ModuleOptions.ArchName) when the two
    // steppings share an ISA triple (gfx1250 vs gfx1250v0), so the emitted asm
    // uses the correct per-arch cost table -- matching rocisa's toStinkyTofuModule.
    GfxArchID archId = resolveArchId(arch, moduleOptions.ArchName);

    {
        const auto& instructions = module.getInstructions();
        const auto& directives = module.getSetDirectives();
        const auto& conditionalDirectives = module.getConditionalDirectives();
        const auto& labels = module.getLabels();
        const auto& textBlocks = module.getTextBlocks();
        const auto& groupMarkers = module.getGroupMarkers();
        const auto& callableMarkers = module.getCallableMarkers();
        size_t dirIdx = 0;
        size_t condIdx = 0;
        size_t lblIdx = 0;
        size_t tbIdx = 0;
        size_t gmIdx = 0;
        size_t cmIdx = 0;

        // Active group names stack — tracks which groups the current
        // instruction position is inside.  Only groups that are also
        // registered (via addGroup above) will actually be updated.
        std::vector<std::string> activeGroups;
        std::vector<std::string> entryActiveGroups;
        std::string currentCallableName;

        BasicBlock* currentBB = entryBB;
        auto irBuilder = std::make_unique<AsmIRBuilder>(*currentBB, archId);
        std::vector<std::unique_ptr<PyLogicalFunction>> pyFunctions;
        pyFunctions.push_back(std::make_unique<PyLogicalFunction>(&func));

        // Process group markers whose position/order are eligible at the
        // current emission point.  Group markers toggle the active-group
        // stack but do not emit IR.
        auto processGroupMarkers = [&](size_t pos, size_t maxOrder) {
            while (gmIdx < groupMarkers.size() && groupMarkers[gmIdx].position <= pos &&
                   groupMarkers[gmIdx].order < maxOrder) {
                if (groupMarkers[gmIdx].isBegin) {
                    activeGroups.push_back(groupMarkers[gmIdx].name);
                } else {
                    auto it = std::find(activeGroups.rbegin(), activeGroups.rend(),
                                        groupMarkers[gmIdx].name);
                    if (it != activeGroups.rend()) {
                        activeGroups.erase(std::next(it).base());
                    }
                }
                ++gmIdx;
            }
        };

        // Build the pointer vector for updateInstructionGroups from active groups.
        auto buildGroupPtrs = [&]() -> std::vector<const std::string*> {
            std::vector<const std::string*> ptrs;
            ptrs.reserve(activeGroups.size());
            for (auto& g : activeGroups) {
                ptrs.push_back(&g);
            }
            return ptrs;
        };

        auto emitNextItem = [&](int type) {
            const auto instsCountBefore = currentBB->size();
            switch (type) {
                case 0: {
                    AsmDirective* dir = IRBase::createIR<AsmDirective>();
                    dir->kind = AsmDirectiveKind::SET;
                    dir->name = ".set";
                    dir->symbol = directives[dirIdx].symbol;
                    dir->value = directives[dirIdx].value;
                    currentBB->appendIR(dir);
                    ++dirIdx;
                    break;
                }
                case 1: {
                    StinkyInstruction* labelInst =
                        irBuilder->createLabel(labels[lblIdx].labelName, labels[lblIdx].alignment);
                    if (!labels[lblIdx].comment.empty()) {
                        labelInst->addModifier<CommentData>(CommentData{labels[lblIdx].comment});
                    }
                    ++lblIdx;
                    break;
                }
                case 2: {
                    AsmDirective* dir = IRBase::createIR<AsmDirective>();
                    dir->kind = AsmDirectiveKind::TEXTBLOCK;
                    dir->value = textBlocks[tbIdx].text;
                    currentBB->appendIR(dir);
                    ++tbIdx;
                    break;
                }
                case 3: {
                    const auto& marker = callableMarkers[cmIdx++];
                    if (marker.isBegin) {
                        assert(currentBB == entryBB && "nested callable functions are unsupported");
                        irBuilder->createFunctionAsmPlacementMarker(marker.name);
                        asmModule->updateInstructionGroups(buildGroupPtrs(), instsCountBefore);
                        entryActiveGroups = activeGroups;
                        activeGroups.clear();
                        currentCallableName = marker.name;
                        Function& callable = asmModule->createFunction(marker.name, true);
                        currentBB = callable.getEntryBlock();
                        assert(currentBB && "callable Function must have an entry basic block");
                        pyFunctions.push_back(std::make_unique<PyLogicalFunction>(&callable));
                        irBuilder = std::make_unique<AsmIRBuilder>(*currentBB, archId);
                    } else {
                        assert(currentBB != entryBB &&
                               "callable end marker without a begin marker");
                        assert(marker.name == currentCallableName &&
                               "mismatched callable end marker");
                        currentBB = entryBB;
                        activeGroups = entryActiveGroups;
                        entryActiveGroups.clear();
                        currentCallableName.clear();
                        irBuilder = std::make_unique<AsmIRBuilder>(*currentBB, archId);
                    }
                    return;
                }
                case 4: {
                    const auto& entry = conditionalDirectives[condIdx++];
                    AsmDirective* dir = IRBase::createIR<AsmDirective>();
                    if (entry.kind == ConditionalDirectiveKind::IF) {
                        dir->kind = AsmDirectiveKind::IF;
                        dir->name = ".if";
                        dir->condition = entry.payload;
                    } else {
                        dir->kind = AsmDirectiveKind::ENDIF;
                        dir->name = ".endif";
                        dir->comment = entry.payload;
                    }
                    currentBB->appendIR(dir);
                    break;
                }
                default:
                    break;
            }
            if (currentBB == entryBB) {
                asmModule->updateInstructionGroups(buildGroupPtrs(), instsCountBefore);
            }
        };

        auto emitItemsAtPosition = [&](size_t pos) {
            while (true) {
                size_t bestOrder = SIZE_MAX;
                int bestType = -1;

                if (dirIdx < directives.size() && directives[dirIdx].position <= pos &&
                    directives[dirIdx].order < bestOrder) {
                    bestOrder = directives[dirIdx].order;
                    bestType = 0;
                }
                if (lblIdx < labels.size() && labels[lblIdx].position <= pos &&
                    labels[lblIdx].order < bestOrder) {
                    bestOrder = labels[lblIdx].order;
                    bestType = 1;
                }
                if (tbIdx < textBlocks.size() && textBlocks[tbIdx].position <= pos &&
                    textBlocks[tbIdx].order < bestOrder) {
                    bestOrder = textBlocks[tbIdx].order;
                    bestType = 2;
                }
                if (cmIdx < callableMarkers.size() && callableMarkers[cmIdx].position <= pos &&
                    callableMarkers[cmIdx].order < bestOrder) {
                    bestOrder = callableMarkers[cmIdx].order;
                    bestType = 3;
                }
                if (condIdx < conditionalDirectives.size() &&
                    conditionalDirectives[condIdx].position <= pos &&
                    conditionalDirectives[condIdx].order < bestOrder) {
                    bestOrder = conditionalDirectives[condIdx].order;
                    bestType = 4;
                }

                if (bestType == -1) break;
                // Process any group markers that precede this item.
                processGroupMarkers(pos, bestOrder);
                emitNextItem(bestType);
            }
        };

        for (size_t i = 0; i < instructions.size(); ++i) {
            emitItemsAtPosition(i);
            // Process group markers at this instruction position.
            processGroupMarkers(i, SIZE_MAX);

            auto* instruction = instructions[i].get();
            // An intrusive node can occupy only one position. Lower a reused
            // leaf at each occurrence so its writes see the surrounding .set
            // bindings rather than moving the first occurrence to the last.
            if (instruction->isInList()) instruction = instruction->cloneLogical();

            // An instruction inside the noDsSpread group keeps that fact on its asm form (see
            // NoDsSpreadData); the group is a nested rocisa Module, not a stored range.
            instruction->noDsSpread = std::find(activeGroups.begin(), activeGroups.end(),
                                                kNoDsSpreadGroupName) != activeGroups.end();
            const auto instsCountBefore = currentBB->size();
            currentBB->appendIR(instruction);
            if (currentBB == entryBB) {
                asmModule->updateInstructionGroups(buildGroupPtrs(), instsCountBefore);
            }
        }
        // Trailing items (after all instructions)
        emitItemsAtPosition(SIZE_MAX);
        // Process any remaining group markers.
        processGroupMarkers(SIZE_MAX, SIZE_MAX);

        // Debug: report instruction group ranges after population.
        if (std::getenv("DEBUG_STINKY_GROUPS")) {
            auto* pipeline = BackendRegistry::getArchPipeline(arch);
            if (pipeline) {
                std::cerr << "[DEBUG_STINKY_GROUPS] Instruction groups after population:\n";
                for (const auto& groupName : pipeline->groupNames) {
                    auto range = asmModule->findGroupRange(groupName);
                    if (range) {
                        size_t count = 0;
                        for (auto it = range->first; it != range->second; ++it) ++count;
                        ++count;  // include last
                        std::cerr << "  " << groupName << ": populated (" << count
                                  << " instructions)\n";
                    } else {
                        std::cerr << "  " << groupName << ": EMPTY (no range)\n";
                    }
                }
                std::cerr << "  Total BB size: " << entryBB->size() << "\n";
            }
        }

        assert(currentBB == entryBB && "unterminated callable function body");
        const GemmTileConfig loweringConfig = configFromOptions(arch, moduleOptions);
        const AsmCapsConfig loweringCaps = capsFromOptions(arch, moduleOptions);
        for (Function* function : asmModule->getFunctions()) {
            runLogicalLoweringPipeline(*function, loweringConfig, loweringCaps,
                                       moduleOptions.RemoveDupAssign,
                                       moduleOptions.MxScaleInterleavePlan);
        }
    }

    return asmModule;
}

}  // namespace stinkytofu
