/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc.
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
// What gfx1250 requires of a register allocation. See
// docs/developer/register-allocation.md §14.

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/Types.hpp"
#include "stinkytofu/ir/asm/RegisterKey.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationConstraints.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRules.hpp"
#include "stinkytofu/transforms/asm/ra/AllocationRulesRegistry.hpp"

namespace stinkytofu {
namespace {

/// Scalar memory, as Gfx1250XnackHazardPass classifies it in getMemoryGroupKind().
bool isSMemGroup(const StinkyInstruction& inst) {
    return isSMemLoad(inst) || isSMemStore(inst) || inst.is(InstFlag::IF_SMemAtomic);
}

/// An access that can return some DWORDs and XNACK on others; one DWORD returns
/// all or nothing, hence the width test.
///
/// Mirrors `returnsMultipleDwords` in Gfx1250XnackHazardPass, which reports this
/// hazard after the fact while this rule prevents it. Keep the two in step.
bool smemCanPartiallyComplete(const StinkyInstruction& inst) {
    if (!isSMemGroup(inst)) return false;
    unsigned dwords = 0;
    for (const StinkyRegister& dest : inst.getDestRegs())
        forEachRegUnit(dest, [&](RegKey) { ++dwords; });
    return dwords > 1;
}

/// Index a \p width -DWORD scalar tuple must start on: pairs even, quads and
/// wider 4-aligned, singles anywhere.
///
/// An encoding requirement, not a preference -- the assembler rejects anything
/// else with "invalid register alignment". Widths that actually occur are
/// 1, 2, 4, 8 and 16, giving 1, 2, 4, 4, 4.
uint32_t scalarTupleAlign(uint32_t width) {
    if (width < 2) return 1;
    return width < 4 ? 2 : 4;
}

/// The source operand a matrix instruction adds into, src2, as an index into
/// its sources; none when C is not a source.
///
/// By encoding field rather than by operand number or mnemonic: the position
/// of src2 is a property of the format, and a new matrix opcode should not
/// need a rule edited. A v_swmmac has a read-write destination, which is its
/// accumulator, and its src2 is the sparse index.
std::optional<size_t> accumulatorOperand(const StinkyInstruction& inst) {
    const HwInstDesc* desc = inst.getHwInstDesc();
    if (desc == nullptr) return std::nullopt;
    std::optional<size_t> accumulator;
    size_t srcIdx = 0;
    for (const HwInstDesc::OperandFieldDesc& field : desc->operandFields) {
        if (field.isReadWrite) return std::nullopt;
        if (field.isDest) continue;
        if (field.encodeField == EncodeField::src2) accumulator = srcIdx;
        ++srcIdx;
    }
    return accumulator;
}

/// Pair a matrix destination with the accumulator it adds into.
///
/// Every WMMA is D = A*B + C, and the producer names one register range for D
/// and C so an accumulator chain occupies one tuple however long it runs. The
/// lift cannot see that: src2 is not read-write, correctly, since D and C are
/// genuinely separate values and must differ whenever C outlives the
/// instruction. So the chain arrives as a run of unrelated 8-wide values, and
/// without this the allocator has no reason to keep them in one place.
///
/// A preference rather than an AffinitySet precisely because of that "whenever".
/// Where C does outlive the instruction the two interfere, the shared register
/// is not available, and this simply goes unmet -- no test for the case is
/// needed here, because the one in placement already covers it.
void pairMatrixAccumulator(const StinkyInstruction& inst, const OperandValues& values,
                           std::vector<Preference>& preferences) {
    if (!isMatrixInstruction(inst)) return;
    const std::optional<size_t> accumulator = accumulatorOperand(inst);
    if (!accumulator.has_value()) return;

    const std::span<const SSAValueID> dest = values(0, /*isDest=*/true);
    const std::span<const SSAValueID> from = values(*accumulator, /*isDest=*/false);
    // Unit by unit, so DWORD i of the destination wants DWORD i of the
    // accumulator. Pairing only the bases would leave the rest of the tuple
    // free to drift and satisfy nothing.
    for (size_t unit = 0; unit < dest.size() && unit < from.size(); ++unit) {
        if (dest[unit] == kInvalidSSAValueID || from[unit] == kInvalidSSAValueID) continue;
        preferences.push_back({dest[unit], from[unit], 0, 1.0});
    }
}

/// Pin every VGPR operand of a matrix instruction that has an MSB slot to the
/// register the producer assigned it.
///
/// Dest and sources both: compacting otherwise packs the whole tuple, which is
/// what changes the packed MSB word. Slotless scale fields are left out. They
/// cost no s_set_vgpr_msb, and the unbankableOperands policy decides where they
/// sit: Allocate places them under the bank-0 ceiling, Hold keeps the producer's
/// register, and Auto tries one and then the other. These pins are placed
/// first and fill much of bank 0, which is how Allocate alone can run out of
/// room under the ceiling.
void pinMatrixProducerRegisters(const StinkyInstruction& inst, const OperandValues& values,
                                std::vector<SSAValueID>& pinned) {
    if (!isMatrixInstruction(inst)) return;
    forEachVgprOperandField(inst,
                            [&](const StinkyRegister& reg, size_t operand, bool isDest, int slot) {
                                if (!reg.isRegister() || reg.reg.type != RegType::V) return;
                                // A field with no MSB slot never costs an s_set_vgpr_msb, and where
                                // it may sit is the unbankableOperands policy's call: Allocate
                                // moves it under the bank ceiling, which a pin to the producer's
                                // register would forbid.
                                if (slot < 0) return;
                                for (const SSAValueID id : values(operand, isDest)) {
                                    if (id != kInvalidSSAValueID) pinned.push_back(id);
                                }
                            });
}

/// Pin only the accumulator of a matrix instruction, D in dst and C in src2, to
/// the register the producer assigned it; A and B stay free.
///
/// The accumulators are most of a GEMM's VGPRs and the epilogue reads every one
/// of them, so leaving them where the producer laid them out keeps that code as
/// written. Meant to run with ProducerShapeMatrix, which keeps each A and B tile
/// together: on its own this leaves those tiles to fall apart into one block per
/// load, which is what refuses a crowded kernel.
void pinMatrixAccumulatorRegisters(const StinkyInstruction& inst, const OperandValues& values,
                                   std::vector<SSAValueID>& pinned) {
    if (!isMatrixInstruction(inst)) return;
    forEachVgprOperandField(inst,
                            [&](const StinkyRegister& reg, size_t operand, bool isDest, int slot) {
                                if (!reg.isRegister() || reg.reg.type != RegType::V) return;
                                // The dst and src2 slots, the same fields
                                // pairMatrixAccumulator relates.
                                if (slot != 2 && slot != 3) return;
                                for (const SSAValueID id : values(operand, isDest)) {
                                    if (id != kInvalidSSAValueID) pinned.push_back(id);
                                }
                            });
}

/// Tie every value the producer put at the same unit of the same matrix operand
/// tuple, so an accumulator chain or a rotating A or B tile becomes one block --
/// the producer's shape -- while the allocator still chooses where it goes.
///
/// The lift gives every WMMA destination and every load its own value. In a
/// kernel that fills the register file those fall apart into hundreds of short
/// blocks, and no placement order fits them back together. ProducerPinMatrix
/// avoids that by fixing each one at its producer register; this keeps the
/// grouping and gives up only the position.
///
/// Keyed on the whole tuple, base and width, rather than on the register: a
/// tail loop that reads B two registers lower than the main loop would otherwise
/// chain every tile the two overlap into one block. Slotless scale fields are
/// left to the unbankableOperands policy, as in ProducerPinMatrix.
///
/// Always satisfiable: the members of a set all sat on one register in the
/// producer's colouring, which is legal, so no two are live at once.
void tieMatrixProducerShapes(const Function& function, std::vector<TupleRun>& /*tupleRuns*/,
                             std::vector<AffinitySet>& affinitySets) {
    const SSAArena& arena = function.ssaArena();
    const RegClassSet& lifted = arena.liftedClasses();
    std::map<std::tuple<uint32_t, size_t, size_t>, std::vector<SSAValueID>> byTupleUnit;
    for (const BasicBlock& block : function) {
        for (const IRBase& ir : block) {
            const auto* inst = dyn_cast<StinkyInstruction>(&ir);
            if (inst == nullptr || !inst->hasAttachedSSA() || !isMatrixInstruction(*inst)) continue;
            const OperandGroups groups = operandGroupsOf(*inst, lifted);
            forEachVgprOperandField(
                *inst, [&](const StinkyRegister& reg, size_t operand, bool isDest, int slot) {
                    if (!reg.isRegister() || reg.reg.type != RegType::V || slot < 0) return;
                    const std::span<const SSAValueID> ids = groups.at(operand, isDest);
                    if (ids.empty() || ids.front() == kInvalidSSAValueID) return;
                    const StinkySSAValue* first = arena.get(ids.front());
                    if (first == nullptr || !first->hasPhysicalBinding()) return;
                    if (first->physical().type != RegType::V) return;
                    const uint32_t base = first->physical().idx;
                    for (size_t unit = 0; unit < ids.size(); ++unit) {
                        if (ids[unit] == kInvalidSSAValueID) continue;
                        byTupleUnit[{base, ids.size(), unit}].push_back(ids[unit]);
                    }
                });
        }
    }
    for (auto& [key, ids] : byTupleUnit) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids.size() < 2) continue;
        affinitySets.push_back(AffinitySet{std::move(ids)});
    }
}

/// Keep the sources of a matrix instruction off its destination, all but an
/// accumulator the producer wrote the destination over, which stays under it.
///
/// LLVM's VOP3PInstructions.td: "Matrices A and B cannot overlap with D. C
/// cannot partially overlap with D, but it is OK for them to be the same."
/// Every VGPR source but C is read late, then: A, B, the scales of a
/// v_wmma_scale, the index of a v_swmmac. C may be all of D, unit for unit,
/// or none of it, and the allocator can only be told one of the two, so the
/// producer chooses: a C it wrote D over is tied to D, and any other is kept
/// apart like A and B. TensileLite writes every accumulator chain in place.
///
/// A v_swmmac leaves nothing to choose. Its destination is read-write, and
/// the lift already ties the value it reads there to the one it writes.
void limitMatrixOverlap(const StinkyInstruction& inst, const OperandValues& values,
                        OperandOverlap& overlap) {
    if (!isMatrixInstruction(inst)) return;
    const std::vector<StinkyRegister>& dests = inst.getDestRegs();
    if (dests.empty() || !dests.front().isRegister()) return;
    const StinkyRegister& d = dests.front();
    const std::optional<size_t> accumulator = accumulatorOperand(inst);
    const std::span<const SSAValueID> dest = values(0, /*isDest=*/true);

    forEachVgprOperandField(
        inst, [&](const StinkyRegister& reg, size_t operand, bool isDest, int /*slot*/) {
            if (isDest || !reg.isRegister() || reg.reg.type != RegType::V) return;
            const std::span<const SSAValueID> source = values(operand, /*isDest=*/false);
            const bool inPlace = operand == accumulator && reg.reg.type == d.reg.type &&
                                 reg.reg.idx == d.reg.idx && reg.reg.num == d.reg.num;
            if (inPlace) {
                for (size_t unit = 0; unit < dest.size() && unit < source.size(); ++unit) {
                    if (dest[unit] == kInvalidSSAValueID || source[unit] == kInvalidSSAValueID)
                        continue;
                    overlap.inPlace.emplace_back(dest[unit], source[unit]);
                }
                return;
            }
            for (const SSAValueID id : source) {
                if (id != kInvalidSSAValueID) overlap.readLate.push_back(id);
            }
        });
}

// A literal triple, not getArchTriple(GfxArchID::Gfx1250): this TU is compiled
// into a Gfx1250v0-only build where that enumerator does not exist, and keying
// on {12,5,0} is what gives v0 the same rules as v1.
constexpr std::array<int, 3> GFX1250_ARCH{12, 5, 0};
// gfx1251 runs the gfx1250 pipeline (Gfx1250Backend.cpp), so it needs the same rules.
constexpr std::array<int, 3> GFX1251_ARCH{12, 5, 1};

AllocationRules buildGfx1250Rules(const AsmCapsConfig& caps) {
    /// Replay re-reads the address, so an access whose destination covers its
    /// own address register has nothing left to replay from.
    ///
    /// clobbersEarly rather than forbidsBase because the hardware fact is about
    /// when the access reads versus writes; "destination and address must
    /// differ" is derived from it. That makes the destination overlap the
    /// sources dying there, which PhysRegMatrix refuses to share.
    ///
    /// Gated on a capability, not the triple: the same gfx1250 can be built
    /// either way.
    AllocationRule smemSelfOverlap;
    smemSelfOverlap.name = "SmemSelfOverlapUnderXnackReplay";
    smemSelfOverlap.description =
        "a multi-DWORD scalar memory access must not write any register its address occupies";
    // Active: the audit was silent on the producer's colouring, so this refuses
    // nothing that used to colour. What it prevents is greedy-compact reusing a
    // dead address register for the destination (register-allocation.md §14.5).
    smemSelfOverlap.status = caps.enableXnackReplay ? RuleStatus::Active : RuleStatus::Off;
    smemSelfOverlap.clobbersEarly = smemCanPartiallyComplete;

    /// An encoding requirement of every scalar tuple, not just SMEM operands,
    /// which is why it needs no instruction and no capability: the assembler
    /// rejects a misaligned SGPR tuple wherever it appears. Ungated for the same
    /// reason -- it is true of every gfx1250 module.
    AllocationRule scalarAlignment;
    scalarAlignment.name = "ScalarTupleAlignment";
    scalarAlignment.description =
        "a multi-DWORD scalar tuple must start on an index its width is aligned to";
    scalarAlignment.status = RuleStatus::Active;
    scalarAlignment.forbidsBase = [](RegType regClass, uint32_t base, uint32_t width) {
        return regClass == RegType::S && base % scalarTupleAlign(width) != 0;
    };

    /// A different requirement from the scalar one, not just a different class:
    /// a vector tuple needs 64-bit alignment at every width where a scalar tuple
    /// needs its own, so `v[2:5]` is legal and `s[2:5]` is not. Hence a separate
    /// row, which also gets it named in the shadow report. The assembler rejects
    /// an odd base with "vgpr tuples must be 64 bit aligned".
    AllocationRule vectorAlignment;
    vectorAlignment.name = "VectorTupleAlignment";
    vectorAlignment.description = "a multi-DWORD vector tuple must start on an even index";
    vectorAlignment.status = RuleStatus::Active;
    vectorAlignment.forbidsBase = [](RegType regClass, uint32_t base, uint32_t width) {
        return regClass == RegType::V && width > 1 && base % 2 != 0;
    };

    /// limitsOverlap rather than clobbersEarly, which would keep C off D too
    /// and so forbid accumulating in place.
    ///
    /// Active: the producer's colouring keeps the C half by construction, since
    /// where it put C decides how C is held, and TensileLite's gfx1250 maf
    /// kernels never put a destination on A or B. What it prevents is a
    /// colouring that does, as colourings without ProducerPinMatrix did.
    AllocationRule matrixOverlap;
    matrixOverlap.name = "MatrixDestinationOverlap";
    matrixOverlap.description =
        "a matrix destination overlaps none of its sources but its accumulator, "
        "and that one exactly";
    matrixOverlap.status = RuleStatus::Active;
    matrixOverlap.limitsOverlap = limitMatrixOverlap;

    /// Keeps an accumulator chain in one register range rather than one range
    /// per link. That lowers how many registers a WMMA-heavy kernel needs at
    /// once.
    ///
    /// Soft, so it cannot stop a kernel colouring. It can raise the high-water
    /// mark, because a destination may move up to reach its accumulator. Read
    /// pref[...] and highest= together, and pass noRule=WmmaAccumulatorReuse
    /// to measure without it.
    AllocationRule wmmaAccumulator;
    wmmaAccumulator.name = "WmmaAccumulatorReuse";
    wmmaAccumulator.description = "a matrix destination should reuse its accumulator's registers";
    wmmaAccumulator.status = RuleStatus::Off;
    wmmaAccumulator.satisfiedBy = [](RegKey d, RegKey c) { return d == c; };
    wmmaAccumulator.addPreferences = pairMatrixAccumulator;

    /// Leave matrix VGPR operands where the producer put them. Packing them
    /// can add extra s_set_vgpr_msb. Hard, so this wins over WmmaAccumulatorReuse
    /// when dest and C were assigned different registers.
    AllocationRule producerPin;
    producerPin.name = "ProducerPinMatrix";
    producerPin.description =
        "VGPR operands of a matrix instruction keep the registers the producer assigned";
    producerPin.status = RuleStatus::Active;
    producerPin.role = MatrixRole::Pin;
    producerPin.pinToProducer = pinMatrixProducerRegisters;

    /// Keep each group of matrix operand values the producer laid out on one
    /// register tuple -- an accumulator chain, a rotating A or B tile -- on one
    /// tuple still, without fixing which. The alternative to ProducerPinMatrix
    /// that leaves banks to the allocator; opt in with matrix=shape.
    AllocationRule producerShape;
    producerShape.name = "ProducerShapeMatrix";
    producerShape.description =
        "matrix operand values the producer put on one register tuple share one tuple";
    producerShape.status = RuleStatus::Off;
    producerShape.role = MatrixRole::Shape;
    producerShape.addRelations = tieMatrixProducerShapes;

    /// The middle ground: accumulators stay where the producer put them and
    /// ProducerShapeMatrix keeps A and B together while they move. Opt in with
    /// matrix=accumulators.
    AllocationRule producerPinAccumulator;
    producerPinAccumulator.name = "ProducerPinAccumulator";
    producerPinAccumulator.description =
        "accumulator operands of a matrix instruction keep the registers the producer assigned";
    producerPinAccumulator.status = RuleStatus::Off;
    producerPinAccumulator.role = MatrixRole::PinAccumulator;
    producerPinAccumulator.pinToProducer = pinMatrixAccumulatorRegisters;

    return AllocationRules({smemSelfOverlap, scalarAlignment, vectorAlignment, matrixOverlap,
                            wmmaAccumulator, producerPin, producerShape, producerPinAccumulator});
}

struct Gfx1250RulesRegistrar {
    Gfx1250RulesRegistrar() {
        AllocationRulesRegistry::setArch(GFX1250_ARCH, buildGfx1250Rules);
        AllocationRulesRegistry::setArch(GFX1251_ARCH, buildGfx1250Rules);
    }
};
static Gfx1250RulesRegistrar s_gfx1250RulesRegistrar;

}  // namespace

void anchorGfx1250AllocationRules() {}  // NOLINT(misc-use-internal-linkage)

}  // namespace stinkytofu
