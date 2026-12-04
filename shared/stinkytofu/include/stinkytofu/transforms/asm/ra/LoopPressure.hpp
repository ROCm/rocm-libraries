// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// What fills the VGPRs where a loop's pressure peaks.
//
// No colouring of a loop uses fewer registers than its peak, so lowering the
// register count means lowering that peak, and each way of doing it removes a
// different kind of value: a smaller tile removes accumulators and fragments,
// rematerialisation removes values the loop only reads, and taking a value out
// of the loop removes one the loop never touches. The kinds live at the peak say
// which of those can pay; see
// docs/developer/register-allocation.md section 12.1.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/analysis/asm/ssa/SSALiveIntervals.hpp"
#include "stinkytofu/analysis/asm/ssa/SSASlotIndexes.hpp"
#include "stinkytofu/ir/asm/ssa/StinkySSAValue.hpp"
#include "stinkytofu/support/LoopDetection.hpp"

namespace stinkytofu {

class Function;

/// What a VGPR value is to one loop. A value takes the first kind it fits, in
/// declaration order.
///
/// The three matrix roles follow merges. A merge and its inputs share a
/// register, so the load of the next trip's tile, which flows into the merge a
/// WMMA reads, is a fragment like the merge.
enum class PressureKind : uint8_t {
    /// A matrix instruction's dst, or the src2 it adds into, anywhere in the
    /// function (matrixAccumulatorSource).
    Accumulator,
    /// A matrix instruction's src0 or src1, or a v_swmmac's sparse index.
    Fragment,
    /// A matrix instruction field that selects no bank slot, such as a scale.
    Scale,
    /// Live through every block of the loop, and neither read nor written in it.
    Passenger,
    /// Defined outside the loop and read in it.
    Invariant,
    /// Defined in the loop: its temporaries, and the values it carries round.
    Local,
};

inline constexpr size_t kPressureKindCount = 6;

/// The report's name for \p kind.
STINKYTOFU_EXPORT const char* pressureKindName(PressureKind kind);

struct LoopPressure {
    const Loop* loop = nullptr;
    /// Most VGPR units live at one point of the loop's blocks.
    uint32_t peak = 0;
    /// The first point where the peak is reached, or kInvalidSlot when no
    /// VGPR is live anywhere in the loop.
    SlotIndex peakSlot = SSASlotIndexes::kInvalidSlot;
    /// The units live at peakSlot, indexed by PressureKind. They add up to
    /// peak.
    std::array<uint32_t, kPressureKindCount> byKind{};
    /// The loop's passengers, ascending. Each is live through the whole loop,
    /// so each is part of the peak.
    std::vector<SSAValueID> passengers;
};

/// One entry per loop of \p loops, in the same order.
///
/// A loop's blocks are those of its body its header reaches, the blocks a trip
/// can run: a loop entered at two points has a body that reaches back past its
/// other entry, and those blocks are left out.
///
/// Measured on \p intervals as given: pass the program's own ranges rather
/// than the ones the allocator widens for its rules, so the answer stays a
/// property of the program.
STINKYTOFU_EXPORT std::vector<LoopPressure> measureLoopPressure(const Function& function,
                                                                const SSALiveIntervals& intervals,
                                                                const std::vector<Loop>& loops);

}  // namespace stinkytofu
