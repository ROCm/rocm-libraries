// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// Epilogue store-sink pass (msb/xcnt-aware). Sinks each global-write buffer_store as
/// late as legal so InsertWaitAluPass emits a graduated va_vdst(N) instead of a
/// full va_vdst(0) drain. Movement only; runs before InsertVgprMsb/InsertWaitAlu.
/// Only pays off under expert schedule mode2.
///
/// targetValu (typical 4-16, 0 = disabled): max VALU a store sinks past. Bounded
/// by block size; out-of-range values just no-op, they do not misbehave.
///
/// maxStoreGroupSize (0/1 = off, else 2-8): pack up to N adjacent stores so one
/// s_wait_xcnt drain covers a group instead of one per store. An upper bound —
/// a group ends early when the next store cannot hop what separates it.
///
/// avoidMsbXcntDrain: land a store only where InsertVgprMsb puts no
/// s_set_vgpr_msb right behind it (the next instruction is memory, needs no bank
/// word, or needs the store's), since Gfx1250XnackHazardPass drains XCNT before
/// such a setter. The sink may cross setters to get there, past targetValu if
/// its current spot would drain, but never crosses another memory instruction
/// (grouping still may, as without the guard). The prediction is conservative:
/// it can miss a clean spot, never claim a wrong one. Only active when xnack
/// replay is on; without it no drain is emitted.
struct EpilogueStoreSinkOptions {
    unsigned targetValu = 10;
    unsigned maxStoreGroupSize = 4;
    bool avoidMsbXcntDrain = true;
};

STINKYTOFU_EXPORT std::unique_ptr<Pass> createEpilogueStoreSinkPass(
    EpilogueStoreSinkOptions options = {});

}  // namespace stinkytofu
