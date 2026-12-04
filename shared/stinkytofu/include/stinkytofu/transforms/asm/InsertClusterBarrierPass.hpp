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
#pragma once

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {

namespace cluster_barrier {

/// Single toggle for Rule 3 cross-loop hoisting (0 = off, 1 = on).
///
/// To enable cross-loop in the pass **and** compile the cross-loop unit tests,
/// set this macro to 1 and rebuild (rocisa / stinkytofu and `unit_tests`). The
/// tests gate on the same `STINKY_KRULE3_CROSS_LOOP` via `IF_RULE3_CROSS_LOOP`
/// in tests/unit/TestHelpers.hpp — there is no separate UT define; pass and
/// tests must stay in sync.
///
/// `kRule3CrossLoop` mirrors this macro for runtime `if` checks. `#if
/// STINKY_KRULE3_CROSS_LOOP` in tests reads the same value. The preprocessor
/// cannot use `constexpr`, so change this macro (not `kRule3CrossLoop`).
#ifndef STINKY_KRULE3_CROSS_LOOP
#define STINKY_KRULE3_CROSS_LOOP 0
#endif

/// Gate for Rule 3 hoisting and scheduler live-out SCC lead.
#if STINKY_KRULE3_CROSS_LOOP
inline constexpr bool kRule3CrossLoop = true;
#else
inline constexpr bool kRule3CrossLoop = false;
#endif

}  // namespace cluster_barrier

class Pass;

/// \p streamKMulticast and \p pgrValue only enable the Rule 3 producer-side
/// tensor drain for StreamK cluster multicast at PrefetchGlobalRead >= 2.
/// \p rule3SignalLeadCycles controls how far ahead of its wait the Rule 3
/// signal is targeted; 0 co-locates them.
/// \p splitWaveLoop duplicates each Rule 3 loop. Wave 0 falls into the original
/// body and posts a bare cluster signal; every other wave takes the copy, which
/// keeps the wait and omits the signal. Off by default.
/// \p reduceClusterBarrierPerLoop emits Rule 3 on the first trigger of each
/// enclosing loop, then permits another handshake after each 2000 estimated
/// cycles in a long fall-through loop body. Nearby HalfPLR /
/// ExpandPointerSwap copies still share one handshake. Off handshakes every
/// loop trigger. The backend passes the resolved knob; this default is the
/// static fallback.
/// A Rule 3 or pre-loop cluster signal that lands right behind an `s_wait_dscnt`
/// run goes in front of that run, so the drain stays next to the instruction it
/// was inserted for.
/// \p signalCmpLead places the WaveIdx `s_cmp` of a gated cluster signal
/// immediately after a matrix instruction, leaving up to two WMMAs between it
/// and the `s_cbranch` / signal / label at the anchor. The furthest safe spot
/// in that window is used; a nearer one is the fallback when the further span
/// touches SCC. Off by default: the four instructions stay consecutive at the
/// anchor.
/// \p signalCleanWindow moves a Rule 3 gated signal's `s_cbranch` / signal / label in front of the
/// nearest matrix instruction whose window holds nothing else (`s_set_vgpr_msb` aside), within
/// four WMMA windows either way, in the same segment and ahead of the wait; the earlier spot wins a
/// tie. The WaveIdx `s_cmp` is placed relative to the moved anchor. Off by default.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertClusterBarrierPass(
    bool streamKMulticast = false, int pgrValue = 1, int rule3SignalLeadCycles = 100,
    bool splitWaveLoop = false, bool reduceClusterBarrierPerLoop = false,
    bool signalCmpLead = false, bool signalCleanWindow = false);

}  // namespace stinkytofu
