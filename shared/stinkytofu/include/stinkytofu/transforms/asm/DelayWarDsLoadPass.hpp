// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// DelayWarDsLoadPass: moves a ds_load away from the WMMA that still reads its destination
// (a write-after-read dependency, "War" in the name).
//
// The scheduler works block by block, so at the top of a loop stage it does not see that the
// last WMMA of the previous stage reads the VGPRs a ds_load is about to overwrite (the MXFP8
// scale registers). The hazard rules then need `s_wait_alu va_vdst(0)`, which drains the whole
// WMMA queue. This pass issues such a load `delayWmmas` WMMAs later.
//
// Runs after the scheduler and before the memory waits are inserted.

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// \p delayWmmas: WMMAs issued between the block position of such a load and its new place.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createDelayWarDsLoadPass(int delayWmmas = 12);

}  // namespace stinkytofu
