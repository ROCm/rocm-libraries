// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// WmmaInPlaceAccumulationCheckPass — diagnostic only, gfx12.5. Reports a WMMA that takes
// the previous WMMA's D through the C fast-forward path and writes it back into the same
// accumulator against its type's rule. It changes no code: switching the accumulator needs a
// free register range this pass cannot pick. Run it after scheduling so it sees the final
// WMMA order.

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

STINKYTOFU_EXPORT std::unique_ptr<Pass> createWmmaInPlaceAccumulationCheckPass();

}  // namespace stinkytofu
