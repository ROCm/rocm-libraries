// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// WmmaFlipPlacementPass: places the sign-flip XORs of WmmaHiPrec FlipNegate inside each coin's
// loop.
//
// The scheduler runs before RegionClonePass makes one loop per coin, so it places the XORs of
// both coins together and half of them are deleted later. What remains sits right up to the LDS
// barriers, where the WMMA queue should fill instead. This pass places the XORs of each loop
// again: early after their ds_load, a few per WMMA, and none in the last WMMAs before a barrier
// wait or the end of a stage.
//
// Only the XORs move. A flip may move across a stage or the back-edge; the entry of the loop then
// gets the flips it misses. s_wait_dscnt is computed again for the new order. The pass replays the
// old and the new order symbolically and leaves the loop unchanged if a VALU would see a different
// operand.
//
// Runs after RegionClonePass and before the VGPR MSB and ALU wait passes.

#include <memory>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

struct WmmaFlipPlacementOptions {
    int clearWindows = 14;   ///< WMMAs before a barrier wait / stage end without XORs; 0 = off
    int loadLeadWmmas = 10;  ///< WMMAs between the last ds_load of a tile and its first XOR
    int maxPerWindow = 3;    ///< XORs in front of one WMMA
};

STINKYTOFU_EXPORT std::unique_ptr<Pass> createWmmaFlipPlacementPass(
    WmmaFlipPlacementOptions options = {});

}  // namespace stinkytofu
