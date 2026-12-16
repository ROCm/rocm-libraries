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
#include <optional>
#include <string>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Function;
class Pass;

/// Creates a pass that inserts s_set_vgpr_msb instructions before VOP instructions
/// whose VGPR operands require MSB configuration.
///
/// For architectures with HasVgprMSB (e.g. gfx1250), VGPRs above index 255 require
/// the hardware VGPR_OFF register to be configured via s_set_vgpr_msb. This pass
/// scans instructions, computes the required MSB value per operand slot, and inserts
/// s_set_vgpr_msb when the required value differs from the current state.
///
/// After a label (branch target), the pass conservatively resets MSB state and
/// inserts an s_nop before s_set_vgpr_msb to satisfy hardware constraints, a
/// setter already in the stream that directly follows the label included.
///
/// Under AsmCapsConfig::vgprMsbUnusedSlotsDontCare, on by default, a setter
/// nothing has read since takes the banks a later instruction needs instead of
/// that instruction getting its own (VgprMsbTracker).
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertVgprMsbPass();

/// Replays the s_set_vgpr_msb setters in \p function, block by block, and
/// describes the first instruction that runs with a bank other than one it
/// names, in a slot it depends on, or that names a VGPR through a bank slot
/// although carriesVgprMsb() gives its class no word, or a setter that directly
/// follows a label with no s_nop before it; nothing when there is none. Labels,
/// calls and block starts leave no word known.
///
/// InsertVgprMsbPass asserts on it after every run. StinkyTofu keeps
/// assertions on in Release builds (CMakeLists.txt), so a wrong word stops
/// kernel generation there too rather than reaching the assembler.
STINKYTOFU_EXPORT std::optional<std::string> firstVgprMsbMismatch(const Function& function);

}  // namespace stinkytofu
