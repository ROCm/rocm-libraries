// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/ir/logical/LogicalOpcode.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

/// Short math sequences for code generators on targets that go through StinkyTofu.
///
/// Each function returns its instructions as steps on registers the caller numbers: equal
/// handles are one register, different handles different registers. The caller (rocisa)
/// turns the steps into its own instructions. A UInt31 name is the caller's promise that the
/// operands stay in that range; conditions known at generation time are checked here.
namespace stinkytofu::codegen {

using MathReg = int;

/// A source operand: a register handle or the 32 bits of an immediate.
struct MathOperand {
    bool isImm = false;
    MathReg reg = -1;
    uint32_t imm = 0;

    static MathOperand Reg(MathReg r) {
        return {false, r, 0};
    }
    static MathOperand Imm(uint32_t v) {
        return {true, -1, v};
    }
    bool operator==(const MathOperand& o) const {
        return isImm == o.isImm && (isImm ? imm == o.imm : reg == o.reg);
    }
};

/// One instruction, operands in assembly order (s_lshr_b32 dst, value, shift). A compare
/// has no dst; it writes SCC.
struct MathStep {
    logical::Opcode opcode = logical::UNKNOWN;
    std::optional<MathReg> dst;
    std::vector<MathOperand> srcs;
    std::string comment;
};

using MathSequence = std::vector<MathStep>;

/// q = ceil(n / divisor) for n <= 2^32 - divisor (any n < 2^31): s_add_u32, s_lshr_b32.
/// divisor is a power of two; 1 is a move, or nothing when q is n. q may be n.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticCeilDivideUInt31(MathReg q, MathReg n,
                                                                      uint32_t divisor);

/// SCC = (wg + 1) * macroTile > size: workgroup wg holds an edge tile. Valid for
/// wg < ceil(size / macroTile) and size <= 2^32 - macroTile. tmp must not be size.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticIsEdgeTileUInt31(MathReg tmp, MathReg wg,
                                                                      MathReg size,
                                                                      uint32_t macroTile);

/// As scalarStaticIsEdgeTileUInt31, from wgTimesMt = wg * macroTile already in a register.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticIsEdgeTileFromOffsetUInt31(MathReg tmp,
                                                                                MathReg wgTimesMt,
                                                                                MathReg size,
                                                                                uint32_t macroTile);

/// First item of group g when N items are split over G groups, q = N / G, r = N % G:
/// dst = q*g + min(g, r), exact mod 2^32. dst may be q, not r or g; tmp must not be dst.
STINKYTOFU_EXPORT Expected<MathSequence> scalarEvenSplitStart(MathReg dst, MathReg q, MathReg r,
                                                              MathReg g, MathReg tmp);

/// Item count of group g: dst = q + (g < r), exact mod 2^32. Any register may alias.
STINKYTOFU_EXPORT Expected<MathSequence> scalarEvenSplitCount(MathReg dst, MathReg q, MathReg r,
                                                              MathReg g);

/// dst = w*stride + ((w*stride) >> log2(padBlock))*padSize + constOffset, for w*stride < 2^32.
/// One multiply by the padded stride when stride % padBlock == 0 (or padSize is 0), else the
/// general sequence, which needs tmp != dst. padBlock is a power of two when padSize != 0.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticPaddedOffset(
    MathReg dst, MathReg w, uint32_t stride, uint32_t padBlock, uint32_t padSize,
    uint32_t constOffset, MathReg tmp);

/// VGPR dst = src & ~(alignment - 1), one v_and_b32. alignment is a power of two.
STINKYTOFU_EXPORT Expected<MathSequence> vectorStaticAlignDown(MathReg dst, MathReg src,
                                                               uint32_t alignment);

}  // namespace stinkytofu::codegen
