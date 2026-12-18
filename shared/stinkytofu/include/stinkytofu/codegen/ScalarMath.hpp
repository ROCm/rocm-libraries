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

/// The proof behind the constant divides: floor(x * m / 2^shift) == x / d for every
/// x < 2^bits when 0 <= m*d - 2^shift and (m*d - 2^shift) * (2^bits - 1) < 2^shift.
/// False outside m < 2^33, 1 <= bits <= 32, 32 <= shift <= 64.
STINKYTOFU_EXPORT bool isExactMagic(uint64_t m, uint32_t d, unsigned bits, unsigned shift);

/// q = n / divisor and, with doRemainder, r = n % divisor, exact for every 32-bit n. A power of
/// two is a shift (and s_and_b32); otherwise the shortest magic multiply isExactMagic proves:
/// mulhi by a 32-bit magic with an optional shift before and after, else a 33-bit magic in 5
/// instructions. The remainder adds s_mul_i32, s_sub_u32. tmp must not be q or n; with
/// doRemainder q must not be n and r must not be q.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticDivideUInt32(MathReg q, MathReg r, MathReg n,
                                                                  uint32_t divisor, MathReg tmp,
                                                                  bool doRemainder);

/// q = ceil(n / divisor), exact for every 32-bit n. A power of two is s_lshr_b32, s_and_b32,
/// s_addc_u32; otherwise q = n / divisor, then q += (q * divisor < n). 1 is a move, or
/// nothing when q is n; otherwise q must not be n. tmp must not be q or n.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticCeilDivideUInt32(MathReg q, MathReg n,
                                                                      uint32_t divisor,
                                                                      MathReg tmp);

/// q = ceil(n / divisor) for n <= 2^32 - divisor (any n < 2^31): s_add_u32 q, n, divisor-1,
/// then s_lshr_b32 for a power of two, else scalarStaticDivideUInt32 of q in place. 1 is a
/// move, or nothing when q is n. q may be n; tmp (used by a 33-bit magic) must not be q.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticCeilDivideUInt31(MathReg q, MathReg n,
                                                                      uint32_t divisor,
                                                                      MathReg tmp);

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

/// SCC = (wg + 1) * macroTile > size, exact for every 32-bit size and wg < ceil(size /
/// macroTile). A power of two 2^k is wg >= size >> k (exact for every wg); otherwise
/// size - wg * macroTile < macroTile, where wg * macroTile < size cannot wrap. tmp must not be
/// wg or size.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticIsEdgeTileUInt32(MathReg tmp, MathReg wg,
                                                                      MathReg size,
                                                                      uint32_t macroTile);

/// First item of group g when N items are split over G groups, q = N / G, r = N % G:
/// dst = q*g + min(g, r), exact mod 2^32. dst may be q, not r or g; tmp must not be dst.
STINKYTOFU_EXPORT Expected<MathSequence> scalarEvenSplitStart(MathReg dst, MathReg q, MathReg r,
                                                              MathReg g, MathReg tmp);

/// Item count of group g: dst = q + (g < r), exact mod 2^32. Any register may alias.
STINKYTOFU_EXPORT Expected<MathSequence> scalarEvenSplitCount(MathReg dst, MathReg q, MathReg r,
                                                              MathReg g);

/// dst = w*stride + ((w*stride) / padBlock)*padSize + constOffset, for w*stride < 2^32; no
/// padding when padBlock or padSize is 0. One multiply by the padded stride when stride is a
/// multiple of padBlock, else the general sequence, which needs tmp != dst; when padBlock is
/// not a power of two it divides exactly and also needs divideTmp, neither dst nor tmp.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticPaddedOffset(
    MathReg dst, MathReg w, uint32_t stride, uint32_t padBlock, uint32_t padSize,
    uint32_t constOffset, MathReg tmp, std::optional<MathReg> divideTmp = std::nullopt);

/// VGPR dst = src & ~(alignment - 1), one v_and_b32. alignment is a power of two.
STINKYTOFU_EXPORT Expected<MathSequence> vectorStaticAlignDown(MathReg dst, MathReg src,
                                                               uint32_t alignment);

/// dst = src >> 16, the high half of a packed pair. Any register may alias.
STINKYTOFU_EXPORT Expected<MathSequence> scalarHigh16(MathReg dst, MathReg src);

/// dst = n % divisor, exact for every 32-bit n; divisor is a power of two. 1 is a move of 0,
/// otherwise one s_and_b32. Any register may alias.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticRemainderUInt32(MathReg dst, MathReg n,
                                                                     uint32_t divisor);

/// Item count of group g when n items are dealt round robin over `groups` groups, a power of
/// two: dst = n / groups + (g < n % groups), exact for every 32-bit n and g. One group is a
/// move of n (nothing when dst is n); otherwise s_lshr_b32, s_and_b32, s_cmp_lt_u32,
/// s_addc_u32, with tmp not dst, n or g, and dst not n or g.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticEvenSplitCount(MathReg dst, MathReg n,
                                                                    MathReg g, uint32_t groups,
                                                                    MathReg tmp);

/// Queue select of a work-queue fetch: `total` items and `grid` workgroups are dealt round robin
/// over `queues` queues, workgroup rank fetches from queue q = rank % queues at base + q * stride,
/// q's counter wraps at its items + its workgroups - 1, and fetched count c is item c * queues + q.
/// With one queue q is 0 for every rank: the address is base, the item is c, and the wrap bound is
/// dst = total + grid - 1, s_add_u32 and s_sub_u32. Any register may alias. More queues read q,
/// which this sequence does not compute: an error.
STINKYTOFU_EXPORT Expected<MathSequence> scalarStaticQueueSelect(MathReg dst, MathReg total,
                                                                 MathReg grid, uint32_t queues);

}  // namespace stinkytofu::codegen
