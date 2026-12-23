// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/codegen/ScalarMath.hpp"

#include <bit>

namespace stinkytofu::codegen {

namespace {

using Op = MathOperand;

MathStep step(logical::Opcode opcode, std::optional<MathReg> dst, std::vector<Op> srcs,
              std::string comment) {
    return {opcode, dst, std::move(srcs), std::move(comment)};
}

Expected<MathSequence> error(const std::string& msg) {
    return Expected<MathSequence>::Error(msg);
}

uint32_t log2u(uint32_t x) {
    return static_cast<uint32_t>(std::countr_zero(x));
}

// q = mulhi(n >> pre, m) >> post with a 32-bit magic m; when wide, the 33-bit magic 2^32 + m
// with post = ceil(log2 d) - 1.
struct Magic {
    unsigned pre = 0, post = 0;
    uint32_t m = 0;
    bool wide = false;
    unsigned cost() const {  // instructions of a 32-bit magic
        return (pre > 0) + 1 + (post > 0);
    }
};

// The smallest post shift whose 32-bit magic is proven for n >> pre, d >> pre.
std::optional<Magic> magic32(uint32_t d, unsigned pre) {
    const uint32_t dp = d >> pre;
    for (unsigned s = 0; s < 32; ++s) {
        const uint64_t m = ((uint64_t(1) << (32 + s)) + dp - 1) / dp;
        if (m >> 32) break;
        if (isExactMagic(m, dp, 32 - pre, 32 + s)) return Magic{pre, s, uint32_t(m), false};
    }
    return std::nullopt;
}

// The shortest proven magic for d (not a power of two): a 32-bit magic on n >> a, a the power
// of two in d, or on n when that is shorter; else the 33-bit magic.
Magic chooseMagic(uint32_t d) {
    const unsigned a = std::countr_zero(d);
    auto best = magic32(d, a);
    if (a > 0)
        if (auto plain = magic32(d, 0); plain && (!best || plain->cost() < best->cost()))
            best = plain;
    if (best) return *best;
    const unsigned l = std::bit_width(d - 1);  // ceil(log2 d)
    // ceil(2^(32+l) / d) - 2^32
    const uint64_t m = ((uint64_t(1) << 32) * ((uint64_t(1) << l) - d) + d - 1) / d;
    return Magic{0, l - 1, uint32_t(m), true};
}

bool proven(const Magic& g, uint32_t d) {
    if (g.wide) return isExactMagic((uint64_t(1) << 32) + g.m, d, 32, 33 + g.post);
    return isExactMagic(g.m, d >> g.pre, 32 - g.pre, 32 + g.post);
}

// q = n / d. q may be n; tmp (33-bit magic only) must not be q or n.
Expected<MathSequence> quotient(MathReg q, MathReg n, uint32_t d, MathReg tmp) {
    MathSequence seq;
    const std::string c = "n / " + std::to_string(d);
    if (std::has_single_bit(d)) {
        if (d > 1)
            seq.push_back(step(logical::SLShiftRightB32, q, {Op::Reg(n), Op::Imm(log2u(d))}, c));
        else if (q != n)
            seq.push_back(step(logical::SMovB32, q, {Op::Reg(n)}, c));
        return seq;
    }
    const Magic g = chooseMagic(d);
    if (!proven(g, d)) return error("scalar divide: the magic for " + c + " is not proven exact");
    if (g.wide) {
        // n * (2^32 + m) >> (32 + l) == (((n - t) >> 1) + t) >> (l - 1), t = mulhi(n, m).
        seq.push_back(
            step(logical::SMulHIU32, tmp, {Op::Reg(n), Op::Imm(g.m)}, "t = mulhi(n, magic)"));
        seq.push_back(step(logical::SSubU32, q, {Op::Reg(n), Op::Reg(tmp)}, "n - t"));
        seq.push_back(step(logical::SLShiftRightB32, q, {Op::Reg(q), Op::Imm(1)}, "(n - t) >> 1"));
        seq.push_back(step(logical::SAddU32, q, {Op::Reg(q), Op::Reg(tmp)}, "+ t"));
        seq.push_back(step(logical::SLShiftRightB32, q, {Op::Reg(q), Op::Imm(g.post)}, c));
        return seq;
    }
    MathReg x = n;
    if (g.pre > 0) {
        seq.push_back(step(logical::SLShiftRightB32, q, {Op::Reg(n), Op::Imm(g.pre)},
                           "n >> " + std::to_string(g.pre)));
        x = q;
    }
    seq.push_back(step(logical::SMulHIU32, q, {Op::Reg(x), Op::Imm(g.m)}, "mulhi by magic"));
    if (g.post > 0)
        seq.push_back(step(logical::SLShiftRightB32, q, {Op::Reg(q), Op::Imm(g.post)}, ""));
    seq.back().comment = c;
    return seq;
}

}  // namespace

bool isExactMagic(uint64_t m, uint32_t d, unsigned bits, unsigned shift) {
    if (d == 0 || (m >> 33) != 0 || bits < 1 || bits > 32 || shift < 32 || shift > 64) return false;
    // m*d = hi * 2^32 + lo, e = m*d - 2^shift; e >= 2^64 exceeds any bound below.
    uint64_t lo = (m & 0xFFFFFFFFu) * d;
    const uint64_t hi = (m >> 32) * d + (lo >> 32);
    lo &= 0xFFFFFFFFu;
    const uint64_t top = uint64_t(1) << (shift - 32);
    if (hi < top || ((hi - top) >> 32) != 0) return false;
    const uint64_t e = (hi - top) << 32 | lo;
    const uint64_t below = shift == 64 ? ~uint64_t(0) : (uint64_t(1) << shift) - 1;
    return e <= below / ((uint64_t(1) << bits) - 1);
}

Expected<MathSequence> scalarStaticDivideUInt32(MathReg q, MathReg r, MathReg n, uint32_t divisor,
                                                MathReg tmp, bool doRemainder) {
    if (divisor == 0) return error("scalarStaticDivideUInt32: divisor must not be 0");
    if (tmp == q || tmp == n) return error("scalarStaticDivideUInt32: tmp must not be q or n");
    if (doRemainder && (q == n || r == q))
        return error("scalarStaticDivideUInt32: with the remainder q must not be n or r");
    auto seq = quotient(q, n, divisor, tmp);
    if (!seq || !doRemainder) return seq;
    const std::string d = std::to_string(divisor);
    if (std::has_single_bit(divisor)) {
        seq->push_back(step(logical::SAndB32, r, {Op::Imm(divisor - 1), Op::Reg(n)}, "n % " + d));
    } else {
        seq->push_back(step(logical::SMulI32, tmp, {Op::Reg(q), Op::Imm(divisor)}, "q * " + d));
        seq->push_back(step(logical::SSubU32, r, {Op::Reg(n), Op::Reg(tmp)}, "n % " + d));
    }
    return seq;
}

Expected<MathSequence> scalarStaticCeilDivideUInt32(MathReg q, MathReg n, uint32_t divisor,
                                                    MathReg tmp) {
    if (divisor == 0) return error("scalarStaticCeilDivideUInt32: divisor must not be 0");
    if (tmp == q || tmp == n) return error("scalarStaticCeilDivideUInt32: tmp must not be q or n");
    if (divisor > 1 && q == n) return error("scalarStaticCeilDivideUInt32: q must not be n");
    auto seq = quotient(q, n, divisor, tmp);
    if (!seq || divisor == 1) return seq;
    const std::string d = std::to_string(divisor);
    if (std::has_single_bit(divisor)) {
        seq->push_back(step(logical::SAndB32, tmp, {Op::Imm(divisor - 1), Op::Reg(n)},
                            "SCC = n % " + d + " != 0"));
    } else {
        seq->push_back(step(logical::SMulI32, tmp, {Op::Reg(q), Op::Imm(divisor)}, "q * " + d));
        seq->push_back(step(logical::SCmpLtU32, std::nullopt, {Op::Reg(tmp), Op::Reg(n)},
                            "q * " + d + " < n"));
    }
    seq->push_back(step(logical::SAddCU32, q, {Op::Reg(q), Op::Imm(0)}, "ceil(n / " + d + ")"));
    return seq;
}

Expected<MathSequence> scalarStaticCeilDivideUInt31(MathReg q, MathReg n, uint32_t divisor,
                                                    MathReg tmp) {
    if (divisor == 0) return error("scalarStaticCeilDivideUInt31: divisor must not be 0");
    if (tmp == q) return error("scalarStaticCeilDivideUInt31: tmp must not be q");
    // n + divisor-1 into q, then the exact divide of q in place.
    auto seq = divisor == 1 ? quotient(q, n, 1, tmp) : quotient(q, q, divisor, tmp);
    if (!seq) return seq;
    if (divisor > 1)
        seq->insert(seq->begin(),
                    step(logical::SAddU32, q, {Op::Reg(n), Op::Imm(divisor - 1)}, "n + divisor-1"));
    if (!seq->empty()) seq->back().comment = "ceil(n / " + std::to_string(divisor) + ")";
    return seq;
}

namespace {

Expected<MathSequence> edgeTile(const char* name, MathReg tmp, MathReg wgOrOffset, MathReg size,
                                uint32_t macroTile, bool fromOffset) {
    if (macroTile == 0) return error(std::string(name) + ": macroTile must not be 0");
    if (tmp == size) return error(std::string(name) + ": tmp must not be size");
    MathSequence seq;
    if (fromOffset) {
        seq.push_back(step(logical::SAddU32, tmp, {Op::Reg(wgOrOffset), Op::Imm(macroTile)},
                           "(wg + 1) * MT"));
    } else {
        seq.push_back(step(logical::SAddU32, tmp, {Op::Reg(wgOrOffset), Op::Imm(1)}, "wg + 1"));
        if (std::has_single_bit(macroTile) && macroTile > 1)
            seq.push_back(step(logical::SLShiftLeftB32, tmp,
                               {Op::Reg(tmp), Op::Imm(log2u(macroTile))}, "(wg + 1) * MT"));
        else if (macroTile > 1)
            seq.push_back(
                step(logical::SMulI32, tmp, {Op::Reg(tmp), Op::Imm(macroTile)}, "(wg + 1) * MT"));
    }
    seq.push_back(step(logical::SCmpGtU32, std::nullopt, {Op::Reg(tmp), Op::Reg(size)},
                       "edge tile: (wg + 1) * MT > size"));
    return seq;
}

}  // namespace

Expected<MathSequence> scalarStaticIsEdgeTileUInt31(MathReg tmp, MathReg wg, MathReg size,
                                                    uint32_t macroTile) {
    return edgeTile("scalarStaticIsEdgeTileUInt31", tmp, wg, size, macroTile, false);
}

Expected<MathSequence> scalarStaticIsEdgeTileFromOffsetUInt31(MathReg tmp, MathReg wgTimesMt,
                                                              MathReg size, uint32_t macroTile) {
    return edgeTile("scalarStaticIsEdgeTileFromOffsetUInt31", tmp, wgTimesMt, size, macroTile,
                    true);
}

Expected<MathSequence> scalarStaticIsEdgeTileUInt32(MathReg tmp, MathReg wg, MathReg size,
                                                    uint32_t macroTile) {
    if (macroTile == 0) return error("scalarStaticIsEdgeTileUInt32: macroTile must not be 0");
    if (tmp == wg || tmp == size)
        return error("scalarStaticIsEdgeTileUInt32: tmp must not be wg or size");
    if (macroTile == 1)
        return MathSequence{step(logical::SCmpGeU32, std::nullopt, {Op::Reg(wg), Op::Reg(size)},
                                 "edge tile: wg >= size")};
    if (std::has_single_bit(macroTile))
        return MathSequence{
            step(logical::SLShiftRightB32, tmp, {Op::Reg(size), Op::Imm(log2u(macroTile))},
                 "size / MT"),
            step(logical::SCmpGeU32, std::nullopt, {Op::Reg(wg), Op::Reg(tmp)},
                 "edge tile: wg >= size / MT"),
        };
    return MathSequence{
        step(logical::SMulI32, tmp, {Op::Reg(wg), Op::Imm(macroTile)}, "wg * MT"),
        step(logical::SSubU32, tmp, {Op::Reg(size), Op::Reg(tmp)}, "size - wg * MT"),
        step(logical::SCmpLtU32, std::nullopt, {Op::Reg(tmp), Op::Imm(macroTile)},
             "edge tile: size - wg * MT < MT"),
    };
}

Expected<MathSequence> scalarEvenSplitStart(MathReg dst, MathReg q, MathReg r, MathReg g,
                                            MathReg tmp) {
    if (dst == r || dst == g || tmp == dst)
        return error("scalarEvenSplitStart: dst must not be r or g, and tmp must not be dst");
    return MathSequence{
        step(logical::SMulI32, dst, {Op::Reg(q), Op::Reg(g)}, "q * g"),
        step(logical::SMinU32, tmp, {Op::Reg(g), Op::Reg(r)}, "min(g, r)"),
        step(logical::SAddU32, dst, {Op::Reg(dst), Op::Reg(tmp)}, "start = q * g + min(g, r)"),
    };
}

Expected<MathSequence> scalarEvenSplitCount(MathReg dst, MathReg q, MathReg r, MathReg g) {
    return MathSequence{
        step(logical::SCmpLtU32, std::nullopt, {Op::Reg(g), Op::Reg(r)}, "g < r"),
        step(logical::SAddCU32, dst, {Op::Reg(q), Op::Imm(0)}, "count = q + (g < r)"),
    };
}

Expected<MathSequence> scalarStaticPaddedOffset(MathReg dst, MathReg w, uint32_t stride,
                                                uint32_t padBlock, uint32_t padSize,
                                                uint32_t constOffset, MathReg tmp,
                                                std::optional<MathReg> divideTmp) {
    const bool pad = padBlock != 0 && padSize != 0;
    MathSequence seq;
    if (!pad || stride % padBlock == 0) {
        uint64_t padded = stride + (pad ? uint64_t(stride / padBlock) * padSize : 0);
        if (padded > UINT32_MAX)
            return error("scalarStaticPaddedOffset: padded stride does not fit 32 bits");
        seq.push_back(step(logical::SMulI32, dst, {Op::Reg(w), Op::Imm(uint32_t(padded))},
                           "w * padded stride"));
    } else {
        if (tmp == dst) return error("scalarStaticPaddedOffset: tmp must not be dst");
        seq.push_back(step(logical::SMulI32, dst, {Op::Reg(w), Op::Imm(stride)}, "w * stride"));
        if (std::has_single_bit(padBlock)) {
            seq.push_back(step(logical::SLShiftRightB32, tmp,
                               {Op::Reg(dst), Op::Imm(log2u(padBlock))}, "pad blocks"));
        } else {
            if (!divideTmp || *divideTmp == dst || *divideTmp == tmp)
                return error("scalarStaticPaddedOffset: padBlock " + std::to_string(padBlock) +
                             " needs divideTmp, neither dst nor tmp");
            auto blocks = quotient(tmp, dst, padBlock, *divideTmp);
            if (!blocks) return blocks;
            seq.insert(seq.end(), blocks->begin(), blocks->end());
        }
        seq.push_back(step(logical::SMulI32, tmp, {Op::Reg(tmp), Op::Imm(padSize)}, "pad bytes"));
        seq.push_back(step(logical::SAddU32, dst, {Op::Reg(dst), Op::Reg(tmp)}, "+= pad bytes"));
    }
    if (constOffset != 0)
        seq.push_back(
            step(logical::SAddU32, dst, {Op::Reg(dst), Op::Imm(constOffset)}, "+= constOffset"));
    return seq;
}

Expected<MathSequence> vectorStaticAlignDown(MathReg dst, MathReg src, uint32_t alignment) {
    if (!std::has_single_bit(alignment))
        return error("vectorStaticAlignDown: alignment must be a power of two, got " +
                     std::to_string(alignment));
    return MathSequence{step(logical::VAndB32, dst, {Op::Imm(~(alignment - 1)), Op::Reg(src)},
                             "align down to " + std::to_string(alignment))};
}

Expected<MathSequence> scalarHigh16(MathReg dst, MathReg src) {
    return MathSequence{
        step(logical::SLShiftRightB32, dst, {Op::Reg(src), Op::Imm(16)}, "high 16 bits")};
}

Expected<MathSequence> scalarStaticRemainderUInt32(MathReg dst, MathReg n, uint32_t divisor) {
    if (!std::has_single_bit(divisor))
        return error("scalarStaticRemainderUInt32: divisor must be a power of two, got " +
                     std::to_string(divisor));
    const std::string c = "n % " + std::to_string(divisor);
    if (divisor == 1) return MathSequence{step(logical::SMovB32, dst, {Op::Imm(0)}, c)};
    return MathSequence{step(logical::SAndB32, dst, {Op::Reg(n), Op::Imm(divisor - 1)}, c)};
}

Expected<MathSequence> scalarStaticEvenSplitCount(MathReg dst, MathReg n, MathReg g,
                                                  uint32_t groups, MathReg tmp) {
    if (!std::has_single_bit(groups))
        return error("scalarStaticEvenSplitCount: groups must be a power of two, got " +
                     std::to_string(groups));
    // n % 1 is 0, so g < 0 never adds.
    if (groups == 1)
        return dst == n ? MathSequence{}
                        : MathSequence{step(logical::SMovB32, dst, {Op::Reg(n)}, "count = n")};
    if (dst == n || dst == g || tmp == dst || tmp == n || tmp == g)
        return error("scalarStaticEvenSplitCount: dst must not be n or g, and tmp not dst, n or g");
    const std::string d = std::to_string(groups);
    return MathSequence{
        step(logical::SLShiftRightB32, dst, {Op::Reg(n), Op::Imm(log2u(groups))}, "n / " + d),
        step(logical::SAndB32, tmp, {Op::Reg(n), Op::Imm(groups - 1)}, "n % " + d),
        step(logical::SCmpLtU32, std::nullopt, {Op::Reg(g), Op::Reg(tmp)}, "g < n % " + d),
        step(logical::SAddCU32, dst, {Op::Reg(dst), Op::Imm(0)},
             "count = n / " + d + " + (g < n % " + d + ")"),
    };
}

Expected<MathSequence> scalarStaticQueueSelect(MathReg dst, MathReg total, MathReg grid,
                                               uint32_t queues) {
    if (queues != 1)
        return error("scalarStaticQueueSelect: " + std::to_string(queues) +
                     " queues read the queue index, which this sequence does not compute");
    return MathSequence{
        step(logical::SAddU32, dst, {Op::Reg(total), Op::Reg(grid)}, "items + workgroups"),
        step(logical::SSubU32, dst, {Op::Reg(dst), Op::Imm(1)}, "queue wrap bound"),
    };
}

}  // namespace stinkytofu::codegen
