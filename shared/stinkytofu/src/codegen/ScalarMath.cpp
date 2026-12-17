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

}  // namespace

Expected<MathSequence> scalarStaticCeilDivideUInt31(MathReg q, MathReg n, uint32_t divisor) {
    if (!std::has_single_bit(divisor))
        return error("scalarStaticCeilDivideUInt31: divisor must be a power of two, got " +
                     std::to_string(divisor));
    MathSequence seq;
    const std::string c = "ceil(n / " + std::to_string(divisor) + ")";
    if (divisor == 1) {
        if (q != n) seq.push_back(step(logical::SMovB32, q, {Op::Reg(n)}, c));
        return seq;
    }
    seq.push_back(step(logical::SAddU32, q, {Op::Reg(n), Op::Imm(divisor - 1)}, "n + divisor-1"));
    seq.push_back(step(logical::SLShiftRightB32, q, {Op::Reg(q), Op::Imm(log2u(divisor))}, c));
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
                                                uint32_t constOffset, MathReg tmp) {
    if (padSize != 0 && !std::has_single_bit(padBlock))
        return error("scalarStaticPaddedOffset: padBlock must be a power of two, got " +
                     std::to_string(padBlock));
    MathSequence seq;
    if (padSize == 0 || stride % padBlock == 0) {
        uint64_t padded = stride + (padSize ? uint64_t(stride / padBlock) * padSize : 0);
        if (padded > UINT32_MAX)
            return error("scalarStaticPaddedOffset: padded stride does not fit 32 bits");
        seq.push_back(step(logical::SMulI32, dst, {Op::Reg(w), Op::Imm(uint32_t(padded))},
                           "w * padded stride"));
    } else {
        if (tmp == dst) return error("scalarStaticPaddedOffset: tmp must not be dst");
        seq.push_back(step(logical::SMulI32, dst, {Op::Reg(w), Op::Imm(stride)}, "w * stride"));
        seq.push_back(step(logical::SLShiftRightB32, tmp, {Op::Reg(dst), Op::Imm(log2u(padBlock))},
                           "pad blocks"));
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

}  // namespace stinkytofu::codegen
