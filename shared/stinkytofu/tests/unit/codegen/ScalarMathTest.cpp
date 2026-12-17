// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "stinkytofu/codegen/ScalarMath.hpp"

using namespace stinkytofu;
using namespace stinkytofu::codegen;

namespace {

using Op = MathOperand;

std::vector<logical::Opcode> opcodes(const MathSequence& seq) {
    std::vector<logical::Opcode> ops;
    for (const auto& s : seq) ops.push_back(s.opcode);
    return ops;
}

void expectStep(const MathStep& s, logical::Opcode op, std::optional<MathReg> dst,
                std::vector<Op> srcs) {
    EXPECT_EQ(s.opcode, op);
    EXPECT_EQ(s.dst, dst);
    EXPECT_EQ(s.srcs, srcs);
    EXPECT_FALSE(s.comment.empty());
}

enum : MathReg { Q, N, R, G, T, W, S };

}  // namespace

TEST(ScalarMathTest, CeilDivideIsAddThenShift) {
    auto seq = scalarStaticCeilDivideUInt31(Q, N, 16);
    ASSERT_TRUE(seq);
    ASSERT_EQ(seq->size(), 2u);
    expectStep((*seq)[0], logical::SAddU32, Q, {Op::Reg(N), Op::Imm(15)});
    expectStep((*seq)[1], logical::SLShiftRightB32, Q, {Op::Reg(Q), Op::Imm(4)});
    auto top = scalarStaticCeilDivideUInt31(Q, Q, 1u << 31);
    ASSERT_TRUE(top);
    EXPECT_EQ((*top)[0].srcs[1], Op::Imm(0x7FFFFFFF));
    EXPECT_EQ((*top)[1].srcs[1], Op::Imm(31));
}

TEST(ScalarMathTest, CeilDivideByOneIsAMove) {
    auto move = scalarStaticCeilDivideUInt31(Q, N, 1);
    ASSERT_TRUE(move);
    ASSERT_EQ(move->size(), 1u);
    expectStep((*move)[0], logical::SMovB32, Q, {Op::Reg(N)});
    auto none = scalarStaticCeilDivideUInt31(Q, Q, 1);
    ASSERT_TRUE(none);
    EXPECT_TRUE(none->empty());
}

TEST(ScalarMathTest, CeilDivideRejectsOtherDivisors) {
    for (uint32_t d : {0u, 3u, 96u, 0xFFFFFFFFu}) {
        auto seq = scalarStaticCeilDivideUInt31(Q, N, d);
        ASSERT_FALSE(seq) << d;
        EXPECT_NE(seq.getError().find("power of two"), std::string::npos);
    }
}

TEST(ScalarMathTest, EdgeTile) {
    auto pow2 = scalarStaticIsEdgeTileUInt31(T, W, S, 256);
    ASSERT_TRUE(pow2);
    ASSERT_EQ(pow2->size(), 3u);
    expectStep((*pow2)[0], logical::SAddU32, T, {Op::Reg(W), Op::Imm(1)});
    expectStep((*pow2)[1], logical::SLShiftLeftB32, T, {Op::Reg(T), Op::Imm(8)});
    expectStep((*pow2)[2], logical::SCmpGtU32, std::nullopt, {Op::Reg(T), Op::Reg(S)});
    auto other = scalarStaticIsEdgeTileUInt31(T, W, S, 96);
    ASSERT_TRUE(other);
    expectStep((*other)[1], logical::SMulI32, T, {Op::Reg(T), Op::Imm(96)});
    auto one = scalarStaticIsEdgeTileUInt31(T, W, S, 1);
    ASSERT_TRUE(one);
    EXPECT_EQ(opcodes(*one), (std::vector<logical::Opcode>{logical::SAddU32, logical::SCmpGtU32}));
    auto offset = scalarStaticIsEdgeTileFromOffsetUInt31(T, W, S, 256);
    ASSERT_TRUE(offset);
    ASSERT_EQ(offset->size(), 2u);
    expectStep((*offset)[0], logical::SAddU32, T, {Op::Reg(W), Op::Imm(256)});
    expectStep((*offset)[1], logical::SCmpGtU32, std::nullopt, {Op::Reg(T), Op::Reg(S)});
}

TEST(ScalarMathTest, EdgeTileChecks) {
    EXPECT_FALSE(scalarStaticIsEdgeTileUInt31(T, W, S, 0));
    EXPECT_FALSE(scalarStaticIsEdgeTileUInt31(S, W, S, 16));
    EXPECT_FALSE(scalarStaticIsEdgeTileFromOffsetUInt31(T, W, S, 0));
    EXPECT_FALSE(scalarStaticIsEdgeTileFromOffsetUInt31(S, W, S, 16));
    EXPECT_TRUE(scalarStaticIsEdgeTileUInt31(W, W, S, 16));  // tmp may be wg
}

TEST(ScalarMathTest, EvenSplit) {
    auto start = scalarEvenSplitStart(T + 1, Q, R, G, T);
    ASSERT_TRUE(start);
    ASSERT_EQ(start->size(), 3u);
    expectStep((*start)[0], logical::SMulI32, T + 1, {Op::Reg(Q), Op::Reg(G)});
    expectStep((*start)[1], logical::SMinU32, T, {Op::Reg(G), Op::Reg(R)});
    expectStep((*start)[2], logical::SAddU32, T + 1, {Op::Reg(T + 1), Op::Reg(T)});
    EXPECT_TRUE(scalarEvenSplitStart(Q, Q, R, G, T));  // dst may be q
    EXPECT_FALSE(scalarEvenSplitStart(R, Q, R, G, T));
    EXPECT_FALSE(scalarEvenSplitStart(G, Q, R, G, T));
    EXPECT_FALSE(scalarEvenSplitStart(T, Q, R, G, T));

    auto count = scalarEvenSplitCount(Q, Q, R, G);
    ASSERT_TRUE(count);
    ASSERT_EQ(count->size(), 2u);
    expectStep((*count)[0], logical::SCmpLtU32, std::nullopt, {Op::Reg(G), Op::Reg(R)});
    expectStep((*count)[1], logical::SAddCU32, Q, {Op::Reg(Q), Op::Imm(0)});
}

TEST(ScalarMathTest, PaddedOffsetFoldsWhenStrideIsAMultipleOfTheBlock) {
    auto fold = scalarStaticPaddedOffset(Q, W, 2048, 256, 16, 0, T);
    ASSERT_TRUE(fold);
    ASSERT_EQ(fold->size(), 1u);
    expectStep((*fold)[0], logical::SMulI32, Q, {Op::Reg(W), Op::Imm(2048 + 8 * 16)});
    auto withConst = scalarStaticPaddedOffset(Q, W, 32768, 1024, 16, 4352, Q);
    ASSERT_TRUE(withConst);  // tmp is unused by the folded form
    ASSERT_EQ(withConst->size(), 2u);
    expectStep((*withConst)[1], logical::SAddU32, Q, {Op::Reg(Q), Op::Imm(4352)});
    auto noPad = scalarStaticPaddedOffset(Q, W, 384, 0, 0, 0, T);
    ASSERT_TRUE(noPad);
    expectStep((*noPad)[0], logical::SMulI32, Q, {Op::Reg(W), Op::Imm(384)});
}

TEST(ScalarMathTest, PaddedOffsetGeneralSequence) {
    auto seq = scalarStaticPaddedOffset(Q, W, 384, 256, 16, 0xFFFFFFFF, T);
    ASSERT_TRUE(seq);
    ASSERT_EQ(seq->size(), 5u);
    expectStep((*seq)[0], logical::SMulI32, Q, {Op::Reg(W), Op::Imm(384)});
    expectStep((*seq)[1], logical::SLShiftRightB32, T, {Op::Reg(Q), Op::Imm(8)});
    expectStep((*seq)[2], logical::SMulI32, T, {Op::Reg(T), Op::Imm(16)});
    expectStep((*seq)[3], logical::SAddU32, Q, {Op::Reg(Q), Op::Reg(T)});
    expectStep((*seq)[4], logical::SAddU32, Q, {Op::Reg(Q), Op::Imm(0xFFFFFFFF)});
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 384, 256, 16, 0, Q));  // tmp is dst
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 2048, 96, 16, 0, T));  // block not 2^k
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 2048, 0, 16, 0, T));
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 0x80000000u, 2, 2, 0, T));  // does not fit
}

TEST(ScalarMathTest, AlignDown) {
    auto seq = vectorStaticAlignDown(Q, N, 128);
    ASSERT_TRUE(seq);
    ASSERT_EQ(seq->size(), 1u);
    expectStep((*seq)[0], logical::VAndB32, Q, {Op::Imm(0xFFFFFF80), Op::Reg(N)});
    for (uint32_t a : {0u, 3u, 96u}) EXPECT_FALSE(vectorStaticAlignDown(Q, N, a)) << a;
}
