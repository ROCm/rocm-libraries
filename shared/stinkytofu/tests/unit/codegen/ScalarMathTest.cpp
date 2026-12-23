// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>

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
                const std::vector<Op>& srcs) {
    EXPECT_EQ(s.opcode, op);
    EXPECT_EQ(s.dst, dst);
    EXPECT_EQ(s.srcs, srcs);
    EXPECT_FALSE(s.comment.empty());
}

enum : MathReg { Q, N, R, G, T, W, S };

constexpr uint32_t M32 = 0xFFFFFFFFu;

// Runs a sequence on 32-bit registers, SCC as the ISA sets it; register handles are indices.
uint32_t run(const MathSequence& seq, std::vector<uint32_t>& regs, bool* sccOut = nullptr) {
    bool scc = false;
    for (const auto& s : seq) {
        auto src = [&](size_t i) -> uint64_t {
            const auto& o = s.srcs.at(i);
            return o.isImm ? o.imm : regs.at(o.reg);
        };
        uint64_t v = 0;
        switch (s.opcode) {
            case logical::SMovB32:
                v = src(0);
                break;
            case logical::SAddU32:
                v = src(0) + src(1);
                scc = v >> 32;
                break;
            case logical::SAddCU32:
                v = src(0) + src(1) + scc;
                scc = v >> 32;
                break;
            case logical::SSubU32:
                v = src(0) - src(1);
                scc = src(1) > src(0);
                break;
            case logical::SMulI32:
                v = src(0) * src(1);
                break;
            case logical::SMulHIU32:
                v = (src(0) * src(1)) >> 32;
                break;
            case logical::SLShiftRightB32:
                v = src(0) >> (src(1) & 31);
                scc = v != 0;
                break;
            case logical::SAndB32:
                v = src(0) & src(1);
                scc = v != 0;
                break;
            case logical::SCmpLtU32:
                scc = src(0) < src(1);
                break;
            case logical::SCmpGeU32:
                scc = src(0) >= src(1);
                break;
            default:
                ADD_FAILURE() << "not modelled: " << logical::getOpcodeName(s.opcode);
        }
        if (s.dst) regs.at(*s.dst) = static_cast<uint32_t>(v);
    }
    if (sccOut) *sccOut = scc;
    return regs.at(Q);
}

// The divisors of the exactness tests: 1..2048 and edge divisors up to 2^32 - 1.
std::vector<uint32_t> wideDivisors() {
    std::vector<uint32_t> ds;
    for (uint32_t d = 1; d <= 2048; ++d) ds.push_back(d);
    for (unsigned k = 11; k < 32; ++k)
        for (uint64_t d : {(uint64_t(1) << k) - 1, uint64_t(1) << k, (uint64_t(1) << k) + 1})
            ds.push_back(uint32_t(d));
    for (unsigned k = 0; k < 30; ++k) ds.push_back(3u << k), ds.push_back(5u << k);
    // 0x8002A557 and 0xA9735A1D take the 33-bit magic with shift 64.
    for (uint32_t d :
         {0x7FFFFFFFu, 0x80000001u, 0x8002A557u, 0x9E3779B1u, 0xA9735A1Du, 0xFFFFFFFBu, M32})
        ds.push_back(d);
    std::sort(ds.begin(), ds.end());
    ds.erase(std::unique(ds.begin(), ds.end()), ds.end());
    return ds;
}

// k*d - 1, k*d, k*d + 1 near 0, 2^31 and 2^32 - 1, and random values.
std::vector<uint32_t> numerators(uint32_t d, uint64_t& rng) {
    std::vector<uint32_t> ns;
    for (uint64_t base : {uint64_t(0), uint64_t(1) << 31, uint64_t(M32)})
        for (int64_t k = int64_t(base / d) - 1; k <= int64_t(base / d) + 1; ++k)
            for (int64_t o : {-1, 0, 1})
                if (int64_t v = k * int64_t(d) + o; v >= 0 && v <= int64_t(M32))
                    ns.push_back(uint32_t(v));
    for (int i = 0; i < 16; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        ns.push_back(uint32_t(rng >> 32));
    }
    return ns;
}

}  // namespace

TEST(ScalarMathTest, ExactMagicProof) {
    // n / 3 = mulhi(n, 0xAAAAAAAB) >> 1; one more or one less is not proven.
    EXPECT_TRUE(isExactMagic(0xAAAAAAABu, 3, 32, 33));
    EXPECT_FALSE(isExactMagic(0xAAAAAAAAu, 3, 32, 33));
    EXPECT_FALSE(isExactMagic(0xAAAAAAACu, 3, 32, 33));
    // Today's magic for 320 (2^33 / 320 + 1, shift 33) is proven for 26-bit n, not 32-bit.
    EXPECT_FALSE(isExactMagic((1ull << 33) / 320 + 1, 320, 32, 33));
    EXPECT_TRUE(isExactMagic((1ull << 33) / 320 + 1, 320, 26, 33));
    // 33-bit magics: 7 (shift 35) and 2^32 - 1 (shift 64).
    EXPECT_TRUE(isExactMagic((1ull << 32) + 0x24924925u, 7, 32, 35));
    EXPECT_FALSE(isExactMagic((1ull << 32) + 0x24924924u, 7, 32, 35));
    EXPECT_TRUE(isExactMagic((1ull << 32) + 2, M32, 32, 64));
    EXPECT_FALSE(isExactMagic((1ull << 32) + 1, M32, 32, 64));
    // Outside the domain.
    EXPECT_FALSE(isExactMagic(1ull << 33, 3, 32, 33));
    EXPECT_FALSE(isExactMagic(0xAAAAAAABu, 0, 32, 33));
    EXPECT_FALSE(isExactMagic(0xAAAAAAABu, 3, 0, 33));
    EXPECT_FALSE(isExactMagic(0xAAAAAAABu, 3, 32, 31));
    EXPECT_FALSE(isExactMagic(0xAAAAAAABu, 3, 32, 65));
}

TEST(ScalarMathTest, DivideFormPerDivisor) {
    using L = logical::Opcode;
    auto shr = logical::SLShiftRightB32;
    auto hi = logical::SMulHIU32;
    auto ops = [](uint32_t d) {
        auto seq = scalarStaticDivideUInt32(Q, R, N, d, T, false);
        EXPECT_TRUE(seq) << d;
        return seq ? opcodes(*seq) : std::vector<L>{};
    };
    EXPECT_EQ(ops(16), (std::vector<L>{shr}));
    EXPECT_EQ(ops(641), (std::vector<L>{hi}));           // 641 * 6700417 = 2^32 + 1
    EXPECT_EQ(ops(96), (std::vector<L>{shr, hi}));       // pre-shift: (n >> 5) / 3
    EXPECT_EQ(ops(3), (std::vector<L>{hi, shr}));        // no pre-shift
    EXPECT_EQ(ops(10), (std::vector<L>{hi, shr}));       // shorter than (n >> 1) / 5
    EXPECT_EQ(ops(14), (std::vector<L>{shr, hi, shr}));  // (n >> 1) / 7
    EXPECT_EQ(ops(M32), (std::vector<L>{hi, shr}));
    EXPECT_EQ(ops(7), (std::vector<L>{hi, logical::SSubU32, shr, logical::SAddU32, shr}));
    EXPECT_EQ(ops(0x8002A557u), ops(7));  // above 2^31 too

    auto d96 = scalarStaticDivideUInt32(Q, R, N, 96, T, true);
    ASSERT_TRUE(d96);
    ASSERT_EQ(d96->size(), 4u);
    expectStep((*d96)[0], shr, Q, {Op::Reg(N), Op::Imm(5)});
    expectStep((*d96)[1], hi, Q, {Op::Reg(Q), Op::Imm(0x55555556)});
    expectStep((*d96)[2], logical::SMulI32, T, {Op::Reg(Q), Op::Imm(96)});
    expectStep((*d96)[3], logical::SSubU32, R, {Op::Reg(N), Op::Reg(T)});
    auto d320 = scalarStaticDivideUInt32(Q, R, N, 320, T, false);
    ASSERT_TRUE(d320);
    ASSERT_EQ(d320->size(), 2u);
    expectStep((*d320)[0], shr, Q, {Op::Reg(N), Op::Imm(6)});
    expectStep((*d320)[1], hi, Q, {Op::Reg(Q), Op::Imm(0x33333334)});
    auto d3 = scalarStaticDivideUInt32(Q, R, N, 3, T, false);
    ASSERT_TRUE(d3);
    ASSERT_EQ(d3->size(), 2u);
    expectStep((*d3)[0], hi, Q, {Op::Reg(N), Op::Imm(0xAAAAAAAB)});
    expectStep((*d3)[1], shr, Q, {Op::Reg(Q), Op::Imm(1)});
    auto d7 = scalarStaticDivideUInt32(Q, R, N, 7, T, false);
    ASSERT_TRUE(d7);
    ASSERT_EQ(d7->size(), 5u);
    expectStep((*d7)[0], hi, T, {Op::Reg(N), Op::Imm(0x24924925)});
    expectStep((*d7)[1], logical::SSubU32, Q, {Op::Reg(N), Op::Reg(T)});
    expectStep((*d7)[2], shr, Q, {Op::Reg(Q), Op::Imm(1)});
    expectStep((*d7)[3], logical::SAddU32, Q, {Op::Reg(Q), Op::Reg(T)});
    expectStep((*d7)[4], shr, Q, {Op::Reg(Q), Op::Imm(2)});
    auto d16 = scalarStaticDivideUInt32(Q, R, N, 16, T, true);
    ASSERT_TRUE(d16);
    ASSERT_EQ(d16->size(), 2u);
    expectStep((*d16)[0], shr, Q, {Op::Reg(N), Op::Imm(4)});
    expectStep((*d16)[1], logical::SAndB32, R, {Op::Imm(15), Op::Reg(N)});
    auto move = scalarStaticDivideUInt32(Q, R, N, 1, T, false);
    ASSERT_TRUE(move);
    ASSERT_EQ(move->size(), 1u);
    expectStep((*move)[0], logical::SMovB32, Q, {Op::Reg(N)});
    auto none = scalarStaticDivideUInt32(Q, R, Q, 1, T, false);
    ASSERT_TRUE(none);
    EXPECT_TRUE(none->empty());
}

TEST(ScalarMathTest, DivideIsExactForEveryForm) {
    uint64_t rng = 1;
    unsigned wide = 0;
    for (uint32_t d : wideDivisors()) {
        auto qr = scalarStaticDivideUInt32(Q, R, N, d, T, true);
        auto inPlace = scalarStaticDivideUInt32(Q, R, Q, d, T, false);
        ASSERT_TRUE(qr && inPlace) << d;
        ASSERT_LE(qr->size(), 7u) << d;
        wide += d <= 2048 && inPlace->size() == 5;
        for (uint32_t n : numerators(d, rng)) {
            std::vector<uint32_t> regs{0xDEAD, n, 0xDEAD, 0, 0xDEAD, 0, 0};
            ASSERT_EQ(run(*qr, regs), n / d) << n << " / " << d;
            ASSERT_EQ(regs[R], n % d) << n << " % " << d;
            ASSERT_EQ(regs[N], n);
            std::vector<uint32_t> self{n, 0, 0, 0, 0xDEAD, 0, 0};
            ASSERT_EQ(run(*inPlace, self), n / d) << n << " / " << d << " in place";
        }
    }
    EXPECT_EQ(wide, 348u);  // the odd divisors in 1..2048 with no proven 32-bit magic
}

TEST(ScalarMathTest, DivideChecks) {
    EXPECT_FALSE(scalarStaticDivideUInt32(Q, R, N, 0, T, false));
    EXPECT_FALSE(scalarStaticDivideUInt32(Q, R, N, 7, Q, false));  // tmp is q
    EXPECT_FALSE(scalarStaticDivideUInt32(Q, R, N, 7, N, false));  // tmp is n
    EXPECT_FALSE(scalarStaticDivideUInt32(Q, R, Q, 96, T, true));  // q is n with remainder
    EXPECT_FALSE(scalarStaticDivideUInt32(Q, Q, N, 96, T, true));  // r is q
    EXPECT_TRUE(scalarStaticDivideUInt32(Q, N, N, 96, T, true));   // r may be n
    EXPECT_TRUE(scalarStaticDivideUInt32(Q, Q, Q, 7, T, false));   // r is unused
}

TEST(ScalarMathTest, CeilDivideUInt32) {
    using L = logical::Opcode;
    auto pow2 = scalarStaticCeilDivideUInt32(Q, N, 16, T);
    ASSERT_TRUE(pow2);
    ASSERT_EQ(pow2->size(), 3u);
    expectStep((*pow2)[0], logical::SLShiftRightB32, Q, {Op::Reg(N), Op::Imm(4)});
    expectStep((*pow2)[1], logical::SAndB32, T, {Op::Imm(15), Op::Reg(N)});
    expectStep((*pow2)[2], logical::SAddCU32, Q, {Op::Reg(Q), Op::Imm(0)});
    auto d96 = scalarStaticCeilDivideUInt32(Q, N, 96, T);
    ASSERT_TRUE(d96);
    ASSERT_EQ(d96->size(), 5u);
    expectStep((*d96)[2], logical::SMulI32, T, {Op::Reg(Q), Op::Imm(96)});
    expectStep((*d96)[3], logical::SCmpLtU32, std::nullopt, {Op::Reg(T), Op::Reg(N)});
    expectStep((*d96)[4], logical::SAddCU32, Q, {Op::Reg(Q), Op::Imm(0)});
    auto d7 = scalarStaticCeilDivideUInt32(Q, N, 7, T);
    ASSERT_TRUE(d7);
    EXPECT_EQ(opcodes(*d7),
              (std::vector<L>{logical::SMulHIU32, logical::SSubU32, logical::SLShiftRightB32,
                              logical::SAddU32, logical::SLShiftRightB32, logical::SMulI32,
                              logical::SCmpLtU32, logical::SAddCU32}));
    auto move = scalarStaticCeilDivideUInt32(Q, N, 1, T);
    ASSERT_TRUE(move);
    EXPECT_EQ(opcodes(*move), (std::vector<L>{logical::SMovB32}));
    auto none = scalarStaticCeilDivideUInt32(Q, Q, 1, T);
    ASSERT_TRUE(none);
    EXPECT_TRUE(none->empty());

    uint64_t rng = 2;
    for (uint32_t d : wideDivisors()) {
        auto seq = scalarStaticCeilDivideUInt32(Q, N, d, T);
        ASSERT_TRUE(seq) << d;
        for (uint32_t n : numerators(d, rng)) {
            std::vector<uint32_t> regs{0xDEAD, n, 0, 0, 0xDEAD, 0, 0};
            ASSERT_EQ(run(*seq, regs), n / d + (n % d != 0)) << n << " / " << d;
        }
    }

    EXPECT_FALSE(scalarStaticCeilDivideUInt32(Q, N, 0, T));
    EXPECT_FALSE(scalarStaticCeilDivideUInt32(Q, Q, 16, T));  // q is n
    EXPECT_FALSE(scalarStaticCeilDivideUInt32(Q, N, 96, Q));  // tmp is q
    EXPECT_FALSE(scalarStaticCeilDivideUInt32(Q, N, 16, N));  // tmp is n
}

TEST(ScalarMathTest, CeilDivideIsAddThenShift) {
    auto seq = scalarStaticCeilDivideUInt31(Q, N, 16, T);
    ASSERT_TRUE(seq);
    ASSERT_EQ(seq->size(), 2u);
    expectStep((*seq)[0], logical::SAddU32, Q, {Op::Reg(N), Op::Imm(15)});
    expectStep((*seq)[1], logical::SLShiftRightB32, Q, {Op::Reg(Q), Op::Imm(4)});
    auto top = scalarStaticCeilDivideUInt31(Q, Q, 1u << 31, T);
    ASSERT_TRUE(top);
    EXPECT_EQ((*top)[0].srcs[1], Op::Imm(0x7FFFFFFF));
    EXPECT_EQ((*top)[1].srcs[1], Op::Imm(31));
}

TEST(ScalarMathTest, CeilDivideByOneIsAMove) {
    auto move = scalarStaticCeilDivideUInt31(Q, N, 1, T);
    ASSERT_TRUE(move);
    ASSERT_EQ(move->size(), 1u);
    expectStep((*move)[0], logical::SMovB32, Q, {Op::Reg(N)});
    auto none = scalarStaticCeilDivideUInt31(Q, Q, 1, T);
    ASSERT_TRUE(none);
    EXPECT_TRUE(none->empty());
}

TEST(ScalarMathTest, CeilDivideUInt31OtherDivisorsAddThenDivide) {
    auto d96 = scalarStaticCeilDivideUInt31(Q, N, 96, T);
    ASSERT_TRUE(d96);
    ASSERT_EQ(d96->size(), 3u);
    expectStep((*d96)[0], logical::SAddU32, Q, {Op::Reg(N), Op::Imm(95)});
    expectStep((*d96)[1], logical::SLShiftRightB32, Q, {Op::Reg(Q), Op::Imm(5)});
    expectStep((*d96)[2], logical::SMulHIU32, Q, {Op::Reg(Q), Op::Imm(0x55555556)});
    auto d7 = scalarStaticCeilDivideUInt31(Q, N, 7, T);
    ASSERT_TRUE(d7);
    ASSERT_EQ(d7->size(), 6u);
    expectStep((*d7)[1], logical::SMulHIU32, T, {Op::Reg(Q), Op::Imm(0x24924925)});

    uint64_t rng = 3;
    for (uint32_t d : wideDivisors()) {
        auto seq = scalarStaticCeilDivideUInt31(Q, N, d, T);
        auto inPlace = scalarStaticCeilDivideUInt31(Q, Q, d, T);
        ASSERT_TRUE(seq && inPlace) << d;
        for (uint32_t n : numerators(d, rng)) {
            std::vector<uint32_t> regs{0xDEAD, n, 0, 0, 0xDEAD, 0, 0};
            std::vector<uint32_t> self{n, 0, 0, 0, 0xDEAD, 0, 0};
            uint32_t got = run(*seq, regs);
            ASSERT_EQ(run(*inPlace, self), got) << n << " / " << d;
            if (uint64_t(n) + d - 1 <= M32)
                ASSERT_EQ(got, n / d + (n % d != 0)) << n << " / " << d;
            else  // n + divisor-1 wraps: ceil(wrapped / d)
                ASSERT_EQ(got, uint32_t(n + d - 1) / d) << n << " / " << d;
        }
    }
    std::vector<uint32_t> top{0, M32 - 94, 0, 0, 0, 0, 0};  // 2^32 - 95 + 95 wraps to 0
    EXPECT_EQ(run(*d96, top), 0u);

    EXPECT_FALSE(scalarStaticCeilDivideUInt31(Q, N, 0, T));
    EXPECT_FALSE(scalarStaticCeilDivideUInt31(Q, N, 7, Q));  // tmp is q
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

TEST(ScalarMathTest, EdgeTileUInt32) {
    auto pow2 = scalarStaticIsEdgeTileUInt32(T, W, S, 256);
    ASSERT_TRUE(pow2);
    ASSERT_EQ(pow2->size(), 2u);
    expectStep((*pow2)[0], logical::SLShiftRightB32, T, {Op::Reg(S), Op::Imm(8)});
    expectStep((*pow2)[1], logical::SCmpGeU32, std::nullopt, {Op::Reg(W), Op::Reg(T)});
    auto other = scalarStaticIsEdgeTileUInt32(T, W, S, 96);
    ASSERT_TRUE(other);
    ASSERT_EQ(other->size(), 3u);
    expectStep((*other)[0], logical::SMulI32, T, {Op::Reg(W), Op::Imm(96)});
    expectStep((*other)[1], logical::SSubU32, T, {Op::Reg(S), Op::Reg(T)});
    expectStep((*other)[2], logical::SCmpLtU32, std::nullopt, {Op::Reg(T), Op::Imm(96)});
    auto one = scalarStaticIsEdgeTileUInt32(T, W, S, 1);
    ASSERT_TRUE(one);
    ASSERT_EQ(one->size(), 1u);
    expectStep((*one)[0], logical::SCmpGeU32, std::nullopt, {Op::Reg(W), Op::Reg(S)});

    EXPECT_FALSE(scalarStaticIsEdgeTileUInt32(T, W, S, 0));
    for (uint32_t mt : {1u, 16u, 96u}) {
        EXPECT_FALSE(scalarStaticIsEdgeTileUInt32(W, W, S, mt)) << mt;  // tmp is wg
        EXPECT_FALSE(scalarStaticIsEdgeTileUInt32(S, W, S, mt)) << mt;  // tmp is size
    }
}

// SCC == ((wg + 1) * MT > size) for wg < ceil(size / MT), any 32-bit size; for a power of two
// any wg. 2^32 - 15 with MT 16: the last wg is 2^28 - 1, where (wg + 1) * MT wraps to 0.
TEST(ScalarMathTest, EdgeTileUInt32IsExact) {
    uint64_t rng = 4;
    auto edge = [](const MathSequence& seq, uint32_t wg, uint32_t size) {
        std::vector<uint32_t> regs{0, 0, 0, 0, 0xDEAD, wg, size};
        bool scc = false;
        run(seq, regs, &scc);
        EXPECT_EQ(regs[W], wg);
        EXPECT_EQ(regs[S], size);
        return scc;
    };
    for (uint32_t mt : wideDivisors()) {
        auto seq = scalarStaticIsEdgeTileUInt32(T, W, S, mt);
        ASSERT_TRUE(seq) << mt;
        const bool pow2 = std::has_single_bit(mt);
        auto sizes = numerators(mt, rng);
        for (uint64_t s : {uint64_t(1) << 31, (uint64_t(1) << 32) - mt, uint64_t(M32)})
            for (int64_t o : {-1, 0, 1})
                if (int64_t v = int64_t(s) + o; v >= 0 && v <= int64_t(M32))
                    sizes.push_back(uint32_t(v));
        for (uint32_t size : sizes) {
            const uint64_t nwg = (uint64_t(size) + mt - 1) / mt;
            std::vector<uint64_t> wgs{0, 1, 2, nwg / 2, nwg - 2, nwg - 1};
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            if (nwg) wgs.push_back((rng >> 32) % nwg);
            if (pow2) wgs.insert(wgs.end(), {nwg, nwg + 1, M32});
            for (uint64_t wg : wgs) {
                if (wg > M32 || (wg >= nwg && !pow2)) continue;
                const bool want = (unsigned __int128)(wg + 1) * mt > size;
                ASSERT_EQ(edge(*seq, uint32_t(wg), size), want)
                    << "wg " << wg << " size " << size << " MT " << mt;
            }
        }
    }
    auto d16 = scalarStaticIsEdgeTileUInt32(T, W, S, 16);
    ASSERT_TRUE(d16);
    EXPECT_TRUE(edge(*d16, 0x0FFFFFFF, M32 - 14));
    EXPECT_FALSE(edge(*d16, 0x0FFFFFFE, M32 - 14));
    // Past the grid the general form does not hold: MT 96, size 32, wg 2 wraps size - wg * MT.
    auto d96 = scalarStaticIsEdgeTileUInt32(T, W, S, 96);
    ASSERT_TRUE(d96);
    EXPECT_FALSE(edge(*d96, 2, 32));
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
    auto noBlock = scalarStaticPaddedOffset(Q, W, 384, 0, 16, 0, T);  // block 0: no padding
    ASSERT_TRUE(noBlock);
    ASSERT_EQ(noBlock->size(), 1u);
    expectStep((*noBlock)[0], logical::SMulI32, Q, {Op::Reg(W), Op::Imm(384)});
    auto anyBlock = scalarStaticPaddedOffset(Q, W, 24576, 1536, 16, 0, T);  // 1536 is not 2^k
    ASSERT_TRUE(anyBlock);
    ASSERT_EQ(anyBlock->size(), 1u);
    expectStep((*anyBlock)[0], logical::SMulI32, Q, {Op::Reg(W), Op::Imm(24576 + 16 * 16)});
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
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 2048, 96, 16, 0, T));  // no divideTmp
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 2048, 96, 16, 0, T, Q));
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 2048, 96, 16, 0, T, T));
    EXPECT_TRUE(scalarStaticPaddedOffset(Q, W, 2048, 96, 16, 0, T, N));
    EXPECT_FALSE(scalarStaticPaddedOffset(Q, W, 0x80000000u, 2, 2, 0, T));  // does not fit
}

TEST(ScalarMathTest, PaddedOffsetAnyBlockIsExact) {
    // Blocks that are not powers of two divide exactly: (n >> a) / odd, or the 33-bit magic
    // (7, 19) with divideTmp. w*stride stays below 2^32.
    uint64_t rng = 7;
    for (uint32_t block : {3u, 6u, 7u, 19u, 96u, 640u, 1536u, 3072u, 6u * 1024u}) {
        for (uint32_t stride : {1u, 384u, 1000u, 2048u, 4097u, 32768u, 1u << 20}) {
            if (stride % block == 0) continue;
            for (uint32_t pad : {8u, 16u}) {
                for (uint32_t c : {0u, 4352u}) {
                    auto seq = scalarStaticPaddedOffset(Q, W, stride, block, pad, c, T, N);
                    ASSERT_TRUE(seq) << block << " " << stride;
                    for (const auto& s : *seq)  // no s_add_u32 x, x, 0
                        EXPECT_FALSE(s.opcode == logical::SAddU32 && s.srcs[1] == Op::Imm(0));
                    std::vector<uint32_t> ws{0, 1, 2, 15, 16, uint32_t(M32 / stride)};
                    for (int i = 0; i < 64; ++i) {
                        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                        ws.push_back(uint32_t((rng >> 32) % (uint64_t(M32 / stride) + 1)));
                    }
                    for (uint32_t w : ws) {
                        std::vector<uint32_t> regs(7, 0xDEADBEEF);
                        regs[W] = w;
                        const uint64_t o = uint64_t(w) * stride;
                        EXPECT_EQ(run(*seq, regs), uint32_t(o + o / block * pad + c))
                            << block << " " << stride << " " << w;
                    }
                }
            }
        }
    }
    // The 33-bit magic writes divideTmp; a power of two or a 32-bit magic does not.
    auto wide = scalarStaticPaddedOffset(Q, W, 1000, 7, 16, 0, T, N);
    ASSERT_TRUE(wide);
    EXPECT_EQ((*wide)[1].opcode, logical::SMulHIU32);
    EXPECT_EQ((*wide)[1].dst, std::optional<MathReg>(N));
    auto pre = scalarStaticPaddedOffset(Q, W, 1024, 1536, 16, 0, T, N);
    ASSERT_TRUE(pre);
    EXPECT_EQ(opcodes(*pre), (std::vector<logical::Opcode>{
                                 logical::SMulI32, logical::SLShiftRightB32, logical::SMulHIU32,
                                 logical::SMulI32, logical::SAddU32}));
}

TEST(ScalarMathTest, AlignDown) {
    auto seq = vectorStaticAlignDown(Q, N, 128);
    ASSERT_TRUE(seq);
    ASSERT_EQ(seq->size(), 1u);
    expectStep((*seq)[0], logical::VAndB32, Q, {Op::Imm(0xFFFFFF80), Op::Reg(N)});
    for (uint32_t a : {0u, 3u, 96u}) EXPECT_FALSE(vectorStaticAlignDown(Q, N, a)) << a;
}

TEST(ScalarMathTest, High16) {
    auto seq = scalarHigh16(Q, N);
    ASSERT_TRUE(seq);
    ASSERT_EQ(seq->size(), 1u);
    expectStep((*seq)[0], logical::SLShiftRightB32, Q, {Op::Reg(N), Op::Imm(16)});
    uint64_t rng = 11;
    for (uint32_t n : numerators(65536, rng)) {
        std::vector<uint32_t> regs(S + 1, 0);
        regs[N] = n;
        EXPECT_EQ(run(*seq, regs), (n & 0xFFFF0000u) >> 16) << n;
    }
}

TEST(ScalarMathTest, StaticRemainderUInt32) {
    auto one = scalarStaticRemainderUInt32(Q, N, 1);
    ASSERT_TRUE(one);
    ASSERT_EQ(one->size(), 1u);
    expectStep((*one)[0], logical::SMovB32, Q, {Op::Imm(0)});
    auto eight = scalarStaticRemainderUInt32(Q, N, 8);
    ASSERT_TRUE(eight);
    ASSERT_EQ(eight->size(), 1u);
    expectStep((*eight)[0], logical::SAndB32, Q, {Op::Reg(N), Op::Imm(7)});
    EXPECT_TRUE(scalarStaticRemainderUInt32(N, N, 8));  // in place
    for (uint32_t d : {0u, 3u, 96u}) EXPECT_FALSE(scalarStaticRemainderUInt32(Q, N, d)) << d;
    uint64_t rng = 12;
    for (unsigned k = 0; k < 32; ++k) {
        const uint32_t d = 1u << k;
        auto seq = scalarStaticRemainderUInt32(Q, N, d);
        ASSERT_TRUE(seq);
        for (uint32_t n : numerators(d, rng)) {
            std::vector<uint32_t> regs(S + 1, 0);
            regs[N] = n;
            EXPECT_EQ(run(*seq, regs), n % d) << n << " % " << d;
        }
    }
}

TEST(ScalarMathTest, StaticEvenSplitCount) {
    auto one = scalarStaticEvenSplitCount(Q, N, G, 1, T);
    ASSERT_TRUE(one);
    ASSERT_EQ(one->size(), 1u);
    expectStep((*one)[0], logical::SMovB32, Q, {Op::Reg(N)});
    auto inPlace = scalarStaticEvenSplitCount(N, N, G, 1, T);
    ASSERT_TRUE(inPlace);
    EXPECT_TRUE(inPlace->empty());
    auto eight = scalarStaticEvenSplitCount(Q, N, G, 8, T);
    ASSERT_TRUE(eight);
    ASSERT_EQ(eight->size(), 4u);
    expectStep((*eight)[0], logical::SLShiftRightB32, Q, {Op::Reg(N), Op::Imm(3)});
    expectStep((*eight)[1], logical::SAndB32, T, {Op::Reg(N), Op::Imm(7)});
    expectStep((*eight)[2], logical::SCmpLtU32, std::nullopt, {Op::Reg(G), Op::Reg(T)});
    expectStep((*eight)[3], logical::SAddCU32, Q, {Op::Reg(Q), Op::Imm(0)});
    for (uint32_t d : {0u, 3u, 96u}) EXPECT_FALSE(scalarStaticEvenSplitCount(Q, N, G, d, T)) << d;
    EXPECT_FALSE(scalarStaticEvenSplitCount(N, N, G, 8, T));  // dst is n
    EXPECT_FALSE(scalarStaticEvenSplitCount(G, N, G, 8, T));  // dst is g
    for (MathReg t : {Q, N, G}) EXPECT_FALSE(scalarStaticEvenSplitCount(Q, N, G, 8, t)) << t;
    uint64_t rng = 13;
    for (unsigned k = 0; k < 32; ++k) {
        const uint32_t groups = 1u << k;
        auto seq = scalarStaticEvenSplitCount(Q, N, G, groups, T);
        ASSERT_TRUE(seq);
        for (uint32_t n : numerators(groups, rng))
            for (uint32_t g : {0u, 1u, groups - 1, groups, n % groups, M32}) {
                std::vector<uint32_t> regs(S + 1, 0);
                regs[N] = n;
                regs[G] = g;
                EXPECT_EQ(run(*seq, regs), n / groups + (g < n % groups ? 1u : 0u))
                    << n << " " << g << " " << groups;
            }
    }
}

TEST(ScalarMathTest, StaticQueueSelect) {
    auto one = scalarStaticQueueSelect(Q, N, W, 1);
    ASSERT_TRUE(one);
    ASSERT_EQ(one->size(), 2u);
    expectStep((*one)[0], logical::SAddU32, Q, {Op::Reg(N), Op::Reg(W)});
    expectStep((*one)[1], logical::SSubU32, Q, {Op::Reg(Q), Op::Imm(1)});
    for (uint32_t q : {0u, 2u, 3u, 8u}) EXPECT_FALSE(scalarStaticQueueSelect(Q, N, W, q)) << q;
    uint64_t rng = 14;
    for (MathReg dst : {Q, N, W}) {  // dst may be total or grid
        auto seq = scalarStaticQueueSelect(dst, N, W, 1);
        ASSERT_TRUE(seq);
        for (uint32_t total : numerators(1, rng))
            for (uint32_t grid : {0u, 1u, 2u, 0x7FFFFFFFu, M32 - 1, M32, total}) {
                std::vector<uint32_t> regs(S + 1, 0);
                regs[N] = total;
                regs[W] = grid;
                auto expected = regs;
                expected[dst] = total + grid - 1u;  // and nothing else, no queue index
                run(*seq, regs);
                EXPECT_EQ(regs, expected) << total << " " << grid;
            }
    }
}
