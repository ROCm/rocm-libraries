/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#ifndef TENSILE_YAML
#include <Tensile/Serialization/ContractionPredicates.hpp>
#include <Tensile/msgpack/MessagePack.hpp>
#endif

#include <sstream>
#include <string>
#include "DeviceTestUtils.hpp"

TEST(Predicates, ArithmeticIntensity)
{
    using namespace TensileLite;

    ContractionProblemGemm a = ContractionProblemGemm::GEMM(
        false, true, 1000, 1500, 500, 2000, 2000, 2000, 3.0, false, 1); // 88.4
    ContractionProblemGemm b = ContractionProblemGemm::GEMM(
        false, true, 500, 1000, 1000, 2000, 2000, 2000, 0.0, false, 5); // 125
    ContractionProblemGemm c = ContractionProblemGemm::GEMM(
        false, true, 2000, 100, 2000, 2000, 2000, 2000, 1.0, false, 10); // 43.5
    ContractionProblemGemm d = ContractionProblemGemm::GEMM(
        false, true, 2000, 2000, 450, 2000, 2000, 2000, 2.0, false, 1); // 92.04

    auto pg1 = std::make_shared<Predicates::Contraction::AIGreaterThanEqual>(100);
    auto pg2 = std::make_shared<Predicates::Contraction::AIGreaterThanEqual>(75);
    auto pl1 = std::make_shared<Predicates::Contraction::AILessThanEqual>(100);
    auto pl2 = std::make_shared<Predicates::Contraction::AILessThanEqual>(75);

    EXPECT_EQ(false, (*pg1)(a));
    EXPECT_EQ(true, (*pg2)(a));
    EXPECT_EQ(true, (*pl1)(a));
    EXPECT_EQ(false, (*pl2)(a));

    EXPECT_EQ(true, (*pg1)(b));
    EXPECT_EQ(true, (*pg2)(b));
    EXPECT_EQ(false, (*pl1)(b));
    EXPECT_EQ(false, (*pl2)(b));

    EXPECT_EQ(false, (*pg1)(c));
    EXPECT_EQ(false, (*pg2)(c));
    EXPECT_EQ(true, (*pl1)(c));
    EXPECT_EQ(true, (*pl2)(c));

    EXPECT_EQ(false, (*pg1)(d));
    EXPECT_EQ(true, (*pg2)(d));
    EXPECT_EQ(true, (*pl1)(d));
    EXPECT_EQ(false, (*pl2)(d));
}

// ----------------------------------------------------------------------------
// WorkgroupMappingXCCCheck: CPU-only tests with injected cuCount (ROCM-2963).
// These use the test-only constructor so we don't need a GPU. See
// docs/solution-selection-unit-test-pattern.md.
// ----------------------------------------------------------------------------

TEST(Predicates, WorkgroupMappingXCCCheck_DeviceQueryIsEvaluationOnly)
{
    using namespace TensileLite;
    // Deserialization and a library write only construct the predicate.
    // Construction must not query a device, including on a machine with none.
    Predicates::Contraction::WorkgroupMappingXCCCheck skipped(std::array<int, 2>{-1, -1});
    Predicates::Contraction::WorkgroupMappingXCCCheck checked(std::array<int, 2>{4, -1});

    auto problem = ContractionProblemGemm::GEMM(
        false, false, 1024, 1024, 1024, 1024, 1024, 1024, 1.0, false, 1);

    // value[0] == -1 skips the check, so evaluation does not need a device either.
    EXPECT_TRUE(skipped(problem));

    if(TensileLite::TestUtils::deviceCountOrFail() == 0)
    {
        EXPECT_THROW(checked(problem), std::runtime_error);
        return;
    }
    EXPECT_NO_THROW(checked(problem));
}

TEST(Predicates, WorkgroupMappingXCCCheck_ZeroCuCountRejects)
{
    using namespace TensileLite;
    // 0 % 4 == 0, so a count that was not published yet used to accept the
    // kernel. A count of 0 is not a device the check can pass.
    auto pred = std::make_shared<Predicates::Contraction::WorkgroupMappingXCCCheck>(
        std::array<int, 2>{4, -1}, 0u);
    auto problem = ContractionProblemGemm::GEMM(false, false, 1024, 1024, 1024, 1024, 1024, 1024,
                                                 1.0, false, 1);
    EXPECT_FALSE((*pred)(problem));
}

TEST(Predicates, WorkgroupMappingXCCCheck_38CU_XCC4_Fails)
{
    using namespace TensileLite;
    // 38 % 4 != 0 -> predicate must reject (would have caught ROCM-2963).
    auto pred = std::make_shared<Predicates::Contraction::WorkgroupMappingXCCCheck>(
        std::array<int, 2>{4, -1}, 38u);
    auto problem = ContractionProblemGemm::GEMM(false, false, 1024, 1024, 1024, 1024, 1024, 1024,
                                                 1.0, false, 1);
    EXPECT_FALSE((*pred)(problem)) << "38 CUs with XCC=4 should fail (38 % 4 != 0)";
}

TEST(Predicates, WorkgroupMappingXCCCheck_38CU_XCC1_Passes)
{
    using namespace TensileLite;
    // 38 % 1 == 0 -> predicate must accept (fix for ROCM-2963).
    auto pred = std::make_shared<Predicates::Contraction::WorkgroupMappingXCCCheck>(
        std::array<int, 2>{1, -1}, 38u);
    auto problem = ContractionProblemGemm::GEMM(false, false, 1024, 1024, 1024, 1024, 1024, 1024,
                                                 1.0, false, 1);
    EXPECT_TRUE((*pred)(problem)) << "38 CUs with XCC=1 should pass (38 % 1 == 0)";
}

TEST(Predicates, WorkgroupMappingXCCCheck_80CU_XCC4_Passes)
{
    using namespace TensileLite;
    // 80 % 4 == 0 -> predicate must accept.
    auto pred = std::make_shared<Predicates::Contraction::WorkgroupMappingXCCCheck>(
        std::array<int, 2>{4, -1}, 80u);
    auto problem = ContractionProblemGemm::GEMM(false, false, 1024, 1024, 1024, 1024, 1024, 1024,
                                                 1.0, false, 1);
    EXPECT_TRUE((*pred)(problem)) << "80 CUs with XCC=4 should pass (80 % 4 == 0)";
}

TEST(Predicates, WorkgroupMappingXCCCheck_XCCMinus1_AlwaysPasses)
{
    using namespace TensileLite;
    // value[0] == -1 means no check.
    auto pred = std::make_shared<Predicates::Contraction::WorkgroupMappingXCCCheck>(
        std::array<int, 2>{-1, -1}, 38u);
    auto problem = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 1.0, false, 1);
    EXPECT_TRUE((*pred)(problem)) << "XCC=-1 should always pass";
}

TEST(Predicates, WorkgroupMappingXCCCheck_FallbackTreatsXCCAs1)
{
    using namespace TensileLite;
    // When problem is cu-fallback, effective XCC is 1 so 38 % 1 == 0 -> pass.
    auto pred = std::make_shared<Predicates::Contraction::WorkgroupMappingXCCCheck>(
        std::array<int, 2>{4, -1}, 38u);
    auto problem = ContractionProblemGemm::GEMM(false, false, 1024, 1024, 1024, 1024, 1024, 1024,
                                                 1.0, false, 1);
    problem.setParams().setFallbackStatus(true);
    EXPECT_TRUE((*pred)(problem)) << "With fallback status, effective XCC=1 so 38 % 1 == 0";
}

// ----------------------------------------------------------------------------
// BufferStoreOffsetLimitCheck bounds the byte range a kernel's output stores
// can reach, so that solution selection never offers a shape the kernel would
// only partly write. The bound has to be the BufferOOB sentinel that
// KernelWriterAssembly.py programs as the store descriptor's num_records,
// 0xfffff000. A larger bound admits shapes whose stores the hardware discards
// past that offset, without raising a fault.
//
// Regression coverage for ROCM-31016, reported as
// https://github.com/ROCm/hipBLASLt/issues/2299.
//
// The M values below come from hardware rather than from arithmetic. Measured
// on an MI350X (gfx950) at N = 256, K = 48 in bfloat16: at M = 8,388,607, 22 of
// the 64 algorithms the heuristic offered returned success while leaving part
// of D unwritten, and every one of them had MacroTile1 = 256, which for this
// shape makes one workgroup's store extent span the whole tensor. M = 8,388,599
// is the largest M in the same geometry where all 64 ran clean.
// ----------------------------------------------------------------------------

namespace
{
    // Column-major bf16 D of M x N with ldd == M, which is the layout the
    // reported defect used.
    TensileLite::ContractionProblemGemm bf16ColumnMajorD(size_t m, size_t n, size_t k = 48)
    {
        using namespace TensileLite;
        return ContractionProblemGemm::GEMM_Strides(false,
                                                    false,
                                                    rocisa::DataType::BFloat16,
                                                    rocisa::DataType::BFloat16,
                                                    rocisa::DataType::BFloat16,
                                                    rocisa::DataType::BFloat16,
                                                    m,
                                                    n,
                                                    k,
                                                    /*batchSize=*/1,
                                                    /*lda=*/m,
                                                    /*aStride=*/-1,
                                                    /*ldb=*/k,
                                                    /*bStride=*/-1,
                                                    /*ldc=*/m,
                                                    /*cStride=*/-1,
                                                    /*ldd=*/m,
                                                    /*dStride=*/-1,
                                                    /*beta=*/0.0);
    }
}

TEST(Predicates, BufferStoreOffsetLimitCheck_PastSentinel_Rejected)
{
    using namespace TensileLite;
    // The shape that reproduced the defect. Its store extent lands between the
    // sentinel the kernel enforces and the 2^32 the predicate used to compare
    // against, so only the corrected threshold rejects it.
    constexpr size_t m          = 8388607;
    constexpr size_t n          = 256;
    constexpr size_t macroTile1 = 256;
    static_assert(m * n * 2 > 0xfffff000ull, "must exceed the sentinel the kernel enforces");
    static_assert(m * n * 2 < 4294967296ull, "must stay under the threshold the predicate used");

    auto pred = std::make_shared<Predicates::Contraction::BufferStoreOffsetLimitCheck>(macroTile1);
    EXPECT_FALSE((*pred)(bf16ColumnMajorD(m, n)))
        << "M=" << m << " N=" << n << " bf16: the store extent is " << (size_t)m * n * 2
        << " bytes, past the 4294963200-byte sentinel, so 22 of 64 offered algorithms left "
           "part of D unwritten on gfx950.";
}

TEST(Predicates, BufferStoreOffsetLimitCheck_BelowSentinel_Accepted)
{
    using namespace TensileLite;
    // The largest shape in this geometry that the kernel writes in full, and
    // the control the hardware measurement used: all 64 offered algorithms ran
    // clean here. Rejecting it would cost solutions for no reason, so this
    // holds the accepting side of the boundary one shape away from the test
    // above.
    constexpr size_t m          = 8388599;
    constexpr size_t n          = 256;
    constexpr size_t macroTile1 = 256;
    static_assert(m * n * 2 < 0xfffff000ull, "must stay within the sentinel");

    auto pred = std::make_shared<Predicates::Contraction::BufferStoreOffsetLimitCheck>(macroTile1);
    EXPECT_TRUE((*pred)(bf16ColumnMajorD(m, n)))
        << "M=" << m << " N=" << n << " bf16: extent " << (size_t)m * n * 2
        << " bytes fits within the sentinel and must remain selectable.";
}

TEST(Predicates, BufferStoreOffsetLimitCheck_ExactlyAtSentinel_RejectedConservatively)
{
    using namespace TensileLite;
    // One shape sits exactly on the sentinel: its last store begins at
    // extent - 2 and so is still in range, but the comparison is strict and
    // rejects it. Losing a single extent value is worth not having to reason
    // about how wide the final store of a tile is, which varies with the
    // vector width a solution uses. Recorded here so the choice is visible
    // rather than looking like an off-by-one.
    constexpr size_t n          = 256;
    constexpr size_t macroTile1 = 256;
    constexpr size_t m          = 0xfffff000ull / (n * 2);
    static_assert(m * n * 2 == 0xfffff000ull, "extent lands exactly on the sentinel");

    auto pred = std::make_shared<Predicates::Contraction::BufferStoreOffsetLimitCheck>(macroTile1);
    EXPECT_FALSE((*pred)(bf16ColumnMajorD(m, n)));
}

TEST(Predicates, BufferStoreOffsetLimitCheck_ReportedShape_Accepted)
{
    using namespace TensileLite;
    // The shape in the original report. It was rejected by the hardware on
    // ROCm 7.2.x, where the kernel's sentinel was 0x80000000, and runs
    // correctly now that the sentinel is 0xfffff000. It must stay selectable:
    // rejecting it would turn a fixed case back into a lost solution.
    auto pred = std::make_shared<Predicates::Contraction::BufferStoreOffsetLimitCheck>(256);
    EXPECT_TRUE((*pred)(bf16ColumnMajorD(5326464, 256)));
}

TEST(Predicates, BufferStoreOffsetLimitCheck_NarrowOutputUsesItsOwnWidth)
{
    using namespace TensileLite;
    // A workgroup re-bases along N, so the extent is one MacroTile1 of columns.
    // When N is smaller than MacroTile1 the tensor supplies the width, and a
    // tall output with only 8 columns stays selectable even though multiplying
    // by MacroTile1 would put it past the sentinel.
    constexpr size_t n          = 8;
    constexpr size_t macroTile1 = 256;
    constexpr size_t m          = 100000000;
    static_assert(m * n * 2 < 0xfffff000ull, "the real extent fits");
    static_assert(m * macroTile1 * 2 > 0xfffff000ull, "ignoring min() would not");

    auto pred = std::make_shared<Predicates::Contraction::BufferStoreOffsetLimitCheck>(macroTile1);
    EXPECT_TRUE((*pred)(bf16ColumnMajorD(m, n)));
}

// ----------------------------------------------------------------------------
// Narrowed-fact predicates: a solution generated for one call fact (UseBeta false,
// ActivationType none, UseBias 0, UseScaleAlphaVec 0, AssertSummationElementMultiple)
// carries the predicate below in its library problem predicate (Contractions.py; pinned
// by test_narrowed_control_preservation.py, which checks the same type names). The host
// evaluates it before using the solution: a call without the fact must be refused, a call
// with it accepted.
// ----------------------------------------------------------------------------

namespace
{
    // The shape of the narrowed-control fixture: bf16-sized NN, M=32, N=618, batch 1.
    TensileLite::ContractionProblemGemm narrowedFactCall(double beta, size_t k = 128)
    {
        return TensileLite::ContractionProblemGemm::GEMM(
            false, false, 32, 618, k, 32, k, 32, beta, false, 1);
    }
}

TEST(Predicates, NarrowedFact_BetaZero_RefusesNonZeroBeta)
{
    using namespace TensileLite;
    auto pred = std::make_shared<Predicates::Contraction::BetaZero>();
    EXPECT_EQ("BetaZero", pred->type());
    EXPECT_TRUE((*pred)(narrowedFactCall(0.0)));
    EXPECT_FALSE((*pred)(narrowedFactCall(1.0)));
    EXPECT_FALSE((*pred)(narrowedFactCall(-0.5)));
}

TEST(Predicates, NarrowedFact_ActivationNone_RefusesRequestedActivation)
{
    using namespace TensileLite;
    auto pred = std::make_shared<Predicates::Contraction::ActivationCheck>(ActivationType::None);
    EXPECT_EQ("Activation", pred->type());
    auto call = narrowedFactCall(0.0);
    call.setActivationType(ActivationType::None);
    EXPECT_TRUE((*pred)(call));
    // hipBLASLt sends Hipblaslt_all for every epilogue with an activation.
    call.setActivationType(ActivationType::Hipblaslt_all);
    EXPECT_FALSE((*pred)(call));
    call.setActivationType(ActivationType::Gelu);
    EXPECT_FALSE((*pred)(call));
}

TEST(Predicates, NarrowedFact_UseBias0_RefusesBias)
{
    using namespace TensileLite;
    auto pred = std::make_shared<Predicates::Contraction::UseBiasCheck>(0);
    EXPECT_EQ("UseBias", pred->type());
    auto call = narrowedFactCall(0.0);
    call.setUseBias(0);
    EXPECT_TRUE((*pred)(call));
    call.setUseBias(1);
    EXPECT_FALSE((*pred)(call));
}

TEST(Predicates, NarrowedFact_UseScaleAlphaVec0_RefusesAlphaVector)
{
    using namespace TensileLite;
    auto pred = std::make_shared<Predicates::Contraction::UseScaleAlphaVecCheck>(0);
    EXPECT_EQ("UseScaleAlphaVec", pred->type());
    auto call = narrowedFactCall(0.0);
    call.setUseScaleAlphaVec(0);
    EXPECT_TRUE((*pred)(call));
    // Every non-zero hipBLASLt pointer mode passes alpha as a device vector (SAV 1).
    call.setUseScaleAlphaVec(1);
    EXPECT_FALSE((*pred)(call));
}

TEST(Predicates, NarrowedFact_SummationMultiple_RefusesKTail)
{
    using namespace TensileLite;
    // AssertSummationElementMultiple = DepthU (64): the kernel has no tail loop.
    auto pred = std::make_shared<Predicates::Contraction::BoundSizeMultiple>(-1, 64);
    EXPECT_EQ("BoundSizeMultiple", pred->type());
    EXPECT_TRUE((*pred)(narrowedFactCall(0.0, 128)));
    EXPECT_FALSE((*pred)(narrowedFactCall(0.0, 120)));
    EXPECT_FALSE((*pred)(narrowedFactCall(0.0, 129)));
}

TEST(Predicates, NarrowedFact_BiasDataTypeWhiteList_RefusesOtherBiasType)
{
    using namespace TensileLite;
    // BiasDataTypeList narrowed to the call's one bias type (bf16).
    auto pred   = std::make_shared<Predicates::Contraction::BiasDataTypeWhiteList>();
    pred->value = {rocisa::DataType::BFloat16};
    EXPECT_EQ("BiasDataTypeWhiteList", pred->type());
    auto call = narrowedFactCall(0.0);
    EXPECT_TRUE((*pred)(call)); // no bias
    call.setUseBias(1);
    call.setBias(rocisa::DataType::BFloat16, 32, 32);
    EXPECT_TRUE((*pred)(call));
    call.setBias(rocisa::DataType::Float, 32, 32);
    EXPECT_FALSE((*pred)(call));
    call.setBias(rocisa::DataType::Half, 32, 32);
    EXPECT_FALSE((*pred)(call));
}

// The launch guard runs only for solutions marked bespokeNarrowing. A stock solution with
// the same predicate leaves (activation none, no bias, no SAV, summation multiple) must
// keep develop's launch path: no narrowed-fact predicate, so no guard evaluation.
namespace
{
    void setStockLikePredicates(TensileLite::ContractionSolution& solution)
    {
        using namespace TensileLite;
        namespace PC = Predicates::Contraction;
        solution.problemPredicate = std::make_shared<Predicates::And<ContractionProblemGemm>>(
            std::vector<std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>>>{
                std::make_shared<PC::ActivationCheck>(ActivationType::None),
                std::make_shared<PC::UseBiasCheck>(0),
                std::make_shared<PC::UseScaleAlphaVecCheck>(0),
                std::make_shared<PC::BoundSizeMultiple>(-1, 64)});
    }
}

TEST(Predicates, NarrowedFact_StockSolutionHasNoLaunchGuard)
{
    TensileLite::ContractionSolution solution;
    setStockLikePredicates(solution);
    solution.collectNarrowedFactPredicate();
    EXPECT_EQ(solution.narrowedFactPredicate, nullptr);
}

TEST(Predicates, NarrowedFact_BespokeSolutionKeepsLaunchGuard)
{
    TensileLite::ContractionSolution solution;
    setStockLikePredicates(solution);
    solution.bespokeNarrowing = true;
    solution.collectNarrowedFactPredicate();
    ASSERT_NE(solution.narrowedFactPredicate, nullptr);
    auto call = narrowedFactCall(0.0);
    call.setActivationType(TensileLite::ActivationType::None);
    EXPECT_TRUE((*solution.narrowedFactPredicate)(call));
    call.setUseBias(1);
    EXPECT_FALSE((*solution.narrowedFactPredicate)(call));
}

// ----------------------------------------------------------------------------
// GL2PrefetchSAddrOffsetLimitCheck bounds the per-lane offset of a
// PrefetchGL2SAddr kernel, which lives in one 32-bit VGPR. A lane covers one
// row of the perpendicular extent (DepthU along K for TLU, MacroTile *
// ClusterDim along the free dimension otherwise) plus one coalesced element.
// The byte offset is signed, so it must fit in 31 bits. The overflowing sizes
// below stay under 2^32 bytes unless noted, so an unsigned limit fails these tests.
// ----------------------------------------------------------------------------

namespace
{
    constexpr size_t GL2_OFFSET_BYTE_LIMIT = 2147483648ull;

    TensileLite::ContractionProblemGemm gl2Problem(bool             transA,
                                                   bool             transB,
                                                   rocisa::DataType type,
                                                   size_t           m,
                                                   size_t           n,
                                                   size_t           k,
                                                   size_t           lda,
                                                   size_t           ldb)
    {
        using namespace TensileLite;
        return ContractionProblemGemm::GEMM_Strides(transA,
                                                    transB,
                                                    type,
                                                    type,
                                                    rocisa::DataType::BFloat16,
                                                    rocisa::DataType::BFloat16,
                                                    m,
                                                    n,
                                                    k,
                                                    /*batchSize=*/1,
                                                    lda,
                                                    /*aStride=*/-1,
                                                    ldb,
                                                    /*bStride=*/-1,
                                                    /*ldc=*/m,
                                                    /*cStride=*/-1,
                                                    /*ldd=*/m,
                                                    /*dStride=*/-1,
                                                    /*beta=*/0.0);
    }

    bool gl2Check(TensileLite::GL2PrefetchSAddrCheckPacket const& packet,
                  TensileLite::ContractionProblemGemm const&      problem)
    {
        return TensileLite::Predicates::Contraction::GL2PrefetchSAddrOffsetLimitCheck(packet)(
            problem);
    }
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_ByteOffsetIsSigned)
{
    using namespace TensileLite;
    // AIHPBLAS-6278, TN bf16 M 944 N 2288 on MT 256x288, DepthU 128, ClusterDim
    // [2, 4]: B's cluster spans 1152 rows of ldb = K. K 1024544 page-faulted: the
    // offset fits in 32 bits, but its sign bit is set.
    constexpr size_t                  m = 944, n = 2288;
    constexpr size_t                  fits = 932877, over = fits + 1, reported = 1024544;
    GL2PrefetchSAddrCheckPacket const packet{false, false, 128, 128, 256 * 2, 288 * 4};
    static_assert((1151 * fits + 127) * 2 < GL2_OFFSET_BYTE_LIMIT, "last K that fits");
    static_assert((1151 * over + 127) * 2 >= GL2_OFFSET_BYTE_LIMIT, "first K that does not");
    static_assert((1151 * reported + 127) * 2 < 4294967296ull, "fits an unsigned offset");

    auto accepts = [&](size_t k) {
        return gl2Check(packet, gl2Problem(true, false, rocisa::DataType::BFloat16, m, n, k, k, k));
    };
    EXPECT_TRUE(accepts(fits));
    EXPECT_FALSE(accepts(over));
    EXPECT_FALSE(accepts(reported));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_ExactLimits)
{
    using Check = TensileLite::Predicates::Contraction::GL2PrefetchSAddrOffsetLimitCheck;
    // One-byte elements: the byte limit, 2^31, decides.
    EXPECT_TRUE(Check::offsetFits(0x7FFFFFFFull, 1.0f));
    EXPECT_FALSE(Check::offsetFits(0x80000000ull, 1.0f));
    // FP4: 2^32 elements are 2^31 bytes, so both limits fall on the same element.
    EXPECT_TRUE(Check::offsetFits(0xFFFFFFFFull, 0.5f));
    EXPECT_FALSE(Check::offsetFits(0x100000000ull, 0.5f));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_SwizzledPrefetchesWholeBlocks)
{
    using namespace TensileLite;
    // TN bf16 on a 64x128 cluster footprint, DepthU 128. N 113 leaves one row in B's
    // last 16-row block, but the kernel prefetches the whole block's 4096-byte slice.
    constexpr size_t            m = 64, k = 9586976;
    GL2PrefetchSAddrCheckPacket packet{false, false, 128, 128, 64, 128};
    static_assert(k * 2 % 64 == 0, "K needs no padding");
    static_assert((112 * k + 127) * 2 < GL2_OFFSET_BYTE_LIMIT, "row 112 alone fits");
    static_assert((112 * k + 16 * 128 - 1) * 2 >= GL2_OFFSET_BYTE_LIMIT, "its block does not");

    auto accepts = [&](size_t n, size_t kSize, bool swizzled) {
        auto problem
            = gl2Problem(true, false, rocisa::DataType::BFloat16, m, n, kSize, kSize, kSize);
        problem.setSwizzleTensorB(swizzled);
        return gl2Check(packet, problem);
    };
    EXPECT_TRUE(accepts(113, k, false));
    EXPECT_FALSE(accepts(113, k, true));
    EXPECT_TRUE(accepts(112, k, true)); // the last block starts at row 96

    // K is padded to 32 bf16 elements, which alone can cross the limit.
    constexpr size_t kUnpadded = k - 31;
    static_assert((112 * kUnpadded + 16 * 128 - 1) * 2 < GL2_OFFSET_BYTE_LIMIT, "unpadded K fits");
    EXPECT_FALSE(accepts(113, kUnpadded, true));

    // A takes the same path.
    auto problem = gl2Problem(true, false, rocisa::DataType::BFloat16, 113, 64, k, k, k);
    GL2PrefetchSAddrCheckPacket packetA{false, false, 128, 128, 128, 64};
    EXPECT_TRUE(gl2Check(packetA, problem));
    problem.setSwizzleTensorA(true);
    EXPECT_FALSE(gl2Check(packetA, problem));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_ClusterDimWidensFootprint)
{
    using namespace TensileLite;
    // TN bf16: A's perpendicular extent runs along M with stride lda = K. With
    // MacroTile0 256 one tile spans 255 * K elements, which fits; a 4-wide cluster
    // prefetches 1024 rows, which does not. BufferLoadOffsetLimitCheck only
    // counts the 256 rows of one tile.
    constexpr size_t k = 1500000;
    static_assert((1023 * k + 255) * 2 >= GL2_OFFSET_BYTE_LIMIT, "cluster footprint overflows");
    static_assert((255 * k + 255) * 2 < GL2_OFFSET_BYTE_LIMIT, "single-tile footprint fits");
    auto problem = gl2Problem(true, false, rocisa::DataType::BFloat16, 4096, 4096, k, k, k);

    EXPECT_FALSE(gl2Check({false, false, 256, 256, 256 * 4, 256}, problem));
    EXPECT_TRUE(gl2Check({false, false, 256, 256, 256, 256}, problem));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_FreeEdgeClampsFootprint)
{
    using namespace TensileLite;
    // The kernel clamps the free-dimension rows to the tensor edge, so with only
    // 512 rows of M the 1024-row cluster footprint costs 511 rows.
    constexpr size_t k = 1500000;
    static_assert((1023 * k + 255) * 2 >= GL2_OFFSET_BYTE_LIMIT, "unclamped footprint overflows");
    static_assert((511 * k + 255) * 2 < GL2_OFFSET_BYTE_LIMIT, "clamped footprint fits");
    auto problem = gl2Problem(true, false, rocisa::DataType::BFloat16, 512, 4096, k, k, k);

    EXPECT_TRUE(gl2Check({false, false, 256, 256, 256 * 4, 256}, problem));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_TluSpansDepthUEvenPastK)
{
    using namespace TensileLite;
    // NN bf16: A's perpendicular extent runs along K with stride lda = M. The
    // kernel walks all DepthU rows whatever K is, so K = 64 does not shrink it.
    constexpr size_t m = 6000000;
    static_assert((255 * m + 255) * 2 >= GL2_OFFSET_BYTE_LIMIT, "DepthU 256 overflows");
    static_assert((127 * m + 255) * 2 < GL2_OFFSET_BYTE_LIMIT, "DepthU 128 fits");
    auto problem = gl2Problem(false, false, rocisa::DataType::BFloat16, m, 256, 64, m, 64);

    EXPECT_FALSE(gl2Check({true, false, 256, 256, 256, 256}, problem));
    EXPECT_TRUE(gl2Check({true, false, 128, 256, 256, 256}, problem));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_Fp4ElementCountIsUnsigned)
{
    using namespace TensileLite;
    // The kernel forms the offset in elements with unsigned math before halving it
    // for FP4, so an element count between 2^31 and 2^32 is fine; past 2^32 it wraps.
    constexpr size_t fits = 16000000, over = 20000000;
    static_assert(255 * fits + 255 >= 2147483648ull, "element offset needs all 32 bits");
    static_assert(255 * fits + 255 < 4294967296ull, "element offset fits");
    static_assert(255 * over + 255 >= 4294967296ull, "element offset overflows");

    auto accepts = [](size_t m) {
        return gl2Check({true, false, 256, 256, 256, 256},
                        gl2Problem(false, false, rocisa::DataType::Float4, m, 256, 64, m, 64));
    };
    EXPECT_TRUE(accepts(fits));
    EXPECT_FALSE(accepts(over));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_ChecksB)
{
    using namespace TensileLite;
    // NT bf16: B is TLU along K with stride ldb = N; A is small.
    constexpr size_t n = 6000000;
    static_assert((255 * n + 255) * 2 >= GL2_OFFSET_BYTE_LIMIT, "DepthU 256 overflows");
    static_assert((127 * n + 255) * 2 < GL2_OFFSET_BYTE_LIMIT, "DepthU 128 fits");
    auto problem = gl2Problem(false, true, rocisa::DataType::BFloat16, 256, n, 64, 256, n);

    EXPECT_FALSE(gl2Check({true, true, 256, 256, 256, 256}, problem));
    EXPECT_TRUE(gl2Check({true, true, 256, 128, 256, 256}, problem));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_ScalesStepByFullFreeSize)
{
    using namespace TensileLite;
    // TN: A is K-contiguous, so its offset stays inside one cluster's 256 rows.
    // The scales are K-block-major whatever A's layout: DepthU 256 / MIK 128 is
    // two scale rows of M * mxUnit(128 / 32 = 4) e8s, plus the cluster's 1024.
    constexpr size_t big   = 600000000;
    constexpr size_t small = 500000000;
    static_assert(4 * big + 1023 >= GL2_OFFSET_BYTE_LIMIT, "scale offset overflows");
    static_assert(4 * small + 1023 < GL2_OFFSET_BYTE_LIMIT, "scale offset fits");

    GL2PrefetchSAddrCheckPacket packet{false, false, 256, 256, 256, 256, 256, 128, 32, 0, 1, 1};

    EXPECT_TRUE(gl2Check({false, false, 256, 256, 256, 256},
                         gl2Problem(true, false, rocisa::DataType::BFloat16, big, 256, 64, 64, 64)))
        << "the data offset alone fits";
    EXPECT_FALSE(gl2Check(
        packet, gl2Problem(true, false, rocisa::DataType::BFloat16, big, 256, 64, 64, 64)));
    EXPECT_TRUE(gl2Check(
        packet, gl2Problem(true, false, rocisa::DataType::BFloat16, small, 256, 64, 64, 64)));

    // A 2D scale tile of 128 rows of M shrinks the pitch 128-fold.
    packet.mxBlockFreeA = 128;
    EXPECT_TRUE(gl2Check(
        packet, gl2Problem(true, false, rocisa::DataType::BFloat16, big, 256, 64, 64, 64)));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_MXSBUsesN)
{
    using namespace TensileLite;
    // NN: B is K-contiguous; its scales step by N.
    constexpr size_t n = 600000000;
    static_assert(4 * n + 1023 >= GL2_OFFSET_BYTE_LIMIT, "scale offset overflows");
    auto problem = gl2Problem(false, false, rocisa::DataType::BFloat16, 256, n, 64, 256, 64);

    EXPECT_FALSE(gl2Check({true, false, 256, 256, 256, 256, 256, 128, 0, 32, 1, 1}, problem));
    EXPECT_TRUE(gl2Check({true, false, 256, 256, 256, 256, 256, 128, 32, 0, 1, 1}, problem))
        << "M is small, so A's scales fit";
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_SparseUsesCompressedStride)
{
    using namespace TensileLite;
    // TT bf16: A's rows step by lda = K dense, but by K / 2 once compressed. B
    // is TLU with ldb = N, so it stays small.
    constexpr size_t k = 6000000;
    static_assert((255 * k + 255) * 2 >= GL2_OFFSET_BYTE_LIMIT, "dense stride overflows");
    static_assert((255 * (k / 2) + 255) * 2 < GL2_OFFSET_BYTE_LIMIT, "compressed stride fits");
    GL2PrefetchSAddrCheckPacket packet{false, true, 256, 256, 256, 256};

    auto problem = gl2Problem(true, true, rocisa::DataType::BFloat16, 4096, 256, k, k, 256);
    EXPECT_FALSE(gl2Check(packet, problem));
    problem.setSparse(1, 0);
    EXPECT_TRUE(gl2Check(packet, problem));
}

TEST(Predicates, GL2PrefetchSAddrOffsetLimitCheck_TluMetadataStepsByFreeSize)
{
    using namespace TensileLite;
    // Sparse TN: A is K-contiguous, but MetadataLayout 1 stores the metadata
    // M-contiguous, so each of its DepthUMetadata rows steps by M bytes.
    constexpr size_t m = 50000000;
    constexpr size_t k = 256;
    static_assert(63 * m + 255 >= GL2_OFFSET_BYTE_LIMIT, "DepthUMetadata 64 overflows");
    static_assert(31 * m + 255 < GL2_OFFSET_BYTE_LIMIT, "DepthUMetadata 32 fits");

    GL2PrefetchSAddrCheckPacket packet{
        false, false, 256, 256, 256, 256, 256, 128, 0, 0, 1, 1, true, true, 64, 256};

    auto tluMeta = gl2Problem(true, false, rocisa::DataType::BFloat16, m, 256, k, k, k);
    tluMeta.setSparse(1, 1);
    EXPECT_FALSE(gl2Check(packet, tluMeta));
    packet.depthUMetadata = 32;
    EXPECT_TRUE(gl2Check(packet, tluMeta));

    // MetadataLayout 0 keeps the metadata K-contiguous like A.
    packet.tluMetadata    = false;
    packet.depthUMetadata = 64;
    auto kMeta            = gl2Problem(true, false, rocisa::DataType::BFloat16, m, 256, k, k, k);
    kMeta.setSparse(1, 0);
    EXPECT_TRUE(gl2Check(packet, kMeta));

    // The metadata is ignored when the problem is dense.
    packet.tluMetadata = true;
    EXPECT_TRUE(
        gl2Check(packet, gl2Problem(true, false, rocisa::DataType::BFloat16, m, 256, k, k, k)));
}

// ----------------------------------------------------------------------------
// PeerDCheck: a problem with a second D buffer runs only kernels that store to it, and a problem
// without one runs only kernels that do not.
// ----------------------------------------------------------------------------
TEST(Predicates, PeerDCheck_OnlyMatchesTheKindOfKernelTheProblemAsksFor)
{
    using namespace TensileLite;
    using Predicates::Contraction::PeerDCheck;

    auto plain
        = ContractionProblemGemm::GEMM(false, true, 256, 256, 256, 256, 256, 256, 1.0, false, 1);
    auto peer = plain;
    peer.setOutputPeerD(true);
    EXPECT_FALSE(plain.outputPeerD());
    EXPECT_TRUE(peer.outputPeerD());

    PeerDCheck wantsPeer(true), wantsNone(false);
    EXPECT_FALSE(wantsPeer(plain));
    EXPECT_TRUE(wantsNone(plain));
    EXPECT_TRUE(wantsPeer(peer));
    EXPECT_FALSE(wantsNone(peer));
    EXPECT_EQ(PeerDCheck::Type(), "PeerDCheck");

    // The debug output says what was compared, so a mismatch can be read from a rejection log.
    std::ostringstream stream;
    EXPECT_FALSE(wantsPeer.debugEval(plain, stream));
    EXPECT_NE(stream.str().find("prob_peerD=0"), std::string::npos);
    EXPECT_NE(stream.str().find("sol_peerD=1"), std::string::npos);
}

// ----------------------------------------------------------------------------
// StrideAMultiple / StrideBMultiple: strides are in elements.
// ----------------------------------------------------------------------------

// Non-transposed GEMM, so lda and ldb are the leading dimensions under test.
static TensileLite::ContractionProblemGemm strideProblem(size_t lda, size_t ldb)
{
    using namespace TensileLite;
    return ContractionProblemGemm::GEMM_Strides(false,
                                                false,
                                                rocisa::DataType::Float8,
                                                rocisa::DataType::Float8,
                                                rocisa::DataType::BFloat16,
                                                rocisa::DataType::BFloat16,
                                                /*m=*/64,
                                                /*n=*/64,
                                                /*k=*/64,
                                                /*batchSize=*/1,
                                                lda,
                                                /*aStride=*/-1,
                                                ldb,
                                                /*bStride=*/-1,
                                                /*ldc=*/64,
                                                /*cStride=*/-1,
                                                /*ldd=*/64,
                                                /*dStride=*/-1,
                                                /*beta=*/0.0);
}

struct StrideAOperand
{
    using Predicate                    = TensileLite::Predicates::Contraction::StrideAMultiple;
    static constexpr char const* name = "StrideAMultiple";

    static TensileLite::ContractionProblemGemm problem(size_t ld)
    {
        return strideProblem(ld, 64);
    }
};

struct StrideBOperand
{
    using Predicate                    = TensileLite::Predicates::Contraction::StrideBMultiple;
    static constexpr char const* name = "StrideBMultiple";

    static TensileLite::ContractionProblemGemm problem(size_t ld)
    {
        return strideProblem(64, ld);
    }
};

template <typename Operand>
class StrideMultipleTest : public ::testing::Test
{
};

using StrideOperands = ::testing::Types<StrideAOperand, StrideBOperand>;
TYPED_TEST_SUITE(StrideMultipleTest, StrideOperands);

TYPED_TEST(StrideMultipleTest, LeadingStrideMustBeANonZeroMultiple)
{
    using Predicate = typename TypeParam::Predicate;
    EXPECT_EQ(Predicate::Type(), TypeParam::name);

    Predicate multipleOfFour(1, 4);
    for(size_t ld : {4, 8, 5120})
        EXPECT_TRUE(multipleOfFour(TypeParam::problem(ld))) << "ld=" << ld;
    for(size_t ld : {4098, 5121})
        EXPECT_FALSE(multipleOfFour(TypeParam::problem(ld))) << "ld=" << ld;

    // A broadcast stride would reach a kernel that takes it as a byte kernarg.
    EXPECT_FALSE(multipleOfFour(TypeParam::problem(0)));
    EXPECT_FALSE(Predicate(1, 0)(TypeParam::problem(5120)));
    // Index 0 is the unit stride.
    EXPECT_TRUE(Predicate(0, 1)(TypeParam::problem(5121)));
    EXPECT_FALSE(Predicate(0, 4)(TypeParam::problem(5120)));

    // An index past the tensor's rank is rejected.
    EXPECT_FALSE(Predicate(7, 4)(TypeParam::problem(5120)));
}

// ----------------------------------------------------------------------------
// TensorBytesLessThan: the skinny kernels compute each tensor's 32-bit buffer extent from
// (rows - 1) * ld * elementBytes + extent * elementBytes, leading strides included; they use a 2^31 limit.
// ----------------------------------------------------------------------------

static constexpr uint64_t bytesLimit = uint64_t(1) << 31;

// TN with 1-byte A/B and 2-byte C/D, so each tensor's bytes are easy to place.
static TensileLite::ContractionProblemGemm tensorBytesProblem(
    size_t m, size_t n, size_t k, size_t lda, size_t ldb, size_t ldc, size_t ldd)
{
    using namespace TensileLite;
    return ContractionProblemGemm::GEMM_Strides(true,
                                                false,
                                                rocisa::DataType::Float8,
                                                rocisa::DataType::Float8,
                                                rocisa::DataType::BFloat16,
                                                rocisa::DataType::BFloat16,
                                                m,
                                                n,
                                                k,
                                                /*batchSize=*/1,
                                                lda,
                                                /*aStride=*/-1,
                                                ldb,
                                                /*bStride=*/-1,
                                                ldc,
                                                /*cStride=*/-1,
                                                ldd,
                                                /*dStride=*/-1,
                                                /*beta=*/0.0);
}

namespace
{
    struct TensorBytesCase
    {
        char     tensor;
        size_t   m, n, k;
        size_t   ld;
        uint64_t bytes;
        bool     accepted;
    };

    struct TensorBytesProblem
    {
        TensileLite::ContractionProblemGemm problem;
        uint64_t                            formulaBytes;
        uint64_t                            descriptorBytes;
    };
}

// Overrides the leading stride of the named tensor and returns its byte count from the
// formula, independently of the descriptor.
static TensorBytesProblem problemFor(TensorBytesCase const& c)
{
    using namespace TensileLite;
    uint64_t const cdBytes = ((c.n - 1) * c.ld + c.m) * 2;
    switch(c.tensor)
    {
    case 'A': {
        ContractionProblemGemm problem = tensorBytesProblem(c.m, c.n, c.k, c.ld, c.k, c.m, c.m);
        return {problem, (c.m - 1) * c.ld + c.k, problem.a().totalAllocatedBytes()};
    }
    case 'B': {
        ContractionProblemGemm problem = tensorBytesProblem(c.m, c.n, c.k, c.k, c.ld, c.m, c.m);
        return {problem, (c.n - 1) * c.ld + c.k, problem.b().totalAllocatedBytes()};
    }
    case 'C': {
        ContractionProblemGemm problem = tensorBytesProblem(c.m, c.n, c.k, c.k, c.k, c.ld, c.m);
        return {problem, cdBytes, problem.c().totalAllocatedBytes()};
    }
    default: {
        ContractionProblemGemm problem = tensorBytesProblem(c.m, c.n, c.k, c.k, c.k, c.m, c.ld);
        return {problem, cdBytes, problem.d().totalAllocatedBytes()};
    }
    }
}

TEST(Predicates, TensorBytesLessThanIsExactAtTwoToThe31)
{
    using namespace TensileLite;
    Predicates::Contraction::TensorBytesLessThan pred(bytesLimit);
    EXPECT_EQ(Predicates::Contraction::TensorBytesLessThan::Type(), "TensorBytesLessThan");

    // One accept/reject pair per tensor at the limit; C and D pad the leading dimension of a tiny tensor.
    std::vector<TensorBytesCase> const cases = {
        {'A', 524287, 2, 4096, 4096, bytesLimit - 4096, true},
        {'A', 524288, 2, 4096, 4096, bytesLimit, false},
        {'B', 2, 524287, 4096, 4096, bytesLimit - 4096, true},
        {'B', 2, 524288, 4096, 4096, bytesLimit, false},
        {'C', 4, 2, 64, (size_t(1) << 30) - 8, bytesLimit - 8, true},
        {'C', 4, 2, 64, (size_t(1) << 30) - 4, bytesLimit, false},
        {'D', 4, 2, 64, (size_t(1) << 30) - 8, bytesLimit - 8, true},
        {'D', 4, 2, 64, (size_t(1) << 30) - 4, bytesLimit, false},
    };
    for(TensorBytesCase const& c : cases)
    {
        SCOPED_TRACE(std::string("tensor=") + c.tensor + " m=" + std::to_string(c.m)
                     + " n=" + std::to_string(c.n) + " ld=" + std::to_string(c.ld));
        TensorBytesProblem built = problemFor(c);

        EXPECT_EQ(built.formulaBytes, c.bytes);
        EXPECT_EQ(built.descriptorBytes, c.bytes);
        EXPECT_EQ(pred(built.problem), c.accepted);

        std::ostringstream stream;
        EXPECT_EQ(pred.debugEval(built.problem, stream), c.accepted);
    }
}

// With n = 1 the leading stride is not part of the allocated bytes, but it is still passed to the
// kernel as a 32-bit byte stride, so it must be bounded too.
TEST(Predicates, TensorBytesLessThanBoundsTheLeadingStrideForSingleColumn)
{
    using namespace TensileLite;
    Predicates::Contraction::TensorBytesLessThan pred(bytesLimit);

    // C is bf16: ldc * 2 bytes reaches 2^31 at ldc = 2^30 while its allocated bytes stay at 8.
    ContractionProblemGemm hugeLdc = tensorBytesProblem(4, 1, 64, 64, 64, size_t(1) << 30, 4);
    ASSERT_LT(hugeLdc.c().totalAllocatedBytes(), bytesLimit);
    EXPECT_FALSE(pred(hugeLdc));

    ContractionProblemGemm hugeLdd = tensorBytesProblem(4, 1, 64, 64, 64, 4, size_t(1) << 30);
    EXPECT_FALSE(pred(hugeLdd));

    // A is fp8: lda = 2^31 bytes with m = 1.
    ContractionProblemGemm hugeLda = tensorBytesProblem(1, 1, 64, size_t(1) << 31, 64, 1, 1);
    EXPECT_FALSE(pred(hugeLda));

    ContractionProblemGemm smallLdc = tensorBytesProblem(4, 1, 64, 64, 64, 4096, 4);
    EXPECT_TRUE(pred(smallLdc));
    ContractionProblemGemm justBelow = tensorBytesProblem(4, 1, 64, 64, 64, (size_t(1) << 30) - 1, 4);
    EXPECT_TRUE(pred(justBelow));

    std::ostringstream stream;
    EXPECT_FALSE(pred.debugEval(hugeLdc, stream));
}

// The row lists every non-empty tensor's allocated and leading-stride bytes next to the limit, so
// the failing quantity is visible.
TEST(Predicates, TensorBytesLessThanDebugEvalPrintsEachTensorsBytes)
{
    using namespace TensileLite;
    Predicates::Contraction::TensorBytesLessThan pred(bytesLimit);

    // ldc = 2^30 bf16 elements is 2^31 bytes, with C's allocated bytes at 8.
    ContractionProblemGemm hugeLdc = tensorBytesProblem(4, 1, 64, 64, 64, size_t(1) << 30, 4);
    std::ostringstream     stream;
    EXPECT_FALSE(pred.debugEval(hugeLdc, stream));

    std::string const row = stream.str();
    EXPECT_NE(row.find("A alloc bytes="), std::string::npos) << row;
    EXPECT_NE(row.find("C alloc bytes=8 ld bytes=2147483648; "), std::string::npos) << row;
    EXPECT_NE(row.find("< sol=2147483648"), std::string::npos) << row;
}

// Only failing rows are printed unless the debugger is verbose.
TEST(Predicates, TensorBytesLessThanDebugEvalPrintsNothingWhenSatisfied)
{
    using namespace TensileLite;
    // The singleton reads TENSILE_DB once and cannot be changed in-process.
    if(Debug::Instance().printPredicateEvaluationVerbose())
        GTEST_SKIP() << "verbose predicate debugging prints passing rows";
    Predicates::Contraction::TensorBytesLessThan pred(bytesLimit);

    ContractionProblemGemm smallLdc = tensorBytesProblem(4, 1, 64, 64, 64, 4096, 4);
    std::ostringstream     stream;
    EXPECT_TRUE(pred.debugEval(smallLdc, stream));
    EXPECT_TRUE(stream.str().empty()) << stream.str();
}

// ----------------------------------------------------------------------------
// MXScalesPreSwizzled: the kernels read the padded pre-swizzled scale layout, so a caller that
// flags either operand's scales as packed must not match.
// ----------------------------------------------------------------------------

TEST(Predicates, MXScalesPreSwizzledRejectsPackedScalesOfEitherOperand)
{
    using namespace TensileLite;
    Predicates::Contraction::MXScalesPreSwizzled pred;
    EXPECT_EQ(Predicates::Contraction::MXScalesPreSwizzled::Type(), "MXScalesPreSwizzled");

    ContractionProblemGemm problem = tensorBytesProblem(4, 1, 64, 64, 64, 4, 4);
    EXPECT_TRUE(pred(problem));

    problem.setCustomKernelMXScaleAIsPacked(true);
    EXPECT_FALSE(pred(problem));
    problem.setCustomKernelMXScaleAIsPacked(false);
    problem.setCustomKernelMXScaleBIsPacked(true);
    EXPECT_FALSE(pred(problem));
    problem.setCustomKernelMXScalesArePacked(true);
    EXPECT_FALSE(pred(problem));
    problem.setCustomKernelMXScalesArePacked(false);
    EXPECT_TRUE(pred(problem));

    // Only failing rows are printed unless the debugger is verbose.
    problem.setCustomKernelMXScaleAIsPacked(true);
    std::ostringstream stream;
    EXPECT_FALSE(pred.debugEval(problem, stream));
    EXPECT_NE(stream.str().find("packed scaleA=1 scaleB=0"), std::string::npos) << stream.str();
}

// A problem without a C tensor has no C extent to bound. The same problem with a C over the
// limit proves the skip is what lets the empty-C case through.
TEST(Predicates, TensorBytesLessThanSkipsAnEmptyC)
{
    using namespace TensileLite;
    Predicates::Contraction::TensorBytesLessThan pred(bytesLimit);

    // A, B and D are small; only C reaches the limit.
    ContractionProblemGemm bigC = tensorBytesProblem(4, 2, 64, 64, 64, (size_t(1) << 30) - 4, 4);
    ASSERT_EQ(bigC.c().totalAllocatedBytes(), bytesLimit);
    EXPECT_FALSE(pred(bigC));

    ContractionProblemGemm noC
        = ContractionProblemGemm::GEMM(true,
                                       false,
                                       bigC.a(),
                                       TensorOps(),
                                       bigC.b(),
                                       TensorOps(),
                                       TensorDescriptor("c"),
                                       TensorOps(),
                                       bigC.d(),
                                       TensorOps(),
                                       0.0);
    ASSERT_TRUE(noC.c().empty());
    EXPECT_TRUE(pred(noC));
    EXPECT_FALSE(Predicates::Contraction::TensorBytesLessThan(64)(noC));
}

#ifndef TENSILE_YAML
// The predicate must survive the library round trip with a value that needs 33 bits.
TEST(Predicates, TensorBytesLessThanDeserializesAFullWidthLimit)
{
    using namespace TensileLite;
    constexpr uint64_t fullWidthLimit = uint64_t(1) << 32;

    msgpack::sbuffer                 packed;
    msgpack::packer<msgpack::sbuffer> packer(packed);
    packer.pack_map(2);
    packer.pack(std::string("type"));
    packer.pack(std::string("TensorBytesLessThan"));
    packer.pack(std::string("value"));
    packer.pack(fullWidthLimit);

    msgpack::object_handle unpacked = msgpack::unpack(packed.data(), packed.size());
    Serialization::MessagePackInput reader(unpacked.get());
    std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>> pred;
    reader.input(pred);
    ASSERT_TRUE(reader.error.empty()) << reader.error.front();
    ASSERT_NE(pred, nullptr);

    ContractionProblemGemm over = tensorBytesProblem(1048576, 2, 4096, 4096, 4096, 1048576, 1048576);
    ContractionProblemGemm under = tensorBytesProblem(1048575, 2, 4096, 4096, 4096, 1048575, 1048575);
    ASSERT_EQ(over.a().totalAllocatedBytes(), fullWidthLimit);
    ASSERT_EQ(under.a().totalAllocatedBytes(), fullWidthLimit - 4096);
    EXPECT_FALSE((*pred)(over));
    EXPECT_TRUE((*pred)(under));
}
#endif

namespace
{
    // f8 x f8 -> f32, column-major, with D's leading dimension under the caller's
    // control. This is the geometry the rocRoller custom kernels were measured in.
    TensileLite::ContractionProblemGemm
        f8ToF32(size_t m, size_t n, size_t k, size_t ldd, size_t dStride = -1)
    {
        using namespace TensileLite;
        return ContractionProblemGemm::GEMM_Strides(false,
                                                    false,
                                                    rocisa::DataType::Float8,
                                                    rocisa::DataType::Float8,
                                                    rocisa::DataType::Float,
                                                    rocisa::DataType::Float,
                                                    m,
                                                    n,
                                                    k,
                                                    /*batchSize=*/1,
                                                    /*lda=*/m,
                                                    /*aStride=*/-1,
                                                    /*ldb=*/k,
                                                    /*bStride=*/-1,
                                                    /*ldc=*/ldd,
                                                    /*cStride=*/-1,
                                                    /*ldd=*/ldd,
                                                    dStride,
                                                    /*beta=*/0.0);
    }
}

// A rocRoller custom kernel sizes one buffer descriptor over the whole tensor
// with a 32-bit num_records, so a tensor at or past 4 GiB wraps it and the
// kernel returns zeros instead of failing to launch. Both shapes below were
// measured on gfx950 with the same RR_GEMM_ kernel.
TEST(Predicates, BufferAddressingLimitCheck_FourGiBOutput_Rejected)
{
    using namespace TensileLite;
    // D is 32768 x 32768 x 4 bytes, exactly 4 GiB: norm_error 1.
    static_assert(32768ull * 32768ull * 4 == (1ull << 32), "D lands exactly on the limit");

    auto pred = std::make_shared<Predicates::Contraction::BufferAddressingLimitCheck>();
    EXPECT_FALSE((*pred)(f8ToF32(32768, 32768, 256, 32768)));
}

TEST(Predicates, BufferAddressingLimitCheck_JustUnderFourGiB_Accepted)
{
    using namespace TensileLite;
    // One tile narrower in N on the same kernel: norm_error 7.7e-5. The
    // predicate must not cost this shape.
    static_assert(32768ull * 32640ull * 4 < (1ull << 32), "D stays under the limit");

    auto pred = std::make_shared<Predicates::Contraction::BufferAddressingLimitCheck>();
    EXPECT_TRUE((*pred)(f8ToF32(32768, 32640, 256, 32768)));
}

TEST(Predicates, BufferAddressingLimitCheck_PaddedLeadingDimension_Rejected)
{
    using namespace TensileLite;
    // M, N and K are small; only ldc/ldd pushes the descriptor over. This is why
    // the extent is the stride product and not the tight allocated extent, which
    // for this shape is 3.996 GiB and would have admitted a wrong answer.
    static_assert(1048576ull * 1024ull * 4 == (1ull << 32), "padding alone reaches the limit");

    auto pred = std::make_shared<Predicates::Contraction::BufferAddressingLimitCheck>();
    EXPECT_FALSE((*pred)(f8ToF32(1024, 1024, 256, 1048576)));
}

TEST(Predicates, BufferAddressingLimitCheck_SingleBatchIgnoresBatchStride)
{
    using namespace TensileLite;
    // With one batch the kernel never steps by the batch stride, so a stride
    // that alone would span 4 GiB of D does not refuse the problem.
    static_assert((1ull << 30) * 4 == (1ull << 32), "the batch stride alone spans 4 GiB");

    auto pred = std::make_shared<Predicates::Contraction::BufferAddressingLimitCheck>();
    EXPECT_TRUE((*pred)(f8ToF32(1024, 1024, 256, 1024, /*dStride=*/1ull << 30)));
}
