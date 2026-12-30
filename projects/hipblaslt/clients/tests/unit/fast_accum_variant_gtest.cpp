// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests of which kernels may serve a FAST_ACCUM request.

#include "../../../library/src/amd_detail/rocblaslt/src/include/fast_accum_variant.hpp"

#include <gtest/gtest.h>

#include <iterator>
#include <string>
#include <utility>

namespace
{
    using TensileLite::AMDGPU;
    using rocisa::DataType;
    using Match = rocblaslt_fast_accum_match;
    namespace WmmaHiPrec = TensileLite::WmmaHiPrec;

    TensileLite::ContractionProblemGemm
        problemOf(DataType a, DataType b, bool fastAccum, int uniformSummationOrder)
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM_Strides(true,
                                                                         false,
                                                                         a,
                                                                         b,
                                                                         DataType::Float,
                                                                         DataType::Float,
                                                                         256,
                                                                         256,
                                                                         128,
                                                                         1,
                                                                         128,
                                                                         128 * 256,
                                                                         128,
                                                                         128 * 256,
                                                                         256,
                                                                         256 * 256,
                                                                         256,
                                                                         256 * 256,
                                                                         0.0);
        problem.setParams().setFastAccum(fastAccum);
        problem.setParams().setUniformSummationOrder(uniformSummationOrder);
        return problem;
    }

    const AMDGPU kGfx1250(AMDGPU::Processor::gfx1250, 192, "gfx1250");
    const AMDGPU kGfx950(AMDGPU::Processor::gfx950, 32, "gfx950");
}

TEST(HostUnitFastAccumVariant, smoke_EachSettingTakesOnlyItsOwnKernel)
{
    struct
    {
        bool fastAccum;
        int  order, variant;
    } const settings[] = {{true, 0, WmmaHiPrec::Default},
                        {true, 1, WmmaHiPrec::Default},
                        {false, 0, WmmaHiPrec::FlipNegate},
                        {false, 1, WmmaHiPrec::DoubleStep},
                        {false, -1, WmmaHiPrec::DoubleStep}};
    for(const auto& s : settings)
        for(int built : {WmmaHiPrec::Default, WmmaHiPrec::FlipNegate, WmmaHiPrec::DoubleStep})
            EXPECT_EQ(rocblaslt_match_fast_accum(
                          kGfx1250,
                          problemOf(DataType::Float8, DataType::BFloat8, s.fastAccum, s.order),
                          built),
                      built == s.variant ? Match::Serves : Match::OtherVariant)
                << "FAST_ACCUM " << s.fastAccum << ", order " << s.order << ", built " << built;
}

// One kernel runs the whole group, so it must meet the requests of every member.
TEST(HostUnitFastAccumVariant, smoke_AGroupSharesTheVariantThatMeetsEveryMember)
{
    struct Member
    {
        bool fastAccum;
        int  order;
    };
    struct
    {
        Member members[3];
        int    variant;
    } const groups[] = {{{{true, 0}, {true, 1}, {true, 0}}, WmmaHiPrec::Default},
                        {{{true, 0}, {false, 0}, {true, 0}}, WmmaHiPrec::FlipNegate},
                        // The order request may come from a member that accepts fast accumulation.
                        {{{true, 1}, {false, 0}, {true, 0}}, WmmaHiPrec::DoubleStep}};
    TensileLite::ContractionProblemGroupedGemm grouped;
    const auto expectShared = [&grouped](int variant, size_t group) {
        grouped.shareFastAccum();
        for(size_t i = 0; i < grouped.gemms.size(); ++i)
            EXPECT_EQ(grouped.gemms[i].getParams().wmmaHighPrecisionVariant(), variant)
                << "group " << group << ", member " << i;
    };
    for(size_t g = 0; g < std::size(groups); ++g)
    {
        grouped.gemms.clear();
        for(const Member& m : groups[g].members)
            grouped.gemms.push_back(
                problemOf(DataType::Float8, DataType::Float8, m.fastAccum, m.order));
        expectShared(groups[g].variant, g);
    }
    // Sharing again follows a changed request rather than the variant shared before.
    grouped.gemms[0].setParams().setUniformSummationOrder(0);
    expectShared(WmmaHiPrec::FlipNegate, std::size(groups));
}

// A preference replaces the order only while it is set. Without one, the kernel follows the
// descriptor again, also after an earlier preference on the same problem.
TEST(HostUnitFastAccumVariant, smoke_ClearingThePreferenceRestoresTheOrder)
{
    const auto variantFor = [](int order) {
        return order == 0 ? WmmaHiPrec::FlipNegate : WmmaHiPrec::DoubleStep;
    };
    for(int order : {0, 1})
        for(int preference : {0, 1})
        {
            SCOPED_TRACE("order " + std::to_string(order) + ", preference "
                         + std::to_string(preference));
            auto        problem = problemOf(DataType::Float8, DataType::Float8, false, order);
            auto&       set     = problem.setParams();
            const auto& params  = problem.getParams();
            set.setUniformSummationOrderOverride(preference);
            EXPECT_EQ(params.uniformSummationOrder(), preference);
            EXPECT_EQ(params.wmmaHighPrecisionVariant(), variantFor(preference));
            // The problem is set again, as for new buffers: the preference stays.
            set.setUniformSummationOrder(order);
            EXPECT_EQ(params.uniformSummationOrder(), preference);
            set.setUniformSummationOrderOverride(-1);
            EXPECT_EQ(params.uniformSummationOrder(), order);
            EXPECT_EQ(params.wmmaHighPrecisionVariant(), variantFor(order));
        }
}

TEST(HostUnitFastAccumVariant, smoke_ClearingThePreferenceRestoresEveryMemberOfAGroup)
{
    for(const auto& [first, second] : {std::pair{0, 0}, {0, 1}, {1, 0}, {1, 1}})
        for(int preference : {0, 1})
        {
            SCOPED_TRACE("orders " + std::to_string(first) + " " + std::to_string(second)
                         + ", preference " + std::to_string(preference));
            TensileLite::ContractionProblemGroupedGemm grouped;
            for(int order : {first, second})
                grouped.gemms.push_back(
                    problemOf(DataType::Float8, DataType::Float8, false, order));
            const auto prefer = [&grouped](int value) {
                for(auto& gemm : grouped.gemms)
                    gemm.setParams().setUniformSummationOrderOverride(value);
                grouped.shareFastAccum();
            };
            prefer(preference);
            for(const auto& gemm : grouped.gemms)
                EXPECT_EQ(gemm.getParams().wmmaHighPrecisionVariant(),
                          preference ? WmmaHiPrec::DoubleStep : WmmaHiPrec::FlipNegate);
            prefer(-1);
            EXPECT_EQ(grouped.gemms[0].getParams().uniformSummationOrder(), first);
            EXPECT_EQ(grouped.gemms[1].getParams().uniformSummationOrder(), second);
            for(const auto& gemm : grouped.gemms)
                EXPECT_EQ(gemm.getParams().wmmaHighPrecisionVariant(),
                          first || second ? WmmaHiPrec::DoubleStep : WmmaHiPrec::FlipNegate);
        }
}

// A library without the precise kernels must not serve FAST_ACCUM 0 silently.
TEST(HostUnitFastAccumVariant, smoke_ALibraryWithoutVariantsIsReported)
{
    constexpr int kNoVariants = -1;
    for(DataType a : {DataType::Float8, DataType::BFloat8})
        for(DataType b : {DataType::Float8, DataType::BFloat8})
        {
            for(int order : {-1, 0, 1})
                EXPECT_EQ(rocblaslt_match_fast_accum(
                              kGfx1250, problemOf(a, b, false, order), kNoVariants),
                          Match::NoEffect);
            EXPECT_EQ(rocblaslt_match_fast_accum(kGfx1250, problemOf(a, b, true, 0), kNoVariants),
                      Match::Serves);
        }
}

// Types and devices that never have variants ignore the attribute, without a report.
TEST(HostUnitFastAccumVariant, smoke_OtherTypesAndDevicesIgnoreTheSetting)
{
    for(const auto& [a, b] : {std::pair{DataType::Float8, DataType::Float4},
                              {DataType::Float4, DataType::Float8},
                              {DataType::Float4, DataType::Float4},
                              {DataType::Half, DataType::Half},
                              {DataType::BFloat16, DataType::BFloat16}})
        EXPECT_EQ(rocblaslt_match_fast_accum(kGfx1250, problemOf(a, b, false, 0), -1),
                  Match::Serves);
    EXPECT_EQ(rocblaslt_match_fast_accum(
                  kGfx950, problemOf(DataType::Float8, DataType::Float8, false, 0), -1),
              Match::Serves);
}

// The generator decides from the same table which types to build in variants.
TEST(HostUnitFastAccumVariant, smoke_TypesWithVariantsMatchTheGenerator)
{
#define FAST_ACCUM_TYPES(device, a, b, expected)                                             \
    EXPECT_EQ(rocblaslt_has_fast_accum_variants(                                             \
                  std::string(#device) == "gfx1250", DataType::a, DataType::b, false),       \
              expected)                                                                      \
        << #device " " #a " x " #b;                                                          \
    EXPECT_FALSE(rocblaslt_has_fast_accum_variants(                                          \
        std::string(#device) == "gfx1250", DataType::a, DataType::b, true));
#include "../../../tensilelite/tensilelite/Tests/unit/test_data/fast_accum_variant_types.inc"
#undef FAST_ACCUM_TYPES
}
