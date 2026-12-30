// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipblasltUtils.hpp"
#include "compilation/Program.hpp"
#include "engines/plans/HipblasltMxScaleLayout.hpp"
#include "engines/plans/MxTestUtils.hpp"

using namespace hipblaslt_plugin;
using hipblaslt_plugin::hipblaslt_utils::alignUp;
using hipblaslt_plugin_test::deviceAlloc;
using hipblaslt_plugin_test::DevicePtr;
using hipblaslt_plugin_test::transposeHost;
using hipblaslt_plugin_test::upload;

namespace
{

void expectPrepWorkspaceBytesStatus(hipdnnPluginStatus_t expectedStatus,
                                    MxOrder sourceOrder,
                                    MxOrder operandOrder,
                                    MxScaleFormat format,
                                    int64_t mn,
                                    int64_t kBlocks)
{
    try
    {
        static_cast<void>(
            mxScalePrepWorkspaceBytes(sourceOrder, operandOrder, format, mn, kBlocks));
        ADD_FAILURE() << "expected status " << expectedStatus;
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), expectedStatus);
    }
}

// Host references, written from the index formulas of mxDataGenerator's
// PreSwizzle.hpp. Input is the natural K-contiguous scale [mn][kb].

// preSwizzleScalesGFX950: view(MNp/32, 2, 16, Kbp/8, 2, 4).permute(0, 3, 5, 2, 4, 1).
std::vector<uint8_t> swizzleGfx950Host(const std::vector<uint8_t>& in, size_t mn, size_t kb)
{
    const size_t mnPadded = alignUp(mn, 32);
    const size_t kbPadded = alignUp(kb, 8);
    std::vector<uint8_t> out(mnPadded * kbPadded, 0);
    for(size_t r = 0; r < mn; ++r)
    {
        for(size_t c = 0; c < kb; ++c)
        {
            const size_t d0 = r / 32;
            const size_t d1 = (r % 32) / 16;
            const size_t d2 = r % 16;
            const size_t d3 = c / 8;
            const size_t d4 = (c % 8) / 4;
            const size_t d5 = c % 4;
            const size_t idx = d1 + 2 * d4 + 4 * d2 + 64 * d5 + 256 * d3 + 32 * kbPadded * d0;
            out[idx] = in[r * kb + c];
        }
    }
    return out;
}

// preSwizzleScalesGFX1250 (mxBlock 32): [mn][Kbp/4][4] -> [Kbp/4][mn][4].
std::vector<uint8_t> swizzleGfx1250Host(const std::vector<uint8_t>& in, size_t mn, size_t kb)
{
    const size_t kbPadded = alignUp(kb, 4);
    std::vector<uint8_t> out(mn * kbPadded, 0);
    for(size_t m = 0; m < mn; ++m)
    {
        for(size_t k = 0; k < kb; ++k)
        {
            out[(k / 4) * mn * 4 + m * 4 + k % 4] = in[m * kb + k];
        }
    }
    return out;
}

} // namespace

// ===========================================================================
// Planning (CPU — only host-side hipBLASLt layout/descriptor objects)
// ===========================================================================

TEST(TestMxScaleLayout, ScaleModeForFormat)
{
    EXPECT_EQ(scaleModeFor(MxScaleFormat::NATURAL), HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    EXPECT_EQ(scaleModeFor(MxScaleFormat::SWIZZLED_GFX1250),
              HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    EXPECT_EQ(scaleModeFor(MxScaleFormat::SWIZZLED_GFX950),
              HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT);
}

TEST(TestMxScaleLayout, ScaleBytesIncludePadding)
{
    EXPECT_EQ(mxScaleBytes(MxScaleFormat::NATURAL, 48, 5), 240u);
    EXPECT_EQ(mxScaleBytes(MxScaleFormat::SWIZZLED_GFX950, 48, 5), 64u * 8u);
    EXPECT_EQ(mxScaleBytes(MxScaleFormat::SWIZZLED_GFX950, 64, 16), 64u * 16u);
    EXPECT_EQ(mxScaleBytes(MxScaleFormat::SWIZZLED_GFX1250, 48, 5), 48u * 8u);
    EXPECT_EQ(mxScaleBytes(MxScaleFormat::SWIZZLED_GFX1250, 48, 8), 48u * 8u);
}

// rocRoller reads natural scales in the operand's order, so a scale that already
// has it is handed over untouched, with no workspace.
TEST(TestMxScaleLayout, NaturalMatchingOrderIsPassThrough)
{
    for(const auto order : {MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS})
    {
        const MxScalePrep prep(order, order, MxScaleFormat::NATURAL, 64, 8);
        EXPECT_TRUE(prep.isPassThrough());
        EXPECT_EQ(prep.workspaceSize(), 0u);
        EXPECT_EQ(prep.describe(), "pass-through");
    }
}

// rocRoller reads a scale stored in the other order once hipBLASLt has transposed it.
TEST(TestMxScaleLayout, NaturalMismatchedOrderTransposes)
{
    for(const auto order : {MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS})
    {
        const auto operandOrder
            = order == MxOrder::K_CONTIGUOUS ? MxOrder::MN_CONTIGUOUS : MxOrder::K_CONTIGUOUS;
        const MxScalePrep prep(order, operandOrder, MxScaleFormat::NATURAL, 48, 4);
        EXPECT_EQ(prep.method(), MxScalePrep::Method::TRANSPOSE) << toString(order);
        EXPECT_EQ(prep.describe(), "transpose");
        EXPECT_GE(prep.workspaceSize(), 48u * 4u);
    }
}

// The plan places the next workspace region right after this one, so the size is
// rounded up to hipMalloc's alignment: a 16 x 8 scale (128 bytes) takes 256.
TEST(TestMxScaleLayout, WorkspaceSizeIsRoundedToTheWorkspaceAlignment)
{
    const MxScalePrep prep(
        MxOrder::MN_CONTIGUOUS, MxOrder::K_CONTIGUOUS, MxScaleFormat::NATURAL, 16, 8);
    EXPECT_EQ(prep.workspaceSize(), hipblaslt_utils::WORKSPACE_ALIGNMENT);
}

// A vector scale (one row or one column) reads the same in either order.
TEST(TestMxScaleLayout, NaturalVectorScaleIsPassThrough)
{
    const MxScalePrep prep(
        MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS, MxScaleFormat::NATURAL, 64, 1);
    EXPECT_TRUE(prep.isPassThrough());
}

TEST(TestMxScaleLayout, PrepWorkspaceBytesNaturalPassThrough)
{
    for(const auto order : {MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS})
    {
        const MxScalePrep prep(order, order, MxScaleFormat::NATURAL, 64, 8);
        EXPECT_EQ(mxScalePrepWorkspaceBytes(order, order, MxScaleFormat::NATURAL, 64, 8), 0u);
        EXPECT_EQ(mxScalePrepWorkspaceBytes(order, order, MxScaleFormat::NATURAL, 64, 8),
                  prep.workspaceSize());

        const auto operandOrder
            = order == MxOrder::K_CONTIGUOUS ? MxOrder::MN_CONTIGUOUS : MxOrder::K_CONTIGUOUS;
        const std::array<std::array<int64_t, 2>, 2> vectorCases{{{1, 8}, {64, 1}}};
        for(const auto [mn, kBlocks] : vectorCases)
        {
            const MxScalePrep vecPrep(order, operandOrder, MxScaleFormat::NATURAL, mn, kBlocks);
            EXPECT_EQ(
                mxScalePrepWorkspaceBytes(order, operandOrder, MxScaleFormat::NATURAL, mn, kBlocks),
                0u);
            EXPECT_EQ(
                mxScalePrepWorkspaceBytes(order, operandOrder, MxScaleFormat::NATURAL, mn, kBlocks),
                vecPrep.workspaceSize());
        }
    }
}

TEST(TestMxScaleLayout, PrepWorkspaceBytesSwizzledMatchesScaleBytes)
{
    const auto initialCompileCount = compilation::compileCount();
    const auto initialModuleLoadCount = compilation::moduleLoadCount();

    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        for(const auto sourceOrder : {MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS})
        {
            const size_t bytes48x5
                = mxScalePrepWorkspaceBytes(sourceOrder, MxOrder::K_CONTIGUOUS, format, 48, 5);
            EXPECT_EQ(bytes48x5,
                      alignUp(mxScaleBytes(format, 48, 5), hipblaslt_utils::WORKSPACE_ALIGNMENT))
                << toString(format);
            EXPECT_EQ(bytes48x5, 512u) << toString(format);

            const size_t bytes64x16
                = mxScalePrepWorkspaceBytes(sourceOrder, MxOrder::K_CONTIGUOUS, format, 64, 16);
            EXPECT_EQ(bytes64x16,
                      alignUp(mxScaleBytes(format, 64, 16), hipblaslt_utils::WORKSPACE_ALIGNMENT))
                << toString(format);
            EXPECT_EQ(bytes64x16, 1024u) << toString(format);
        }
    }

    EXPECT_EQ(compilation::compileCount(), initialCompileCount);
    EXPECT_EQ(compilation::moduleLoadCount(), initialModuleLoadCount);
}

TEST(TestMxScaleLayout, PrepWorkspaceBytesRejectsInvalidInputs)
{
    expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                   MxOrder::K_CONTIGUOUS,
                                   MxOrder::K_CONTIGUOUS,
                                   MxScaleFormat::NATURAL,
                                   0,
                                   8);
    expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                   MxOrder::K_CONTIGUOUS,
                                   MxOrder::K_CONTIGUOUS,
                                   MxScaleFormat::NATURAL,
                                   64,
                                   0);
    expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                   MxOrder::K_CONTIGUOUS,
                                   MxOrder::K_CONTIGUOUS,
                                   MxScaleFormat::NATURAL,
                                   -1,
                                   8);
    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                       MxOrder::K_CONTIGUOUS,
                                       MxOrder::MN_CONTIGUOUS,
                                       format,
                                       64,
                                       8);
    }
    expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                   MxOrder::K_CONTIGUOUS,
                                   MxOrder::K_CONTIGUOUS,
                                   static_cast<MxScaleFormat>(99),
                                   64,
                                   8);
}

TEST(TestMxScaleLayout, PrepWorkspaceBytesRejectsOverflow)
{
    constexpr int64_t LARGE_DIM = int64_t{1} << 40;
    expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                   MxOrder::MN_CONTIGUOUS,
                                   MxOrder::K_CONTIGUOUS,
                                   MxScaleFormat::NATURAL,
                                   LARGE_DIM,
                                   LARGE_DIM);
    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                       MxOrder::K_CONTIGUOUS,
                                       MxOrder::K_CONTIGUOUS,
                                       format,
                                       LARGE_DIM,
                                       LARGE_DIM);
    }
    // Product (2^64 - 4) fits in size_t but overflows alignUp(..., WORKSPACE_ALIGNMENT).
    expectPrepWorkspaceBytesStatus(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                   MxOrder::MN_CONTIGUOUS,
                                   MxOrder::K_CONTIGUOUS,
                                   MxScaleFormat::NATURAL,
                                   (int64_t{1} << 62) - 1,
                                   4);
}

// The swizzled formats are Tensile's, and Tensile only has K-contiguous (TN) MX
// kernels.
TEST(TestMxScaleLayout, SwizzledFormatsRequireKContiguousOperand)
{
    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        EXPECT_THROW(MxScalePrep(MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS, format, 64, 8),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << toString(format);
    }
}

TEST(TestMxScaleLayout, RejectsEmptyScale)
{
    EXPECT_THROW(
        MxScalePrep(MxOrder::K_CONTIGUOUS, MxOrder::K_CONTIGUOUS, MxScaleFormat::NATURAL, 0, 4),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

// HIP rejects a launch of 2^32 or more threads, and the two scales' relayouts run as one
// grid of 256-thread workgroups, so at most 16,777,215 workgroups fit. With N = 16 and
// K = 128, B's scale needs one workgroup and A's needs ceil(M / 64).
TEST(TestMxScaleLayout, RelayoutLaunchStaysWithinTheHipThreadLimit)
{
    constexpr int64_t K_BLOCKS = 4;
    constexpr int64_t N = 16;
    constexpr int64_t LAST_FITTING_M = int64_t{64} * 16'777'214;
    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        EXPECT_NO_THROW(checkMxRelayoutLaunch(format, LAST_FITTING_M, K_BLOCKS, N, K_BLOCKS))
            << toString(format);
        EXPECT_THROW(checkMxRelayoutLaunch(format, LAST_FITTING_M + 1, K_BLOCKS, N, K_BLOCKS),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << toString(format);
        // An extent past 2^32 must not wrap into a small grid.
        EXPECT_THROW(checkMxRelayoutLaunch(format, int64_t{1} << 40, K_BLOCKS, N, K_BLOCKS),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << toString(format);
        // The constructor is public, so it enforces the bound itself, before it compiles
        // anything, instead of wrapping its 32-bit extents.
        EXPECT_THROW(
            MxScalePrep(
                MxOrder::K_CONTIGUOUS, MxOrder::K_CONTIGUOUS, format, int64_t{1} << 40, K_BLOCKS),
            hipdnn_plugin_sdk::HipdnnPluginException)
            << toString(format);
    }
    // Natural scales launch no kernel.
    EXPECT_NO_THROW(
        checkMxRelayoutLaunch(MxScaleFormat::NATURAL, int64_t{1} << 40, K_BLOCKS, N, K_BLOCKS));
}

// ===========================================================================
// Execution (GPU) — byte-exact against the host references above
// ===========================================================================

// A device and a hipBLASLt handle. The relayout kernel compiles for whatever device
// this is, so every case runs on every device.
template <typename Base>
class MxScaleLayoutGpuFixture : public Base
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        ASSERT_EQ(hipblasLtCreate(&_handle), HIPBLAS_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            EXPECT_EQ(hipblasLtDestroy(_handle), HIPBLAS_STATUS_SUCCESS);
        }
    }

    hipblasLtHandle_t _handle = nullptr;
};

class TestGpuMxScaleKernel : public MxScaleLayoutGpuFixture<::testing::Test>
{
};

// hipBLASLt has no function for the swizzled layouts, so the provider's relayout
// kernel writes them, one launch per scale, padding included. A 48 x 5 scale takes 512
// bytes in both formats: gfx950 pads it to 64 x 8, gfx1250 to 48 x 8 (384 bytes),
// rounded up to WORKSPACE_ALIGNMENT.
TEST_F(TestGpuMxScaleKernel, SwizzledFormatsUseTheRelayoutKernel)
{
    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        for(const auto order : {MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS})
        {
            const MxScalePrep prep(order, MxOrder::K_CONTIGUOUS, format, 48, 5);
            EXPECT_EQ(prep.method(), MxScalePrep::Method::RELAYOUT_KERNEL) << toString(format);
            EXPECT_EQ(prep.describe(), "relayout kernel");
            EXPECT_EQ(prep.workspaceSize(), 512u) << toString(format);
        }
    }
}

// A workspace that is not 4-byte aligned is written byte by byte.
TEST_F(TestGpuMxScaleKernel, SwizzlesIntoAnUnalignedWorkspace)
{
    constexpr size_t MN = 48;
    constexpr size_t KB = 5;
    std::vector<uint8_t> natural(MN * KB);
    for(size_t i = 0; i < natural.size(); ++i)
    {
        natural[i] = static_cast<uint8_t>(i * 7 + 1);
    }
    const auto source = upload(natural);

    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        const auto expected = format == MxScaleFormat::SWIZZLED_GFX950
                                  ? swizzleGfx950Host(natural, MN, KB)
                                  : swizzleGfx1250Host(natural, MN, KB);
        const MxScalePrep prep(MxOrder::K_CONTIGUOUS, MxOrder::K_CONTIGUOUS, format, MN, KB);
        const auto workspace = deviceAlloc(prep.workspaceSize() + 4);
        ASSERT_EQ(hipMemset(workspace.get(), 0xA5, prep.workspaceSize() + 4), hipSuccess);
        void* unaligned = static_cast<char*>(workspace.get()) + 1;

        const void* result = prep.run(_handle, nullptr, source.get(), unaligned);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<uint8_t> actual(expected.size());
        ASSERT_EQ(hipMemcpy(actual.data(), result, actual.size(), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(actual, expected) << toString(format);
    }
}

// (format, source order, operand order, mn, kBlocks)
using ScalePrepCase = std::tuple<MxScaleFormat, MxOrder, MxOrder, int64_t, int64_t>;

class TestGpuMxScaleLayout : public MxScaleLayoutGpuFixture<::testing::TestWithParam<ScalePrepCase>>
{
};

TEST_P(TestGpuMxScaleLayout, MatchesHostReference)
{
    const auto [format, sourceOrder, operandOrder, mnSigned, kbSigned] = GetParam();
    const auto mn = static_cast<size_t>(mnSigned);
    const auto kb = static_cast<size_t>(kbSigned);

    // Random natural scale bytes, plus the byte patterns a float round-trip would
    // corrupt (0x80 is -0 in the top byte of a word, 0xFF/0x7F build NaNs).
    std::mt19937 rng(static_cast<uint32_t>(mn * 1000 + kb));
    std::uniform_int_distribution<int> byteDist(0, 255);
    std::vector<uint8_t> natural(mn * kb);
    for(auto& value : natural)
    {
        value = static_cast<uint8_t>(byteDist(rng));
    }
    const std::vector<uint8_t> specials = {0x00, 0x80, 0x7F, 0xFF, 0xFE, 0x01};
    for(size_t i = 0; i < specials.size() && i < natural.size(); ++i)
    {
        natural[i] = specials[i];
    }

    // What the user hands in (natural data in the requested order) and what
    // hipBLASLt must receive: natural scales in the operand's order, or a swizzle
    // (only for K-contiguous operands).
    const auto source
        = sourceOrder == MxOrder::K_CONTIGUOUS ? natural : transposeHost(natural, mn, kb);
    std::vector<uint8_t> expected;
    switch(format)
    {
    case MxScaleFormat::SWIZZLED_GFX950:
        expected = swizzleGfx950Host(natural, mn, kb);
        break;
    case MxScaleFormat::SWIZZLED_GFX1250:
        expected = swizzleGfx1250Host(natural, mn, kb);
        break;
    case MxScaleFormat::NATURAL:
    default:
        expected = operandOrder == MxOrder::K_CONTIGUOUS ? natural : transposeHost(natural, mn, kb);
        break;
    }

    const MxScalePrep prep(sourceOrder, operandOrder, format, mnSigned, kbSigned);

    const auto deviceSource = upload(source);
    // Fill the workspace with garbage so missing padding writes are caught.
    const auto workspace = deviceAlloc(prep.workspaceSize());
    ASSERT_EQ(
        hipMemset(workspace.get(), 0xA5, prep.workspaceSize() == 0 ? 1 : prep.workspaceSize()),
        hipSuccess);

    const void* result = prep.run(_handle, nullptr, deviceSource.get(), workspace.get());
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    std::vector<uint8_t> actual(expected.size());
    ASSERT_EQ(hipMemcpy(actual.data(), result, actual.size(), hipMemcpyDeviceToHost), hipSuccess);

    size_t mismatches = 0;
    size_t firstMismatch = actual.size();
    for(size_t i = 0; i < actual.size(); ++i)
    {
        if(actual[i] != expected[i])
        {
            firstMismatch = mismatches == 0 ? i : firstMismatch;
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u) << toString(format) << " from " << toString(sourceOrder) << " for a "
                              << toString(operandOrder) << " operand, mn=" << mn << " kb=" << kb
                              << " (" << prep.describe() << ") first mismatch at byte "
                              << firstMismatch;
}

// The A and B scales of one GEMM share a single relayout launch when both need
// the same target; each must still come out exactly as it would alone, even with
// different shapes and source orders.
class TestGpuMxScaleLayoutPair : public MxScaleLayoutGpuFixture<::testing::Test>
{
};

TEST_F(TestGpuMxScaleLayoutPair, FusedRunMatchesHostReference)
{
    struct Scale
    {
        MxOrder order;
        size_t mn;
        size_t kb;
    };
    // Two and three 64-wide tiles along K, so the second scale's tiles start mid-grid.
    const std::array<Scale, 2> scales
        = {Scale{MxOrder::K_CONTIGUOUS, 48, 65}, Scale{MxOrder::MN_CONTIGUOUS, 96, 130}};

    for(const auto format : {MxScaleFormat::SWIZZLED_GFX950, MxScaleFormat::SWIZZLED_GFX1250})
    {
        std::vector<std::vector<uint8_t>> expected;
        std::vector<DevicePtr> sources;
        std::vector<DevicePtr> workspaces;
        std::vector<MxScalePrep> preps;
        std::mt19937 rng(7);
        for(const auto& scale : scales)
        {
            std::vector<uint8_t> natural(scale.mn * scale.kb);
            for(auto& value : natural)
            {
                value = static_cast<uint8_t>(rng());
            }
            expected.push_back(format == MxScaleFormat::SWIZZLED_GFX950
                                   ? swizzleGfx950Host(natural, scale.mn, scale.kb)
                                   : swizzleGfx1250Host(natural, scale.mn, scale.kb));
            const auto source = scale.order == MxOrder::K_CONTIGUOUS
                                    ? natural
                                    : transposeHost(natural, scale.mn, scale.kb);
            sources.push_back(upload(source));
            preps.emplace_back(scale.order,
                               MxOrder::K_CONTIGUOUS,
                               format,
                               static_cast<int64_t>(scale.mn),
                               static_cast<int64_t>(scale.kb));
            workspaces.push_back(deviceAlloc(preps.back().workspaceSize()));
            ASSERT_EQ(hipMemset(workspaces.back().get(), 0xA5, preps.back().workspaceSize()),
                      hipSuccess);
        }

        const auto [outA, outB] = MxScalePrep::runPair(preps[0],
                                                       sources[0].get(),
                                                       workspaces[0].get(),
                                                       preps[1],
                                                       sources[1].get(),
                                                       workspaces[1].get(),
                                                       _handle,
                                                       nullptr);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const std::array<const void*, 2> outputs = {outA, outB};
        for(size_t i = 0; i < outputs.size(); ++i)
        {
            std::vector<uint8_t> actual(expected[i].size());
            ASSERT_EQ(hipMemcpy(actual.data(), outputs[i], actual.size(), hipMemcpyDeviceToHost),
                      hipSuccess);
            EXPECT_EQ(actual, expected[i]) << toString(format) << " scale " << i;
        }
    }
}

// Names like "SWIZZLED_GFX950_K_CONTIGUOUS_48x5", so one format can be selected with
// --gtest_filter (e.g. "*NATURAL*"); the instantiation prefix names the operand order.
namespace
{
std::string scalePrepCaseName(const ::testing::TestParamInfo<ScalePrepCase>& info)
{
    const auto [format, order, operandOrder, mn, kBlocks] = info.param;
    static_cast<void>(operandOrder);
    return std::string(toString(format)) + "_" + toString(order) + "_" + std::to_string(mn) + "x"
           + std::to_string(kBlocks);
}
} // namespace

// Swizzled formats (K-contiguous operands only): the relayout kernel pads and tiles
// by shape, so they run over the whole shape grid.
INSTANTIATE_TEST_SUITE_P(
    ,
    TestGpuMxScaleLayout,
    ::testing::Combine(::testing::Values(MxScaleFormat::SWIZZLED_GFX950,
                                         MxScaleFormat::SWIZZLED_GFX1250),
                       ::testing::Values(MxOrder::K_CONTIGUOUS, MxOrder::MN_CONTIGUOUS),
                       ::testing::Values(MxOrder::K_CONTIGUOUS),
                       ::testing::Values<int64_t>(1, 16, 17, 32, 48, 64, 96, 256, 1000),
                       ::testing::Values<int64_t>(1, 3, 4, 5, 8, 12, 16, 33, 65, 128)),
    scalePrepCaseName);

// Natural scales are passed through, or transposed by one hipblasLtMatrixTransform
// into the operand's order (rocRoller reads a scale in its operand's order). Only a
// vector (mn or kBlocks of 1) changes that choice, so a few shapes cover it.
INSTANTIATE_TEST_SUITE_P(KContiguousOperand,
                         TestGpuMxScaleLayout,
                         ::testing::Combine(::testing::Values(MxScaleFormat::NATURAL),
                                            ::testing::Values(MxOrder::K_CONTIGUOUS,
                                                              MxOrder::MN_CONTIGUOUS),
                                            ::testing::Values(MxOrder::K_CONTIGUOUS),
                                            ::testing::Values<int64_t>(1, 17, 96),
                                            ::testing::Values<int64_t>(1, 5, 33)),
                         scalePrepCaseName);

INSTANTIATE_TEST_SUITE_P(MnContiguousOperand,
                         TestGpuMxScaleLayout,
                         ::testing::Combine(::testing::Values(MxScaleFormat::NATURAL),
                                            ::testing::Values(MxOrder::K_CONTIGUOUS,
                                                              MxOrder::MN_CONTIGUOUS),
                                            ::testing::Values(MxOrder::MN_CONTIGUOUS),
                                            ::testing::Values<int64_t>(1, 17, 96),
                                            ::testing::Values<int64_t>(1, 5, 33)),
                         scalePrepCaseName);
