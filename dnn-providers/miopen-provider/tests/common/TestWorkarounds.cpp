// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "TestWorkarounds.hpp"
#include "Workarounds.hpp"

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

TEST(TestWorkaroundsIssue6979, PredicateMatchesGraphNotSupported)
{
    const hipdnn_frontend::Error result(hipdnn_frontend::ErrorCode::GRAPH_NOT_SUPPORTED,
                                        "no applicable engine");
    EXPECT_TRUE(IS_WORKAROUND_ISSUE_6979(result));
}

TEST(TestWorkaroundsIssue6979, PredicateRejectsBackendError)
{
    const hipdnn_frontend::Error result(hipdnn_frontend::ErrorCode::HIPDNN_BACKEND_ERROR,
                                        "real backend failure");
    EXPECT_FALSE(IS_WORKAROUND_ISSUE_6979(result));
}

TEST(TestWorkaroundsIssue6979, PredicateRejectsOk)
{
    const hipdnn_frontend::Error result;
    EXPECT_FALSE(IS_WORKAROUND_ISSUE_6979(result));
}

// Outputs of more than 2^31 - 1 elements whose slices are small, so no index overflows.
TEST(TestWorkaroundsAlmiopen3242, AcceptsLargeBatchesOfSmallSlices)
{
    using namespace miopen_plugin::workaround_almiopen_3242;

    // ROCM-37676: 2,949,120,000 elements, 50 * 120 per slice channels-last and 60 * 50
    // channels-first.
    const std::vector<int64_t> dims = {8192, 120, 60, 50};
    EXPECT_FALSE(threadIndexOverflows(dims, {360000, 1, 6000, 120}, 1));
    EXPECT_FALSE(threadIndexOverflows(dims, {360000, 3000, 50, 1}, 1));

    // ROCM-15303: 5,133,828,096 elements, 34 * 256 per slice.
    EXPECT_FALSE(threadIndexOverflows({589824, 256, 1, 34}, {8704, 1, 8704, 256}, 1));
}

// ALMIOPEN-3242: a 46341 x 46341 slice. Channels-last splits the image into rows instead.
TEST(TestWorkaroundsAlmiopen3242, DeclinesTheFaultingImageOnlyWhereOneSliceHoldsIt)
{
    using namespace miopen_plugin::workaround_almiopen_3242;
    constexpr int64_t EXTENT = 46341;
    constexpr int64_t AREA = EXTENT * EXTENT;
    const std::vector<int64_t> dims = {1, 1, EXTENT, EXTENT};

    EXPECT_TRUE(threadIndexOverflows(dims, {AREA, AREA, EXTENT, 1}, 1));
    EXPECT_FALSE(threadIndexOverflows({1, 2, EXTENT, EXTENT}, {2 * AREA, 1, 2 * EXTENT, 2}, 1));
}

// With tiling the step is about the slice length, so the last index overflows above 2^30.
TEST(TestWorkaroundsAlmiopen3242, DeclinesAboveTheLimitOfATiledSlice)
{
    using namespace miopen_plugin::workaround_almiopen_3242;
    constexpr int64_t LIMIT = 1073741824;

    EXPECT_FALSE(threadIndexOverflows({1, 1, 1, LIMIT}, {LIMIT, LIMIT, LIMIT, 1}, 1));
    EXPECT_TRUE(
        threadIndexOverflows({1, 1, 1, LIMIT + 1}, {LIMIT + 1, LIMIT + 1, LIMIT + 1, 1}, 1));

    // Rank 3 is padded to rank 4 and rank 5 multiplies all three spatial extents.
    EXPECT_FALSE(threadIndexOverflows({1, 1, LIMIT}, {LIMIT, LIMIT, 1}, 1));
    EXPECT_TRUE(threadIndexOverflows({1, 1, LIMIT + 1}, {LIMIT + 1, LIMIT + 1, 1}, 1));
    EXPECT_FALSE(
        threadIndexOverflows({1, 1, 1024, 1024, 1024}, {LIMIT, LIMIT, 1048576, 1024, 1}, 1));
    EXPECT_TRUE(threadIndexOverflows(
        {1, 1, 1025, 1024, 1024}, {1025LL * 1048576, 1025LL * 1048576, 1048576, 1024, 1}, 1));
}

// Without tiling (a grid of 32 or more slices) the step is one block of 256.
TEST(TestWorkaroundsAlmiopen3242, DeclinesAboveTheLimitOfAnUntiledSlice)
{
    using namespace miopen_plugin::workaround_almiopen_3242;
    constexpr int64_t LIMIT = 2147483648LL - 256;

    EXPECT_FALSE(threadIndexOverflows({32, 1, 1, LIMIT}, {LIMIT, LIMIT, LIMIT, 1}, 1));
    EXPECT_TRUE(
        threadIndexOverflows({32, 1, 1, LIMIT + 1}, {LIMIT + 1, LIMIT + 1, LIMIT + 1, 1}, 1));
}

// 3D channels-last slices hold the channels of one group.
TEST(TestWorkaroundsAlmiopen3242, DividesChannelsByGroupsFor3dChannelsLast)
{
    using namespace miopen_plugin::workaround_almiopen_3242;
    const std::vector<int64_t> dims = {1, 4, 1, 32768, 16384};
    const std::vector<int64_t> strides = {2147483648, 1, 2147483648, 65536, 4};

    EXPECT_TRUE(threadIndexOverflows(dims, strides, 1));
    EXPECT_FALSE(threadIndexOverflows(dims, strides, 2));
}

TEST(TestWorkaroundsAlmiopen3242, HandlesEmptyAndOverflowingDims)
{
    using namespace miopen_plugin::workaround_almiopen_3242;
    constexpr int64_t HUGE_DIM = std::numeric_limits<int64_t>::max();

    EXPECT_FALSE(threadIndexOverflows({0, 1, HUGE_DIM, HUGE_DIM}, {1, 1, 1, 1}, 1));
    EXPECT_TRUE(threadIndexOverflows({1, 1, HUGE_DIM, HUGE_DIM}, {1, 1, 1, 1}, 1));
}

TEST(TestWorkaroundsAlmiopen3776, ArchLimitsMatchMiopenGetMaxWorkgroupsYZ)
{
    using namespace miopen_plugin::workaround_almiopen_3776;
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx1250"), 65535ULL);
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx1250-strict"), 65535ULL);
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx1200"), 65536ULL);
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx1201:xnack-"), 65536ULL);
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx1151"), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx1101"), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(maxWorkgroupsYZForArch("gfx942:sramecc+:xnack-"),
              std::numeric_limits<uint64_t>::max());
}

TEST(TestWorkaroundsAlmiopen3776, DeclinesAtExactGridYBoundaryFor2dChannelsFirst)
{
    using namespace miopen_plugin::workaround_almiopen_3776;
    // 65535 * 256 = 16,776,960 (at gfx1250 limit); 65536 * 256 = 16,777,216 (exceeds gfx1250,
    // at gfx120* limit); 65536 * 256 + 1 (exceeds both gfx1250 and gfx120*).
    constexpr int64_t LEN_65535 = 65535LL * 256LL;
    constexpr int64_t LEN_65537 = 65536LL * 256LL + 1LL;
    const std::vector<int64_t> at65535 = {1, 1, 1, LEN_65535};
    const std::vector<int64_t> at65535Strides = {LEN_65535, LEN_65535, LEN_65535, 1};
    const std::vector<int64_t> at65536 = {1, 1, 4096, 4096};
    const std::vector<int64_t> at65536Strides = {16777216, 16777216, 4096, 1};
    const std::vector<int64_t> at65537 = {1, 1, 1, LEN_65537};
    const std::vector<int64_t> at65537Strides = {LEN_65537, LEN_65537, LEN_65537, 1};

    EXPECT_EQ(naiveConvFwdSpatialTiles(at65535, at65535Strides, 1), 65535ULL);
    EXPECT_EQ(naiveConvFwdSpatialTiles(at65536, at65536Strides, 1), 65536ULL);
    EXPECT_EQ(naiveConvFwdSpatialTiles(at65537, at65537Strides, 1), 65537ULL);

    EXPECT_FALSE(declinesForArch(at65535, at65535Strides, 1, "gfx1250"));
    EXPECT_TRUE(declinesForArch(at65536, at65536Strides, 1, "gfx1250"));
    EXPECT_FALSE(declinesForArch(at65536, at65536Strides, 1, "gfx1201"));
    EXPECT_TRUE(declinesForArch(at65537, at65537Strides, 1, "gfx1201"));
    EXPECT_FALSE(declinesForArch(at65537, at65537Strides, 1, "gfx1151"));
    EXPECT_FALSE(declinesForArch(at65537, at65537Strides, 1, "gfx942"));
}

TEST(TestWorkaroundsAlmiopen3776, RespectsSpatialTilingGridSizeThreshold)
{
    using namespace miopen_plugin::workaround_almiopen_3776;
    // 2D NCHW: spatial tiling is active only when n * k < 32.
    const std::vector<int64_t> below32 = {1, 31, 4096, 4096};
    const std::vector<int64_t> below32Strides = {31LL * 16777216, 16777216, 4096, 1};
    const std::vector<int64_t> at32 = {1, 32, 4096, 4096};
    const std::vector<int64_t> at32Strides = {32LL * 16777216, 16777216, 4096, 1};

    EXPECT_TRUE(declinesForArch(below32, below32Strides, 1, "gfx1250"));
    EXPECT_FALSE(declinesForArch(at32, at32Strides, 1, "gfx1250"));
}

TEST(TestWorkaroundsAlmiopen3776, Handles2dChannelsLastAnd3dAnd1dLayouts)
{
    using namespace miopen_plugin::workaround_almiopen_3776;

    // 2D NHWC: grid_size = n * ho, thread_length = wo * k.
    // With ho = 4096 >= 32, tiling is inactive even though ho * wo = 16,777,216.
    const std::vector<int64_t> nhwcTall = {1, 1, 4096, 4096};
    const std::vector<int64_t> nhwcTallStrides = {16777216, 1, 4096, 1};
    EXPECT_EQ(naiveConvFwdSpatialTiles(nhwcTall, nhwcTallStrides, 1), 1ULL);
    EXPECT_FALSE(declinesForArch(nhwcTall, nhwcTallStrides, 1, "gfx1250"));

    // With n * ho = 1 < 32 and wo * k = 16,777,216, 2D NHWC tiles to 65536.
    const std::vector<int64_t> nhwcWide = {1, 16, 1, 1048576};
    const std::vector<int64_t> nhwcWideStrides = {16777216, 1, 16777216, 16};
    EXPECT_EQ(naiveConvFwdSpatialTiles(nhwcWide, nhwcWideStrides, 1), 65536ULL);
    EXPECT_TRUE(declinesForArch(nhwcWide, nhwcWideStrides, 1, "gfx1250"));

    // 3D NCDHW: grid_size = n * k, thread_length = do * ho * wo (ALMIOPEN-3776 PyTorch shape).
    const std::vector<int64_t> ncdhw = {1, 1, 256, 256, 256};
    const std::vector<int64_t> ncdhwStrides = {16777216, 16777216, 65536, 256, 1};
    EXPECT_EQ(naiveConvFwdSpatialTiles(ncdhw, ncdhwStrides, 1), 65536ULL);
    EXPECT_TRUE(declinesForArch(ncdhw, ncdhwStrides, 1, "gfx1250"));

    // 3D NDHWC: grid_size = n * groups * do, thread_length = ho * wo * (k / groups).
    const std::vector<int64_t> ndhwc = {1, 4, 2, 1024, 8192};
    const std::vector<int64_t> ndhwcStrides
        = {2LL * 1024 * 8192 * 4, 1, 1024LL * 8192 * 4, 8192LL * 4, 4};
    // groups = 2 => grid_size = 1 * 2 * 2 = 4 < 32, thread_length = 1024 * 8192 * 2 = 16,777,216.
    EXPECT_EQ(naiveConvFwdSpatialTiles(ndhwc, ndhwcStrides, 2), 65536ULL);
    EXPECT_TRUE(declinesForArch(ndhwc, ndhwcStrides, 2, "gfx1250"));
    // groups = 4 => grid_size = 8 < 32, thread_length = 8,388,608 => 32768 tiles (safe).
    EXPECT_EQ(naiveConvFwdSpatialTiles(ndhwc, ndhwcStrides, 4), 32768ULL);
    EXPECT_FALSE(declinesForArch(ndhwc, ndhwcStrides, 4, "gfx1250"));

    // 1D NCL padded to 2D NCHW: grid_size = n * k = 1 < 32, thread_length = L = 16,777,216.
    const std::vector<int64_t> ncl = {1, 1, 16777216};
    const std::vector<int64_t> nclStrides = {16777216, 16777216, 1};
    EXPECT_EQ(naiveConvFwdSpatialTiles(ncl, nclStrides, 1), 65536ULL);
    EXPECT_TRUE(declinesForArch(ncl, nclStrides, 1, "gfx1250"));
}
