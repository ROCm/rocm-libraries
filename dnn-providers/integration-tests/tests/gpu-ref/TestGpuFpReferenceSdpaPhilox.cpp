// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// The GPU Philox dropout keep mask (SEM-015) against the CPU generator element by element, and
// against the mask words real AOTriton builds produced (the vectors of
// hipdnn_test_sdk/tests/utilities/TestPhiloxDropoutMask.cpp).

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <hipdnn-gpu-ref/GpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using hipdnn_gpu_ref::GpuFpReferenceSdpa;
using hipdnn_test_sdk::utilities::fillPhiloxKeepMask;
using hipdnn_test_sdk::utilities::PhiloxMaskShape;

namespace
{

struct MaskCase
{
    const char* name;
    PhiloxMaskShape shape;
    uint64_t seed;
    uint64_t offset;
    float probability;
};

std::vector<float> gpuMask(const MaskCase& c)
{
    auto mask = GpuFpReferenceSdpa::drawPhiloxKeepMask(c.seed,
                                                       c.offset,
                                                       c.probability,
                                                       c.shape.batch,
                                                       c.shape.heads,
                                                       c.shape.seqLenQ,
                                                       c.shape.seqLenKv);
    const auto* data = mask->memory().hostData();
    return {data, data + mask->elementCount()};
}

} // namespace

TEST(TestGpuFpReferenceSdpaPhilox, MaskEqualsTheCpuGeneratorElementByElement)
{
    SKIP_IF_NO_DEVICES();
    const std::vector<MaskCase> cases = {
        {"dense, Skv a multiple of 4", {1, 2, 16, 32}, 0x0123456789ABCDEFULL, 77U, 0.25F},
        {"odd Skv", {2, 3, 5, 13}, 1234U, 12U, 0.25F},
        {"Skv 70, planes", {2, 3, 40, 70}, 1234U, 12U, 0.25F},
        {"Skv 1", {2, 2, 7, 1}, 99U, 3U, 0.5F},
        {"the f32 threshold of a probability that is not exact", {1, 2, 9, 21}, 5U, 8U, 0.1F},
        {"an offset whose counters carry into the high word",
         {1, 2, 6, 11},
         0xFEDCBA9876543210ULL,
         0xFFFFFFF0ULL,
         0.75F},
    };
    for(const auto& c : cases)
    {
        SCOPED_TRACE(c.name);
        const auto& s = c.shape;
        std::vector<float> expected(
            static_cast<size_t>(s.batch * s.heads * s.seqLenQ * s.seqLenKv));
        fillPhiloxKeepMask(expected.data(), c.seed, c.offset, c.probability, s);
        const auto actual = gpuMask(c);
        ASSERT_EQ(actual.size(), expected.size());
        size_t kept = 0;
        for(size_t i = 0; i < expected.size(); ++i)
        {
            ASSERT_EQ(actual[i], expected[i]) << "element " << i;
            kept += expected[i] != 0.0F ? 1 : 0;
        }
        if(expected.size() > 100)
        {
            EXPECT_GT(kept, 0U);
            EXPECT_LT(kept, expected.size());
        }
    }
}

TEST(TestGpuFpReferenceSdpaPhilox, ReproducesAotriton015sMaskBitForBit)
{
    SKIP_IF_NO_DEVICES();
    constexpr std::array<uint32_t, 16> ROWS = {0x3D97FBDDU,
                                               0xF1B477FFU,
                                               0x7FE7E541U,
                                               0xFFACFE63U,
                                               0xA3FFEFEAU,
                                               0x9BB76B7EU,
                                               0xEFF6DFC6U,
                                               0x9573B7FAU,
                                               0x7FB6FFEAU,
                                               0x5F57FFFEU,
                                               0xE7B7FF61U,
                                               0xFE5587FFU,
                                               0xFF2BB5D6U,
                                               0x5DB6D7BFU,
                                               0x7ECF6EF9U,
                                               0xBEE9FFDFU};
    const auto mask = gpuMask({"aotriton", {1, 1, 16, 32}, 0x0123456789ABCDEFULL, 77U, 0.25F});
    ASSERT_EQ(mask.size(), ROWS.size() * 32U);
    for(size_t row = 0; row < ROWS.size(); ++row)
    {
        uint32_t bits = 0;
        for(size_t key = 0; key < 32; ++key)
        {
            if(mask[row * 32U + key] != 0.0F)
            {
                bits |= uint32_t{1} << key;
            }
        }
        EXPECT_EQ(bits, ROWS[row]) << "row " << row;
    }
}

namespace hipdnn_gpu_ref
{

struct TestGpuFpReferenceSdpaPhiloxAccess
{
    static void launch(float* mask,
                       uint64_t seed,
                       uint64_t offset,
                       int32_t threshold,
                       int64_t rows,
                       int64_t seqKv,
                       int64_t maxThreads)
    {
        GpuFpReferenceSdpa::launchSdpaPhiloxMask(
            mask, seed, offset, threshold, rows, seqKv, maxThreads);
    }
};

} // namespace hipdnn_gpu_ref

TEST(TestGpuFpReferenceSdpaPhilox, GridStrideLoopMatchesCpuAcrossMultipleIterations)
{
    SKIP_IF_NO_DEVICES();
    const PhiloxMaskShape shape{2, 3, 17, 13};
    constexpr uint64_t SEED = 0x0123456789ABCDEFULL;
    constexpr uint64_t OFFSET = 0xFFFFFF80ULL;
    constexpr float P = 0.3F;
    constexpr int64_t MAX_THREADS = 64;

    hipdnn_data_sdk::utilities::Tensor<float> gpuTensor(
        std::vector<int64_t>{shape.batch, shape.heads, shape.seqLenQ, shape.seqLenKv});
    gpuTensor.fillWithValue(7.0F);
    hipdnn_gpu_ref::TestGpuFpReferenceSdpaPhiloxAccess::launch(
        static_cast<float*>(gpuTensor.memory().deviceData()),
        SEED,
        OFFSET,
        hipdnn_test_sdk::utilities::philoxDropoutThreshold(P),
        shape.batch * shape.heads * shape.seqLenQ,
        shape.seqLenKv,
        MAX_THREADS);
    gpuTensor.memory().markDeviceModified();

    std::vector<float> expected(
        static_cast<size_t>(shape.batch * shape.heads * shape.seqLenQ * shape.seqLenKv));
    fillPhiloxKeepMask(expected.data(), SEED, OFFSET, P, shape);

    const auto* actual = gpuTensor.memory().hostData();
    ASSERT_EQ(gpuTensor.elementCount(), expected.size());
    size_t kept = 0;
    for(size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_EQ(actual[i], expected[i]) << "element " << i;
        kept += expected[i] != 0.0F ? 1 : 0;
    }
    EXPECT_GT(kept, 0U);
    EXPECT_LT(kept, expected.size());
}
