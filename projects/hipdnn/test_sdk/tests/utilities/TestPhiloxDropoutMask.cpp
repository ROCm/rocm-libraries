// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The Philox dropout mask (SEM-015) pinned by known-answer vectors. The Random123 vectors are its
// kat_vectors for philox4x32 with 10 rounds. The mask words were produced by real AOTriton
// builds on a GPU:
// - AOTriton b5e8cfb (0.15), `fast_dropout_mask`: one (batch, head) plane of Sq 16 x Skv 32,
//   seed 0x0123456789ABCDEF, offset 77, p 0.25, row stride cdiv(32, 4) = 8;
// - PyTorch 2.10 (AOTriton 0.11.1) `aten::_scaled_dot_product_flash_attention(q, k, v, 0.25,
//   false, return_debug_mask=true)` on gfx1151 after `torch.manual_seed(1234)`, q/k/v `randn`
//   f16 [2, 3, 40|70|70, 64]: it returned seed 1234 and offset 12, and its debug mask. AOTriton
//   0.11.1 swaps words 1 and 2 of each group of four keys.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>

using namespace hipdnn_test_sdk::utilities;

namespace
{

TEST(TestPhiloxDropoutMask, MatchesTheRandom123KnownAnswers)
{
    EXPECT_EQ(philox4x32({0U, 0U, 0U, 0U}, 0U, 0U),
              (PhiloxWords{0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U}));
    EXPECT_EQ(
        philox4x32({0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU}, 0xffffffffU, 0xffffffffU),
        (PhiloxWords{0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU}));
    EXPECT_EQ(
        philox4x32({0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U}, 0xa4093822U, 0x299f31d0U),
        (PhiloxWords{0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U}));
}

// Bit j of the result is key firstKey + j's keep bit.
template <size_t N>
uint64_t keepBits(uint64_t seed,
                  uint64_t offset,
                  float p,
                  const PhiloxMaskShape& shape,
                  int64_t b,
                  int64_t h,
                  int64_t i,
                  int64_t firstKey)
{
    uint64_t bits = 0;
    for(size_t j = 0; j < N; ++j)
    {
        if(philoxKeeps(seed, offset, p, shape, b, h, i, firstKey + static_cast<int64_t>(j)))
        {
            bits |= uint64_t{1} << j;
        }
    }
    return bits;
}

TEST(TestPhiloxDropoutMask, ReproducesAotriton015sMaskBitForBit)
{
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
    const PhiloxMaskShape shape{1, 1, 16, 32};
    for(size_t row = 0; row < ROWS.size(); ++row)
    {
        const auto at = static_cast<int64_t>(row);
        EXPECT_EQ(keepBits<32>(0x0123456789ABCDEFULL, 77U, 0.25F, shape, 0, 0, at, 0), ROWS[row])
            << "row " << row;
    }
}

// PyTorch 2.10's AOTriton 0.11.1 takes words {0, 2, 1, 3} for the keys of a group; the counters
// (batch, head and row positions over several planes) are the same as in 0.15.
TEST(TestPhiloxDropoutMask, CountersReproducePyTorch210sMask)
{
    struct Row
    {
        int64_t batch;
        int64_t head;
        int64_t row;
        uint64_t low; // keys 0..63
        uint64_t high; // keys 64..69
    };
    constexpr std::array<Row, 3> ROWS = {Row{0, 0, 0, 0xFFBFB6FFEF3F7EDFULL, 0x3EU},
                                         Row{1, 2, 39, 0xFEFDB4FEE65FB5DFULL, 0x15U},
                                         Row{1, 1, 17, 0xFB2FDFF6F859BF7EULL, 0x1AU}};
    constexpr std::array<size_t, 4> WORD_FOR_KEY = {0, 2, 1, 3};
    const PhiloxMaskShape shape{2, 3, 40, 70};
    const auto threshold = philoxDropoutThreshold(0.25F);
    const auto bits = [&](const Row& at, int64_t firstKey, size_t count) {
        uint64_t result = 0;
        for(size_t j = 0; j < count; ++j)
        {
            const auto key = firstKey + static_cast<int64_t>(j);
            const auto words
                = philoxWordsAt(1234U, philoxCounterOf(12U, shape, at.batch, at.head, at.row, key));
            if(static_cast<int32_t>(words[WORD_FOR_KEY[static_cast<size_t>(key % 4)]]) > threshold)
            {
                result |= uint64_t{1} << j;
            }
        }
        return result;
    };
    for(const auto& expected : ROWS)
    {
        EXPECT_EQ(bits(expected, 0, 64), expected.low);
        EXPECT_EQ(bits(expected, 64, 6), expected.high);
    }
}

TEST(TestPhiloxDropoutMask, StepsOneCounterPerFourKeysAndOneRowStridePerRow)
{
    // cdiv(13, 4) = 4 counters a row.
    const PhiloxMaskShape shape{2, 3, 5, 13};
    EXPECT_EQ(philoxCounterOf(100U, shape, 1, 2, 3, 9),
              100U + ((1U * 3U + 2U) * 5U + 3U) * 4U + 2U);
    // Counters past 2^32 carry into c1.
    const uint64_t high = (uint64_t{1} << 32) + 5U;
    EXPECT_EQ(philoxWordsAt(7U, high), philox4x32({5U, 1U, 0U, 0U}, 7U, 0U));
}

// The plane product reaches 6e11, past 32 bits; 600615022110 is
// 100 + ((2 * 100000 + 5) * 3000 + 7) * 1001 + 13 / 4, evaluated with arbitrary-precision
// integers.
TEST(TestPhiloxDropoutMask, CounterIsComputedIn64Bits)
{
    const PhiloxMaskShape shape{4, 100000, 3000, 4001};
    EXPECT_EQ(philoxCounterOf(100U, shape, 2, 5, 7, 13), 600615022110ULL);
}

TEST(TestPhiloxDropoutMask, ThresholdIsTheF32ExpressionClampedToInt32)
{
    EXPECT_EQ(philoxDropoutThreshold(0.0F), std::numeric_limits<int32_t>::min());
    EXPECT_EQ(philoxDropoutThreshold(0.1F), -1717986944);
    EXPECT_EQ(philoxDropoutThreshold(0.25F), -1073741824);
    EXPECT_EQ(philoxDropoutThreshold(0.5F), 0);
    EXPECT_EQ(philoxDropoutThreshold(0.75F), 1073741824);
    EXPECT_EQ(philoxDropoutThreshold(0.9F), 1717986816);
    EXPECT_EQ(philoxDropoutThreshold(0.099648498F), -1719496576);
    EXPECT_EQ(philoxDropoutThreshold(1.0F), std::numeric_limits<int32_t>::max());
}

// Forward and backward draw one mask: the filled mask is the same on every call and equals the
// single-element function at every position, a shape whose key extent is not a multiple of 4
// included.
TEST(TestPhiloxDropoutMask, FilledMaskEqualsTheElementFunctionAndRepeats)
{
    const PhiloxMaskShape shape{2, 3, 5, 13};
    const auto count
        = static_cast<size_t>(shape.batch * shape.heads * shape.seqLenQ * shape.seqLenKv);
    std::vector<float> forward(count);
    std::vector<float> backward(count);
    fillPhiloxKeepMask(forward.data(), 1234U, 12U, 0.25F, shape);
    fillPhiloxKeepMask(backward.data(), 1234U, 12U, 0.25F, shape);
    EXPECT_EQ(forward, backward);

    size_t at = 0;
    size_t kept = 0;
    for(int64_t b = 0; b < shape.batch; ++b)
    {
        for(int64_t h = 0; h < shape.heads; ++h)
        {
            for(int64_t i = 0; i < shape.seqLenQ; ++i)
            {
                for(int64_t j = 0; j < shape.seqLenKv; ++j, ++at)
                {
                    const bool keeps = philoxKeeps(1234U, 12U, 0.25F, shape, b, h, i, j);
                    EXPECT_EQ(forward[at], keeps ? 1.0F : 0.0F)
                        << "b=" << b << " h=" << h << " i=" << i << " j=" << j;
                    kept += keeps ? 1 : 0;
                }
            }
        }
    }
    EXPECT_GT(kept, 0U);
    EXPECT_LT(kept, count);
}

// The dump a reference writes is the mask it applies: whatever the dump held before is replaced by
// the keep mask of the seed, offset and probability, element for element.
TEST(TestPhiloxDropoutMask, DumpHoldsTheMaskTheReferenceApplies)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
    const PhiloxMaskShape shape{2, 3, 5, 13};
    const std::vector<int64_t> dims = {shape.batch, shape.heads, shape.seqLenQ, shape.seqLenKv};
    const auto tensor = [](int64_t uid, DataType type, std::vector<int64_t> tensorDims) {
        TensorAttributesT attrs;
        attrs.uid = uid;
        attrs.data_type = type;
        attrs.dims = tensorDims;
        attrs.strides.assign(tensorDims.size(), 1);
        for(size_t i = tensorDims.size() - 1; i-- > 0;)
        {
            attrs.strides[i] = attrs.strides[i + 1] * tensorDims[i + 1];
        }
        return attrs;
    };
    const auto q = tensor(1, DataType::FLOAT, {shape.batch, shape.heads, shape.seqLenQ, 8});
    const auto k = tensor(2, DataType::FLOAT, {shape.batch, shape.heads, shape.seqLenKv, 8});

    int64_t seed = 1234;
    int64_t offset = 12;
    for(const float p : {0.25F, 0.0F})
    {
        std::vector<float> dump(
            static_cast<size_t>(shape.batch * shape.heads * shape.seqLenQ * shape.seqLenKv), 7.0F);
        const PhiloxDrawParams draw{tensor(3, DataType::INT64, {1}),
                                    tensor(4, DataType::INT64, {1}),
                                    p,
                                    tensor(5, DataType::FLOAT, dims)};
        const std::unordered_map<int64_t, void*> variantPack
            = {{3, &seed}, {4, &offset}, {5, dump.data()}};
        const auto mask = drawPhiloxKeepMask(q, k, draw, variantPack);

        size_t at = 0;
        for(int64_t b = 0; b < shape.batch; ++b)
        {
            for(int64_t h = 0; h < shape.heads; ++h)
            {
                for(int64_t i = 0; i < shape.seqLenQ; ++i)
                {
                    for(int64_t j = 0; j < shape.seqLenKv; ++j, ++at)
                    {
                        const float expected
                            = (p == 0.0F || philoxKeeps(1234U, 12U, p, shape, b, h, i, j)) ? 1.0F
                                                                                           : 0.0F;
                        EXPECT_EQ(dump[at], expected)
                            << "p=" << p << " b=" << b << " h=" << h << " i=" << i << " j=" << j;
                        EXPECT_EQ(mask->getHostValue(b, h, i, j), dump[at]);
                    }
                }
            }
        }
    }
}

TEST(TestPhiloxDropoutMask, DumpRejectsInvalidOrOverlappingStridesAndAcceptsPaddedOrPermuted)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
    const PhiloxMaskShape shape{2, 3, 5, 13};
    const std::vector<int64_t> dims = {shape.batch, shape.heads, shape.seqLenQ, shape.seqLenKv};
    const auto makeTensor = [](int64_t uid,
                               DataType type,
                               std::vector<int64_t> tensorDims,
                               std::vector<int64_t> tensorStrides) {
        TensorAttributesT attrs;
        attrs.uid = uid;
        attrs.data_type = type;
        attrs.dims = std::move(tensorDims);
        attrs.strides = std::move(tensorStrides);
        return attrs;
    };
    const auto q = makeTensor(
        1, DataType::FLOAT, {shape.batch, shape.heads, shape.seqLenQ, 8}, {120, 40, 8, 1});
    const auto k = makeTensor(
        2, DataType::FLOAT, {shape.batch, shape.heads, shape.seqLenKv, 8}, {312, 104, 8, 1});
    const auto seed = makeTensor(3, DataType::INT64, {1}, {1});
    const auto offset = makeTensor(4, DataType::INT64, {1}, {1});
    int64_t seedVal = 1234;
    int64_t offsetVal = 12;
    std::vector<float> dumpBuf(512, 7.0F);
    const std::unordered_map<int64_t, void*> variantPack
        = {{3, &seedVal}, {4, &offsetVal}, {5, dumpBuf.data()}};

    struct BadDumpCase
    {
        const char* name;
        std::vector<int64_t> dims;
        std::vector<int64_t> strides;
    };
    const std::vector<BadDumpCase> badCases = {
        {"negative stride", dims, {195, 65, -13, 1}},
        {"zero stride on non-unit axis", dims, {195, 65, 0, 1}},
        {"overlapping strides", dims, {64, 16, 4, 1}},
        {"mismatched rank strides", dims, {65, 13, 1}},
        {"mismatched dims", {2, 3, 5, 12}, {180, 60, 12, 1}},
    };
    for(const auto& c : badCases)
    {
        SCOPED_TRACE(c.name);
        const PhiloxDrawParams draw{
            seed, offset, 0.25F, makeTensor(5, DataType::FLOAT, c.dims, c.strides)};
        EXPECT_THROW(drawPhiloxKeepMask(q, k, draw, variantPack), std::invalid_argument);
    }

    const std::vector<std::pair<const char*, std::vector<int64_t>>> validStrides = {
        {"padded non-overlapping", {240, 80, 16, 1}},
        {"permuted non-overlapping", {195, 1, 39, 3}},
    };
    for(const auto& [name, strides] : validStrides)
    {
        SCOPED_TRACE(name);
        std::fill(dumpBuf.begin(), dumpBuf.end(), 7.0F);
        const PhiloxDrawParams draw{
            seed, offset, 0.25F, makeTensor(5, DataType::FLOAT, dims, strides)};
        const auto mask = drawPhiloxKeepMask(q, k, draw, variantPack);
        const hipdnn_data_sdk::utilities::ShallowTensor<float> strided(
            dumpBuf.data(), dims, strides);
        for(int64_t b = 0; b < shape.batch; ++b)
        {
            for(int64_t h = 0; h < shape.heads; ++h)
            {
                for(int64_t i = 0; i < shape.seqLenQ; ++i)
                {
                    for(int64_t j = 0; j < shape.seqLenKv; ++j)
                    {
                        EXPECT_EQ(strided.getHostValue(b, h, i, j), mask->getHostValue(b, h, i, j));
                    }
                }
            }
        }
    }
}

TEST(TestPhiloxDropoutMask, Int32SeedAndOffsetSignExtendToMatchInt64AndRejectFloat)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::Int32Value;
    using hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;
    const PhiloxMaskShape shape{2, 3, 5, 13};
    const std::vector<int64_t> dims = {shape.batch, shape.heads, shape.seqLenQ, shape.seqLenKv};
    const auto makeTensor = [](int64_t uid, DataType type, std::vector<int64_t> tensorDims) {
        TensorAttributesT attrs;
        attrs.uid = uid;
        attrs.data_type = type;
        attrs.dims = tensorDims;
        attrs.strides.assign(tensorDims.size(), 1);
        for(size_t i = tensorDims.size() - 1; i-- > 0;)
        {
            attrs.strides[i] = attrs.strides[i + 1] * tensorDims[i + 1];
        }
        return attrs;
    };
    const auto q = makeTensor(1, DataType::FLOAT, {shape.batch, shape.heads, shape.seqLenQ, 8});
    const auto k = makeTensor(2, DataType::FLOAT, {shape.batch, shape.heads, shape.seqLenKv, 8});
    const auto count
        = static_cast<size_t>(shape.batch * shape.heads * shape.seqLenQ * shape.seqLenKv);

    constexpr int32_t SEED32 = -3;
    constexpr int32_t OFFSET32 = -7;
    constexpr float P = 0.25F;
    std::vector<float> expected(count);
    fillPhiloxKeepMask(expected.data(),
                       static_cast<uint64_t>(static_cast<int64_t>(SEED32)),
                       static_cast<uint64_t>(static_cast<int64_t>(OFFSET32)),
                       P,
                       shape);

    int32_t seedVal = SEED32;
    int32_t offsetVal = OFFSET32;
    std::vector<float> hostDump(count, 7.0F);
    const PhiloxDrawParams hostDraw{makeTensor(3, DataType::INT32, {1}),
                                    makeTensor(4, DataType::INT32, {1}),
                                    P,
                                    makeTensor(5, DataType::FLOAT, dims)};
    const std::unordered_map<int64_t, void*> hostPack
        = {{3, &seedVal}, {4, &offsetVal}, {5, hostDump.data()}};
    const auto hostMask = drawPhiloxKeepMask(q, k, hostDraw, hostPack);
    EXPECT_EQ(hostDump, expected);
    EXPECT_EQ(
        std::vector<float>(hostMask->memory().hostData(), hostMask->memory().hostData() + count),
        expected);

    auto bakedSeed = makeTensor(3, DataType::INT32, {1});
    auto bakedOffset = makeTensor(4, DataType::INT32, {1});
    bakedSeed.value.Set(Int32Value(SEED32));
    bakedOffset.value.Set(Int32Value(OFFSET32));
    std::vector<float> bakedDump(count, 7.0F);
    const PhiloxDrawParams bakedDraw{
        bakedSeed, bakedOffset, P, makeTensor(5, DataType::FLOAT, dims)};
    const auto bakedMask = drawPhiloxKeepMask(q, k, bakedDraw, {{5, bakedDump.data()}});
    EXPECT_EQ(bakedDump, expected);
    EXPECT_EQ(
        std::vector<float>(bakedMask->memory().hostData(), bakedMask->memory().hostData() + count),
        expected);

    float badSeedVal = 1.0F;
    const PhiloxDrawParams badDraw{
        makeTensor(3, DataType::FLOAT, {1}), makeTensor(4, DataType::INT32, {1}), P, std::nullopt};
    EXPECT_THROW(drawPhiloxKeepMask(q, k, badDraw, {{3, &badSeedVal}, {4, &offsetVal}}),
                 std::invalid_argument);
}

} // namespace
