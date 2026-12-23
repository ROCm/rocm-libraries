// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>

#include "engines/kernel_ingestor_engine/packs/SdpaAdditiveBias.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/AdditiveBiasCases.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{
namespace
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace cases = additive_bias_cases;
using sdpa_graph::AdditiveBiasRefusal;

/// A bias tensor of @p dims and @p strides, as a graph would carry it.
class BiasTensor
{
public:
    BiasTensor(const std::vector<int64_t>& dims,
               const std::vector<int64_t>& strides,
               bool isVirtual = false,
               bool passByValue = false,
               ::flatbuffers::Optional<int64_t> ragged = ::flatbuffers::nullopt)
    {
        _builder.Finish(data_objects::CreateTensorAttributesDirect(_builder,
                                                                   /*uid=*/7,
                                                                   nullptr,
                                                                   data_objects::DataType::FLOAT,
                                                                   &strides,
                                                                   &dims,
                                                                   isVirtual,
                                                                   data_objects::TensorValue::NONE,
                                                                   0,
                                                                   passByValue,
                                                                   ragged));
    }

    const data_objects::TensorAttributes* get() const
    {
        return ::flatbuffers::GetRoot<data_objects::TensorAttributes>(_builder.GetBufferPointer());
    }

private:
    ::flatbuffers::FlatBufferBuilder _builder;
};

constexpr sdpa_graph::AdditiveBiasExtents PROBLEM{2, 4, 128, 128};

const std::vector<int64_t> FULL_DIMS{2, 4, 128, 128};
const std::vector<int64_t> FULL_STRIDES{65536, 16384, 128, 1};

} // namespace

/// Every case of the list shared with rocKE gets the same accept or refuse, and the same
/// launch strides, under each addressing: a drift of the one rule (the key axis, a broadcast
/// axis, the limit) fails the case that names it.
TEST(TestSdpaAdditiveBias, ReadsEveryCaseOfTheSharedListAsItsExpectation)
{
    const auto& table = cases::table();
    EXPECT_EQ(table.problem.batch, PROBLEM.batch);
    EXPECT_EQ(table.problem.numQueryHeads, PROBLEM.numQueryHeads);
    EXPECT_EQ(table.problem.seqLenQ, PROBLEM.seqLenQ);
    EXPECT_EQ(table.problem.seqLenKv, PROBLEM.seqLenKv);
    // A truncated or emptied list must not pass for a green run.
    ASSERT_GE(table.cases.size(), 20U);

    for(const auto& testCase : table.cases)
    {
        const BiasTensor bias(testCase.dims, testCase.strides);
        for(const auto addressing : cases::ALL_ADDRESSINGS)
        {
            SCOPED_TRACE(testCase.name + " [" + cases::addressingName(addressing) + "]");
            const auto& expected = testCase.at(addressing);
            const auto layout = sdpa_graph::readAdditiveBiasLayout(
                bias.get(), table.problem, cases::maxIndexFor(addressing));
            ASSERT_EQ(static_cast<int>(cases::kindOf(layout.refusal)),
                      static_cast<int>(expected.kind));
            if(expected.accepted())
            {
                const std::array<int64_t, 3> launched{
                    layout.strides[0], layout.strides[1], layout.strides[2]};
                EXPECT_EQ(launched, expected.strides);
            }
        }
    }
}

/// The boundary cases of the list sit on the limits as this build states them: the case
/// that reaches exactly the last admitted element is accepted, the next one is not. A limit
/// moved here, or a list that went stale against it, fails this rather than passing both.
TEST(TestSdpaAdditiveBias, TheListHasACaseOnEachSideOfEveryLimit)
{
    const auto& table = cases::table();
    // The largest element a packed bias with a batch stride s reaches:
    // (Skv - 1) + (Sq - 1) * 128 + (Hq - 1) * 16384 + (B - 1) * s.
    constexpr int64_t REST = (128 - 1) + (128 - 1) * 128 + (4 - 1) * 16384;
    static_assert(PROBLEM.batch == 2, "the batch stride is multiplied by B - 1 = 1");
    for(const auto addressing : cases::ALL_ADDRESSINGS)
    {
        SCOPED_TRACE(cases::addressingName(addressing));
        const int64_t lastFittingBatchStride = cases::maxIndexFor(addressing) - REST;
        const auto strideOf = [&](int64_t batchStride) -> const cases::Case* {
            for(const auto& testCase : table.cases)
            {
                if(testCase.dims == FULL_DIMS && testCase.strides[0] == batchStride
                   && testCase.strides[1] == 16384 && testCase.strides[2] == 128)
                {
                    return &testCase;
                }
            }
            return nullptr;
        };
        const auto* last = strideOf(lastFittingBatchStride);
        const auto* past = strideOf(lastFittingBatchStride + 1);
        ASSERT_NE(last, nullptr) << "no case reaches exactly " << cases::maxIndexFor(addressing);
        ASSERT_NE(past, nullptr) << "no case reaches one element past the limit";
        EXPECT_TRUE(last->at(addressing).accepted()) << last->name;
        EXPECT_EQ(static_cast<int>(past->at(addressing).kind), static_cast<int>(cases::Kind::LIMIT))
            << past->name;
    }
}

/// The byte limit is today's byte rule written in elements: the bias's byte extent,
/// (largest index + 1) * element size, fits an int32 exactly when the largest index is at
/// most the limit. An off-by-one between bytes and elements fails the pair around it.
TEST(TestSdpaAdditiveBias, TheByteOffsetLimitIsTheInt32ByteExtentRule)
{
    for(const int64_t elementBytes : {2, 4})
    {
        SCOPED_TRACE(elementBytes);
        const int64_t limit = sdpa_graph::maxBiasIndexForByteOffsets(elementBytes);
        for(const int64_t largest : {limit - 1, limit, limit + 1, limit + 2})
        {
            const bool bytesFit = (largest + 1) * elementBytes <= INT32_MAX;
            EXPECT_EQ(largest <= limit, bytesFit) << "largest index " << largest;
        }
    }
}

TEST(TestSdpaAdditiveBias, RefusesAnOperandThatIsNoGraphTensor)
{
    const auto expectOperand = [](const data_objects::TensorAttributes* tensor, const char* what) {
        const auto layout
            = sdpa_graph::readAdditiveBiasLayout(tensor, PROBLEM, sdpa_graph::MAX_BIAS_INDEX);
        EXPECT_EQ(layout.refusal, AdditiveBiasRefusal::OPERAND) << what;
    };
    expectOperand(nullptr, "no tensor");
    expectOperand(BiasTensor(FULL_DIMS, FULL_STRIDES, /*isVirtual=*/true).get(), "virtual");
    expectOperand(BiasTensor(FULL_DIMS, FULL_STRIDES, false, /*passByValue=*/true).get(),
                  "pass-by-value");
    expectOperand(BiasTensor(FULL_DIMS, FULL_STRIDES, false, false, /*ragged=*/9).get(), "ragged");
    expectOperand(BiasTensor({4, 128, 128}, {16384, 128, 1}).get(), "rank 3");
    expectOperand(BiasTensor({2, 4, 0, 128}, {65536, 16384, 128, 1}).get(), "an empty extent");
}

/// A single key is never stepped along, so its stride is whatever the tensor writes.
TEST(TestSdpaAdditiveBias, ASingleKeyNeedsNoUnitKeyStride)
{
    constexpr sdpa_graph::AdditiveBiasExtents SINGLE_KEY{2, 4, 128, 1};
    const BiasTensor bias({2, 4, 128, 1}, {1024, 256, 2, 2});
    const auto layout
        = sdpa_graph::readAdditiveBiasLayout(bias.get(), SINGLE_KEY, sdpa_graph::MAX_BIAS_INDEX);
    ASSERT_TRUE(layout.accepted());
    EXPECT_EQ(layout.strides, (std::array<int32_t, 3>{1024, 256, 2}));
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
