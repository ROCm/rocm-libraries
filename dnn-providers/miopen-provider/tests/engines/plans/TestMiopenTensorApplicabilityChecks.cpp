// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenTensorApplicabilityChecks.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

using namespace miopen_plugin::tensor_applicability;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::TensorValue;

namespace
{

struct TensorSpec
{
    explicit TensorSpec(int64_t tensorUid)
        : uid(tensorUid)
    {
    }

    TensorSpec ofType(DataType type) const
    {
        auto copy = *this;
        copy.dataType = type;
        return copy;
    }
    TensorSpec aligned(int64_t bytes) const
    {
        auto copy = *this;
        copy.alignment = bytes;
        return copy;
    }
    TensorSpec asVirtual() const
    {
        auto copy = *this;
        copy.isVirtual = true;
        return copy;
    }
    TensorSpec asRuntimePassByValue() const
    {
        auto copy = *this;
        copy.isRuntimePassByValue = true;
        return copy;
    }
    TensorSpec asConstant() const
    {
        auto copy = *this;
        copy.isConstant = true;
        return copy;
    }
    TensorSpec ragged(int64_t offsetUid) const
    {
        auto copy = *this;
        copy.isRagged = true;
        copy.raggedOffsetUid = offsetUid;
        return copy;
    }

    int64_t uid;
    DataType dataType = DataType::FLOAT;
    int64_t alignment = 16;
    bool isVirtual = false;
    bool isRuntimePassByValue = false;
    bool isConstant = false;
    bool isRagged = false;
    int64_t raggedOffsetUid = 0;
};

// Owns the serialized tensors a TensorMap points into.
class TensorMapBuilder
{
public:
    TensorMapBuilder& add(const TensorSpec& spec)
    {
        auto builder = std::make_unique<flatbuffers::FlatBufferBuilder>();

        TensorValue valueType = TensorValue::NONE;
        flatbuffers::Offset<void> valueOffset = 0;
        if(spec.isConstant)
        {
            valueType = TensorValue::Float32Value;
            valueOffset
                = builder->CreateStruct(hipdnn_flatbuffers_sdk::data_objects::Float32Value(1.0f))
                      .Union();
        }

        flatbuffers::Optional<int64_t> raggedUid = flatbuffers::nullopt;
        if(spec.isRagged)
        {
            raggedUid = spec.raggedOffsetUid;
        }

        builder->Finish(
            hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributes(*builder,
                                                                         spec.uid,
                                                                         0,
                                                                         spec.dataType,
                                                                         0,
                                                                         0,
                                                                         spec.isVirtual,
                                                                         valueType,
                                                                         valueOffset,
                                                                         spec.isRuntimePassByValue,
                                                                         raggedUid,
                                                                         spec.alignment));

        _map[spec.uid]
            = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>(
                builder->GetBufferPointer());
        _buffers.push_back(std::move(builder));
        return *this;
    }

    TensorMapBuilder& addNull(int64_t uid)
    {
        _map[uid] = nullptr;
        return *this;
    }

    const TensorMap& map() const
    {
        return _map;
    }

private:
    std::vector<std::unique_ptr<flatbuffers::FlatBufferBuilder>> _buffers;
    TensorMap _map;
};

TensorMapBuilder singleTensor(int64_t alignment, DataType dataType = DataType::FLOAT)
{
    TensorMapBuilder builder;
    builder.add(TensorSpec(1).ofType(dataType).aligned(alignment));
    return builder;
}

// Calls `call` and expects a HipdnnPluginException with `status` whose message holds `text`.
template <typename Call>
void expectPluginException(Call&& call, hipdnnPluginStatus_t status, const std::string& text)
{
    try
    {
        call();
        ADD_FAILURE() << "Expected HipdnnPluginException containing: " << text;
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), status);
        EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
    }
}

void expectAlignmentDeclined(int64_t alignment, int64_t minAlignment, DataType dataType)
{
    const auto builder = singleTensor(alignment, dataType);
    expectPluginException([&]() { validateTensorAlignments(builder.map(), minAlignment); },
                          HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                          "byte alignment " + std::to_string(alignment));
}

void expectAlignmentAccepted(int64_t alignment, int64_t minAlignment, DataType dataType)
{
    const auto builder = singleTensor(alignment, dataType);
    EXPECT_NO_THROW(validateTensorAlignments(builder.map(), minAlignment))
        << "alignment " << alignment << ", minAlignment " << minAlignment;
}

} // namespace

TEST(TestMiopenTensorApplicabilityChecks, ElementByteSizeForSupportedTypes)
{
    EXPECT_EQ(elementByteSize(DataType::UINT8), 1);
    EXPECT_EQ(elementByteSize(DataType::INT8), 1);
    EXPECT_EQ(elementByteSize(DataType::FP8_E4M3), 1);
    EXPECT_EQ(elementByteSize(DataType::FP8_E5M2), 1);
    EXPECT_EQ(elementByteSize(DataType::BOOLEAN), 1);
    EXPECT_EQ(elementByteSize(DataType::FP8_E4M3_FNUZ), 1);
    EXPECT_EQ(elementByteSize(DataType::FP8_E5M2_FNUZ), 1);
    EXPECT_EQ(elementByteSize(DataType::HALF), 2);
    EXPECT_EQ(elementByteSize(DataType::BFLOAT16), 2);
    EXPECT_EQ(elementByteSize(DataType::FLOAT), 4);
    EXPECT_EQ(elementByteSize(DataType::INT32), 4);
    EXPECT_EQ(elementByteSize(DataType::DOUBLE), 8);
    EXPECT_EQ(elementByteSize(DataType::INT64), 8);
}

TEST(TestMiopenTensorApplicabilityChecks, ElementByteSizeRejectsUnsupportedAndSubByteTypes)
{
    EXPECT_FALSE(elementByteSize(DataType::UNSET).has_value());
    EXPECT_FALSE(elementByteSize(DataType::FP8_E8M0).has_value());
    EXPECT_FALSE(elementByteSize(DataType::FP4_E2M1).has_value());
    EXPECT_FALSE(elementByteSize(DataType::FP6_E2M3).has_value());
    EXPECT_FALSE(elementByteSize(DataType::FP6_E3M2).has_value());
    EXPECT_FALSE(elementByteSize(DataType::INT4).has_value());
    EXPECT_FALSE(elementByteSize(static_cast<DataType>(100)).has_value());
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateNoRaggedTensorsAcceptsEmptyAndDenseMaps)
{
    EXPECT_NO_THROW(validateNoRaggedTensors(TensorMap{}));

    TensorMapBuilder builder;
    builder.add(TensorSpec(1)).add(TensorSpec(2).asVirtual()).add(TensorSpec(3).asConstant());
    EXPECT_NO_THROW(validateNoRaggedTensors(builder.map()));
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateNoRaggedTensorsDeclinesRaggedTensorAndLogsUid)
{
    // An entry no node references, a virtual tensor and a pass-by-value tensor are all declined.
    const std::array<TensorSpec, 3> raggedSpecs = {TensorSpec(42).ragged(7),
                                                   TensorSpec(43).asVirtual().ragged(7),
                                                   TensorSpec(44).asRuntimePassByValue().ragged(7)};

    for(const auto& spec : raggedSpecs)
    {
        TensorMapBuilder builder;
        builder.add(TensorSpec(1)).add(spec);
        expectPluginException([&]() { validateNoRaggedTensors(builder.map()); },
                              HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                              "tensor uid(s): " + std::to_string(spec.uid) + ")");
    }

    TensorMapBuilder several;
    several.add(TensorSpec(9).ragged(1)).add(TensorSpec(3).ragged(1)).add(TensorSpec(5));
    expectPluginException([&]() { validateNoRaggedTensors(several.map()); },
                          HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                          "tensor uid(s): 3, 9)");
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateNoRaggedTensorsDeclinesNullTensorEntry)
{
    TensorMapBuilder builder;
    builder.add(TensorSpec(1)).addNull(8).addNull(4);
    expectPluginException([&]() { validateNoRaggedTensors(builder.map()); },
                          HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                          "Tensor uid 4 is null");
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsRejectsNonPositiveMinAlignment)
{
    const auto builder = singleTensor(16);
    for(const int64_t minAlignment : {int64_t{0}, int64_t{-1}})
    {
        expectPluginException([&]() { validateTensorAlignments(builder.map(), minAlignment); },
                              HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                              "Minimum tensor alignment must be positive");
    }
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsDeclinesNullTensorEntry)
{
    TensorMapBuilder builder;
    builder.add(TensorSpec(1)).addNull(6).addNull(2);
    expectPluginException([&]() { validateTensorAlignments(builder.map(), 16); },
                          HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                          "Tensor uid 2 is null");
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsAcceptsFloorAndMultiples)
{
    for(const int64_t alignment : {16, 32})
    {
        expectAlignmentAccepted(alignment, 16, DataType::FLOAT);
        expectAlignmentAccepted(alignment, 16, DataType::HALF);
    }
    for(const int64_t alignment : {4, 8, 16})
    {
        expectAlignmentAccepted(alignment, 4, DataType::FLOAT);
        expectAlignmentAccepted(alignment, 4, DataType::HALF);
    }
    for(const int64_t alignment : {4, 8})
    {
        expectAlignmentAccepted(alignment, 1, DataType::FLOAT);
    }
    for(const int64_t alignment : {2, 4})
    {
        expectAlignmentAccepted(alignment, 1, DataType::HALF);
        expectAlignmentAccepted(alignment, 1, DataType::BFLOAT16);
    }
    for(const int64_t alignment : {1, 2})
    {
        expectAlignmentAccepted(alignment, 1, DataType::INT8);
    }
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsDeclinesBelowFloor)
{
    for(const int64_t alignment : {8, 4, 2, 1})
    {
        expectAlignmentDeclined(alignment, 16, DataType::FLOAT);
    }
    for(const int64_t alignment : {2, 1})
    {
        expectAlignmentDeclined(alignment, 4, DataType::FLOAT);
        expectAlignmentDeclined(alignment, 4, DataType::HALF);
    }
    for(const int64_t alignment : {2, 1})
    {
        expectAlignmentDeclined(alignment, 1, DataType::FLOAT);
    }
    expectAlignmentDeclined(1, 1, DataType::HALF);
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsDeclinesNonMultiple)
{
    for(const int64_t alignment : {24, 17})
    {
        expectAlignmentDeclined(alignment, 16, DataType::FLOAT);
    }
    for(const int64_t alignment : {6, 5})
    {
        expectAlignmentDeclined(alignment, 4, DataType::FLOAT);
    }
    expectAlignmentDeclined(6, 1, DataType::FLOAT);
    expectAlignmentDeclined(3, 1, DataType::HALF);
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsDeclinesZeroAndNegative)
{
    for(const int64_t minAlignment : {16, 4, 1})
    {
        for(const int64_t alignment : {0, -4})
        {
            expectAlignmentDeclined(alignment, minAlignment, DataType::FLOAT);
        }
    }
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsExemptsVirtualAndPassByValue)
{
    for(const int64_t minAlignment : {16, 4, 1})
    {
        for(const int64_t alignment : {1, 0})
        {
            TensorMapBuilder builder;
            builder.add(TensorSpec(1).aligned(alignment).asVirtual())
                .add(TensorSpec(2).aligned(alignment).asRuntimePassByValue())
                .add(TensorSpec(3).aligned(alignment).asConstant());
            EXPECT_NO_THROW(validateTensorAlignments(builder.map(), minAlignment))
                << "alignment " << alignment << ", minAlignment " << minAlignment;
        }
    }
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsDeclinesUnsupportedDataType)
{
    for(const auto dataType : {DataType::FP4_E2M1, DataType::UNSET})
    {
        const auto builder = singleTensor(16, dataType);
        expectPluginException([&]() { validateTensorAlignments(builder.map(), 1); },
                              HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                              "unsupported data type");
    }
}

TEST(TestMiopenTensorApplicabilityChecks, ValidateTensorAlignmentsReportsSmallestFailingUid)
{
    TensorMapBuilder builder;
    builder.add(TensorSpec(30).aligned(2))
        .add(TensorSpec(10).aligned(4))
        .add(TensorSpec(20).aligned(8));
    expectPluginException([&]() { validateTensorAlignments(builder.map(), 16); },
                          HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                          "Tensor uid 10 byte alignment 4");
}

TEST(TestMiopenTensorApplicabilityChecks,
     IsGraphRaggedAndAlignmentSupportedLogsUidActualAndRequired)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
    namespace utils = hipdnn_test_sdk::utilities;

    const auto valid = utils::createValidBatchnormInferenceGraph();
    const GraphWrapper validGraph(valid.GetBufferPointer(), valid.GetSize());
    ASSERT_TRUE(validGraph.isValid());
    EXPECT_TRUE(isGraphRaggedAndAlignmentSupported(validGraph, 16, "Test prefix: "));

    const auto misaligned
        = utils::makeGraphWithTensorAlignment(utils::createValidBatchnormInferenceGraph(), 8);
    const GraphWrapper misalignedGraph(misaligned.GetBufferPointer(), misaligned.GetSize());
    ASSERT_TRUE(misalignedGraph.isValid());
    std::optional<int64_t> misalignedUid;
    for(const auto& [uid, tensor] : misalignedGraph.getTensorMap())
    {
        if(tensor->alignment() == 8)
        {
            misalignedUid = uid;
        }
    }
    ASSERT_TRUE(misalignedUid.has_value());
    EXPECT_FALSE(isGraphRaggedAndAlignmentSupported(misalignedGraph, 16, "Alignment prefix: "));
    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO,
        "Alignment prefix: Tensor uid " + std::to_string(*misalignedUid)
            + " byte alignment 8 is not a positive multiple of the required 16 bytes"))
        << recorder.getRecordedLogsAsString();

    const auto ragged
        = utils::makeGraphWithRaggedTensor(utils::createValidBatchnormInferenceGraph());
    const GraphWrapper raggedGraph(ragged.GetBufferPointer(), ragged.GetSize());
    ASSERT_TRUE(raggedGraph.isValid());
    std::optional<int64_t> raggedUid;
    for(const auto& [uid, tensor] : raggedGraph.getTensorMap())
    {
        if(tensor->ragged_offset_tensor_uid().has_value())
        {
            raggedUid = uid;
        }
    }
    ASSERT_TRUE(raggedUid.has_value());
    EXPECT_FALSE(isGraphRaggedAndAlignmentSupported(raggedGraph, 16, "Ragged prefix: "));
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                  "Ragged prefix: Ragged tensors are not supported (tensor uid(s): "
                                      + std::to_string(*raggedUid) + ")"))
        << recorder.getRecordedLogsAsString();
}
