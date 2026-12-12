// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "DescriptorTestUtils.hpp"
#include "HipdnnException.hpp"
#include "TestMacros.hpp"
#include "descriptors/EngineConfigDescriptor.hpp"
#include "descriptors/ExecutionPlanDescriptor.hpp"
#include "descriptors/ScopedDescriptor.hpp"
#include "hipdnn_backend.h"
#include "mocks/MockDescriptor.hpp"
#include "mocks/MockEnginePluginResourceManager.hpp"
#include "mocks/MockHandle.hpp"

#include <flatbuffers/flatbuffer_builder.h>
#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/execution_plan_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using namespace hipdnn_backend;
using namespace plugin;
using namespace hipdnn_backend::test_utilities;
using namespace ::testing;

using ::testing::Return;

class TestExecutionPlanDescriptor : public ::testing::Test
{
public:
    std::shared_ptr<ExecutionPlanDescriptor> getExecutionPlanDescriptor() const
    {
        return _planWrapper->asDescriptor<ExecutionPlanDescriptor>();
    }

    std::shared_ptr<MockGraphDescriptor> getMockGraph() const
    {
        return MockDescriptorUtility::asDescriptorUnsafe<MockGraphDescriptor>(
            _mockGraphWrapper.get());
    }

    std::shared_ptr<MockEngineDescriptor> getMockEngine() const
    {
        return MockDescriptorUtility::asDescriptorUnsafe<MockEngineDescriptor>(
            _mockEngineWrapper.get());
    }

    std::shared_ptr<MockEngineConfigDescriptor> getMockEngineConfig() const
    {
        return MockDescriptorUtility::asDescriptorUnsafe<MockEngineConfigDescriptor>(
            _mockEngineConfigWrapper.get());
    }

    std::shared_ptr<MockEngineConfigDescriptor> getMockEngineConfigBadType() const
    {
        return MockDescriptorUtility::asDescriptorUnsafe<MockEngineConfigDescriptor>(
            _mockEngineConfigBadTypeWrapper.get());
    }

    static hipdnnEnginePluginExecutionContext_t getExecutionContext()
    {
        return reinterpret_cast<hipdnnEnginePluginExecutionContext_t>(0xFFFFFFFF);
    }

    void setHandle()
    {
        EXPECT_CALL(*_mockEnginePluginResourceManager, createExecutionContext(_, _, _))
            .WillOnce(Return(getExecutionContext()));
        EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));
        EXPECT_CALL(*_mockEnginePluginResourceManager, getWorkspaceSize(_, _))
            .WillOnce(Return(1024));

        EXPECT_CALL(*_mockHandle, getPluginResourceManager())
            .WillOnce(Return(_mockEnginePluginResourceManager));
        getExecutionPlanDescriptor()->setAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_HANDLE, HIPDNN_TYPE_HANDLE, 1, &_mockHandle);
    }

    void setEngineConfig(bool isOverrideShapeEnabled = false)
    {
        EXPECT_CALL(*getMockGraph(), getHandle()).WillRepeatedly(Return(_mockHandle.get()));
        EXPECT_CALL(*getMockGraph(), getSerializedGraph()).WillRepeatedly(Invoke([this]() {
            return hipdnnPluginConstData_t{_serializedGraph.data(), _serializedGraph.size()};
        }));
        EXPECT_CALL(*getMockGraph(), isOverrideShapeEnabled())
            .WillRepeatedly(Return(isOverrideShapeEnabled));
        EXPECT_CALL(*getMockEngine(), getEngineId()).WillOnce(Return(ENGINE_ID));
        EXPECT_CALL(*getMockEngine(), getGraph()).WillOnce(Return(getMockGraph()));

        EXPECT_CALL(*getMockEngineConfig(), isFinalized()).WillOnce(Return(true));
        EXPECT_CALL(*getMockEngineConfig(), getEngine()).WillOnce(Return(getMockEngine()));
        EXPECT_CALL(*getMockEngineConfig(), getSerializedEngineConfig()).WillOnce(Invoke([]() {
            return hipdnnPluginConstData_t{nullptr, 0};
        }));

        getExecutionPlanDescriptor()->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                   HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                   1,
                                                   &_mockEngineConfigWrapper);
    }

    void makeExecutionPlanFinalized(bool isOverrideShapeEnabled = false)
    {
        setHandle();
        setEngineConfig(isOverrideShapeEnabled);
        ASSERT_NO_THROW(getExecutionPlanDescriptor()->finalize());
    }

    // Default version must match the current PLAN_SERIALIZATION_VERSION so that
    // plans built here are "supported" and reach the field-level validation.
    flatbuffers::DetachedBuffer makeSerializedPlan(uint32_t version = 2,
                                                   int64_t workspaceSize = 1024,
                                                   bool includeTensorUids = true,
                                                   bool includePluginPayload = true,
                                                   bool emptyTensorUids = false,
                                                   bool emptyPluginPayload = false,
                                                   bool isOverrideShapeEnabled = false,
                                                   bool includeTensorAlignments = true,
                                                   bool mismatchTensorAlignments = false) const
    {
        flatbuffers::FlatBufferBuilder builder;
        flatbuffers::Offset<flatbuffers::Vector<int64_t>> tensorUids;
        flatbuffers::Offset<flatbuffers::Vector<uint8_t>> pluginPayload;
        flatbuffers::Offset<flatbuffers::Vector<int64_t>> tensorAlignments;

        if(includeTensorUids)
        {
            tensorUids = emptyTensorUids ? builder.CreateVector(std::vector<int64_t>{})
                                         : builder.CreateVector(_tensorUids);
        }
        if(includePluginPayload)
        {
            const auto pluginPayloadBytes
                = emptyPluginPayload ? std::vector<uint8_t>{} : std::vector<uint8_t>{4, 5, 6};
            pluginPayload = builder.CreateVector(pluginPayloadBytes);
        }
        if(includeTensorAlignments)
        {
            // A deliberately short vector exercises the size-mismatch guard.
            const auto alignments
                = mismatchTensorAlignments ? std::vector<int64_t>{16} : _tensorAlignments;
            tensorAlignments = builder.CreateVector(alignments);
        }

        const auto plan = hipdnn_flatbuffers_sdk::data_objects::CreateSerializedExecutionPlan(
            builder,
            version,
            ENGINE_ID,
            workspaceSize,
            tensorUids,
            pluginPayload,
            isOverrideShapeEnabled,
            tensorAlignments);
        builder.Finish(plan);
        return builder.Release();
    }

protected:
    static constexpr int64_t ENGINE_ID = 0;

    std::unique_ptr<HipdnnBackendDescriptor> _planWrapper = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _mockGraphWrapper = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _mockEngineWrapper = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _mockEngineConfigWrapper = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _mockEngineConfigBadTypeWrapper = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _mockWrongTypeWrapper = nullptr;
    std::unique_ptr<MockHandle> _mockHandle = nullptr;
    std::shared_ptr<MockEnginePluginResourceManager> _mockEnginePluginResourceManager = nullptr;
    flatbuffers::DetachedBuffer _serializedGraph;
    std::vector<int64_t> _tensorUids{11, 22, 33};
    // Parallel to _tensorUids: alignment[i] is the required byte alignment of
    // tensor_uids[i]. Deliberately non-default (not all 16) so tests prove the
    // values are carried through, not just defaulted.
    std::vector<int64_t> _tensorAlignments{16, 64, 256};

    void SetUp() override
    {
        flatbuffers::FlatBufferBuilder builder;
        hipdnn_flatbuffers_sdk::data_objects::GraphT graph;
        for(size_t i = 0; i < _tensorUids.size(); ++i)
        {
            auto tensor
                = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>();
            tensor->uid = _tensorUids[i];
            tensor->alignment = _tensorAlignments[i];
            graph.tensors.push_back(std::move(tensor));
        }
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::Graph::Pack(builder, &graph));
        _serializedGraph = builder.Release();

        _planWrapper = createDescriptor<ExecutionPlanDescriptor>();
        _mockGraphWrapper = createDescriptor<MockGraphDescriptor>();
        _mockEngineWrapper = createDescriptor<MockEngineDescriptor>();
        _mockEngineConfigWrapper = createDescriptor<MockEngineConfigDescriptor>();
        _mockEngineConfigBadTypeWrapper = createDescriptor<MockEngineConfigDescriptor>();
        _mockWrongTypeWrapper = createDescriptor<MockEngineDescriptor>();
        _mockHandle = std::make_unique<MockHandle>();
        _mockEnginePluginResourceManager = std::make_shared<MockEnginePluginResourceManager>();
    }

    void TearDown() override {}
};

TEST_F(TestExecutionPlanDescriptor, CreateExecutionPlanDescriptor)
{
    const auto plan = getExecutionPlanDescriptor();
    ASSERT_NE(plan, nullptr);
    ASSERT_FALSE(plan->isFinalized());
    ASSERT_EQ(plan->getType(), HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
}

TEST_F(TestExecutionPlanDescriptor, SetAttrWhenNotFinalized)
{
    const auto plan = getExecutionPlanDescriptor();
    uint64_t dummyWorkspaceSize = 0;

    ASSERT_THROW_HIPDNN_STATUS(
        plan->setAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, HIPDNN_TYPE_INT64, 1, &dummyWorkspaceSize),
        HIPDNN_STATUS_NOT_SUPPORTED);

    makeExecutionPlanFinalized();

    ASSERT_THROW_HIPDNN_STATUS(
        plan->setAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, HIPDNN_TYPE_INT64, 1, &dummyWorkspaceSize),
        HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestExecutionPlanDescriptor, SetHandle)
{
    const auto plan = getExecutionPlanDescriptor();
    hipdnnHandle_t handle = nullptr;

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_HANDLE,
                                                  HIPDNN_TYPE_INT64,
                                                  1,
                                                  static_cast<const void*>(&handle)),
                               HIPDNN_STATUS_BAD_PARAM);

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_HANDLE,
                                                  HIPDNN_TYPE_HANDLE,
                                                  2,
                                                  static_cast<const void*>(&handle)),
                               HIPDNN_STATUS_BAD_PARAM);

    ASSERT_THROW_HIPDNN_STATUS(
        plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_HANDLE, HIPDNN_TYPE_HANDLE, 1, nullptr),
        HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_HANDLE,
                                                  HIPDNN_TYPE_HANDLE,
                                                  1,
                                                  static_cast<const void*>(&handle)),
                               HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    handle = reinterpret_cast<hipdnnHandle_t>(0x12345678);
    plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_HANDLE,
                       HIPDNN_TYPE_HANDLE,
                       1,
                       static_cast<const void*>(&handle));
}

TEST_F(TestExecutionPlanDescriptor, SetEngineConfig)
{
    const auto plan = getExecutionPlanDescriptor();
    const auto mockEngineConfig = getMockEngineConfig();

    EXPECT_CALL(*getMockEngineConfigBadType(), isFinalized()).Times(1);
    EXPECT_CALL(*mockEngineConfig, isFinalized()).WillOnce(Return(false)).WillOnce(Return(true));

    // isFinalized()->false
    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  1,
                                                  &_mockEngineConfigWrapper),
                               HIPDNN_STATUS_BAD_PARAM_NOT_FINALIZED);

    // isFinalized()->true
    plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                       1,
                       &_mockEngineConfigWrapper);

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_HANDLE,
                                                  1,
                                                  &_mockEngineConfigWrapper),
                               HIPDNN_STATUS_BAD_PARAM);

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  2,
                                                  &_mockEngineConfigWrapper),
                               HIPDNN_STATUS_BAD_PARAM);

    ASSERT_THROW_HIPDNN_STATUS(
        plan->setAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, nullptr),
        HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    hipdnnBackendDescriptor_t engineConfig = nullptr;
    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  1,
                                                  &engineConfig),
                               HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  1,
                                                  &_mockEngineConfigBadTypeWrapper),
                               HIPDNN_STATUS_BAD_PARAM_NOT_FINALIZED);

    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  1,
                                                  &_mockWrongTypeWrapper),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, Finalize)
{
    const auto plan = getExecutionPlanDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(plan->finalize(), HIPDNN_STATUS_BAD_PARAM);

    setHandle();
    setEngineConfig();

    ASSERT_NO_THROW(plan->finalize());

    ASSERT_THROW(plan->finalize(), hipdnn_backend::HipdnnException);
}

TEST_F(TestExecutionPlanDescriptor, GetAttrWhenNotFinalized)
{
    const auto plan = getExecutionPlanDescriptor();
    uint64_t dummyWorkspaceSize = 0;

    ASSERT_THROW_HIPDNN_STATUS(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                                  HIPDNN_TYPE_INT64,
                                                  1,
                                                  nullptr,
                                                  &dummyWorkspaceSize),
                               HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestExecutionPlanDescriptor, GetWorkspaceSize)
{
    const auto plan = getExecutionPlanDescriptor();
    const auto mockEngineConfig = getMockEngineConfig();
    int64_t workspaceSize = 0;

    makeExecutionPlanFinalized();
    plan->getAttribute(
        HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, HIPDNN_TYPE_INT64, 1, nullptr, &workspaceSize);
    ASSERT_EQ(workspaceSize, 1024);
}

TEST_F(TestExecutionPlanDescriptor, GetEngineGlobalIndexExtReturnsEngineId)
{
    const auto plan = getExecutionPlanDescriptor();
    int64_t engineGlobalIndex = 0;
    int64_t count = 0;

    makeExecutionPlanFinalized();
    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_GLOBAL_INDEX_EXT,
                                       HIPDNN_TYPE_INT64,
                                       1,
                                       &count,
                                       &engineGlobalIndex));
    ASSERT_EQ(count, 1);
    ASSERT_EQ(engineGlobalIndex, ENGINE_ID);
}

TEST_F(TestExecutionPlanDescriptor, GetTensorUids)
{
    const auto plan = getExecutionPlanDescriptor();

    makeExecutionPlanFinalized();

    int64_t count = 0;
    ASSERT_NO_THROW(plan->getAttribute(
        HIPDNN_ATTR_EXECUTION_PLAN_TENSOR_UIDS_EXT, HIPDNN_TYPE_INT64, 0, &count, nullptr));
    ASSERT_EQ(count, static_cast<int64_t>(_tensorUids.size()));

    std::vector<int64_t> tensorUids(static_cast<size_t>(count));
    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_TENSOR_UIDS_EXT,
                                       HIPDNN_TYPE_INT64,
                                       count,
                                       &count,
                                       tensorUids.data()));
    ASSERT_EQ(tensorUids, _tensorUids);
    ASSERT_EQ(plan->getTensorUids(), _tensorUids);
}

TEST_F(TestExecutionPlanDescriptor, FinalizeCollectsTensorAlignments)
{
    const auto plan = getExecutionPlanDescriptor();

    ASSERT_THROW_HIPDNN_STATUS(plan->getTensorAlignments(), HIPDNN_STATUS_INTERNAL_ERROR);

    makeExecutionPlanFinalized();

    // Alignments are collected from the serialized graph, parallel to the uids.
    ASSERT_EQ(plan->getTensorAlignments(), _tensorAlignments);
    ASSERT_EQ(plan->getTensorAlignments().size(), plan->getTensorUids().size());
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsInvalidFlatBuffer)
{
    const auto plan = getExecutionPlanDescriptor();
    std::array<uint8_t, 8> invalidPlan{0, 1, 2, 3, 4, 5, 6, 7};

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            invalidPlan.data(),
                                                            invalidPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsUnsupportedVersion)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(99);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsMissingTensorUids)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2, 1024, false);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsEmptyTensorUids)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2, 1024, true, true, true);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsMissingPluginPayload)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2, 1024, true, false);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsEmptyPluginPayload)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2, 1024, true, true, false, true);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsNegativeWorkspaceSize)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2, -1);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsMissingTensorAlignments)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2,
                                             1024,
                                             /*includeTensorUids=*/true,
                                             /*includePluginPayload=*/true,
                                             /*emptyTensorUids=*/false,
                                             /*emptyPluginPayload=*/false,
                                             /*isOverrideShapeEnabled=*/false,
                                             /*includeTensorAlignments=*/false);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRejectsMismatchedTensorAlignments)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(2,
                                             1024,
                                             /*includeTensorUids=*/true,
                                             /*includePluginPayload=*/true,
                                             /*emptyTensorUids=*/false,
                                             /*emptyPluginPayload=*/false,
                                             /*isOverrideShapeEnabled=*/false,
                                             /*includeTensorAlignments=*/true,
                                             /*mismatchTensorAlignments=*/true);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, DeserializeRestoresSerializedExecutionPlan)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan();

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce([](int64_t, const hipdnnPluginConstData_t* serializedContext) {
            EXPECT_EQ(serializedContext->size, 3);
            return getExecutionContext();
        });
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));

    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    ASSERT_TRUE(plan->isFinalized());
    ASSERT_EQ(plan->getTensorUids(), _tensorUids);
    ASSERT_EQ(plan->getTensorAlignments(), _tensorAlignments);
    ASSERT_FALSE(plan->isOverrideShapeEnabled());
    ASSERT_EQ(plan->getExecutionContext(), getExecutionContext());

    int64_t workspaceSize = 0;
    ASSERT_NO_THROW(plan->getAttribute(
        HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, HIPDNN_TYPE_INT64, 1, nullptr, &workspaceSize));
    ASSERT_EQ(workspaceSize, 1024);
}

TEST_F(TestExecutionPlanDescriptor, GetEngineGlobalIndexExtReturnsDeserializedEngineId)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan();

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce([](int64_t, const hipdnnPluginConstData_t*) { return getExecutionContext(); });
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));

    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    int64_t engineGlobalIndex = 0;
    int64_t count = 0;
    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_GLOBAL_INDEX_EXT,
                                       HIPDNN_TYPE_INT64,
                                       1,
                                       &count,
                                       &engineGlobalIndex));
    ASSERT_EQ(count, 1);
    ASSERT_EQ(engineGlobalIndex, ENGINE_ID);
}

TEST_F(TestExecutionPlanDescriptor, GetIsOverrideShapeEnabledExtReturnsDeserializedFlagFalse)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(1, 1024, true, true, false, false, false);

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce([](int64_t, const hipdnnPluginConstData_t*) { return getExecutionContext(); });
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));

    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    bool isOverrideShapeEnabled = true;
    int64_t count = 0;
    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                       HIPDNN_TYPE_BOOLEAN,
                                       1,
                                       &count,
                                       &isOverrideShapeEnabled));
    ASSERT_EQ(count, 1);
    ASSERT_FALSE(isOverrideShapeEnabled);
}

TEST_F(TestExecutionPlanDescriptor, GetIsOverrideShapeEnabledExtReturnsDeserializedFlagTrue)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(1, 1024, true, true, false, false, true);

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce([](int64_t, const hipdnnPluginConstData_t*) { return getExecutionContext(); });
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));

    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    bool isOverrideShapeEnabled = false;
    int64_t count = 0;
    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                       HIPDNN_TYPE_BOOLEAN,
                                       1,
                                       &count,
                                       &isOverrideShapeEnabled));
    ASSERT_EQ(count, 1);
    ASSERT_TRUE(isOverrideShapeEnabled);
}

TEST_F(TestExecutionPlanDescriptor, SerializeRejectsUnfinalizedPlan)
{
    const auto plan = getExecutionPlanDescriptor();
    size_t planByteSize = 0;

    ASSERT_THROW_HIPDNN_STATUS(plan->serializeBackendPlan(0, &planByteSize, nullptr),
                               HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestExecutionPlanDescriptor, SerializeRejectsNullSizePointer)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();

    ASSERT_THROW_HIPDNN_STATUS(plan->serializeBackendPlan(0, nullptr, nullptr),
                               HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestExecutionPlanDescriptor, LoadedPlanSerializesToItsOriginalBytesWithoutCallingPlugin)
{
    const auto plan = getExecutionPlanDescriptor();
    // A non-default override-shape flag and distinct payload make a rebuilt envelope differ from
    // the loaded one.
    auto serializedPlan
        = makeSerializedPlan(2, 1024, true, true, false, false, /*isOverrideShapeEnabled=*/true);
    const std::vector<uint8_t> loadedBytes(serializedPlan.data(),
                                           serializedPlan.data() + serializedPlan.size());

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce(Return(getExecutionContext()));
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));
    EXPECT_CALL(*_mockEnginePluginResourceManager, serializeExecutionContext(_, _, _)).Times(0);
    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    size_t planByteSize = 0;
    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &planByteSize, nullptr));
    ASSERT_EQ(planByteSize, loadedBytes.size());

    std::vector<uint8_t> serializedOutput(planByteSize);
    ASSERT_NO_THROW(
        plan->serializeBackendPlan(planByteSize, &planByteSize, serializedOutput.data()));
    EXPECT_EQ(serializedOutput, loadedBytes);

    // A second save returns the same bytes.
    std::vector<uint8_t> secondOutput(planByteSize);
    ASSERT_NO_THROW(plan->serializeBackendPlan(planByteSize, &planByteSize, secondOutput.data()));
    EXPECT_EQ(secondOutput, loadedBytes);
}

TEST_F(TestExecutionPlanDescriptor, LoadedVersionOnePlanReSavesIdenticalBytesThatLoadAgain)
{
    // A version 1 envelope has no tensor_alignments. Re-saving it must not rewrite it as
    // version 2 with an empty alignment vector, which the version 2 reader rejects.
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan(1,
                                             1024,
                                             true,
                                             true,
                                             false,
                                             false,
                                             false,
                                             /*includeTensorAlignments=*/false);
    const std::vector<uint8_t> loadedBytes(serializedPlan.data(),
                                           serializedPlan.data() + serializedPlan.size());

    EXPECT_CALL(*_mockEnginePluginResourceManager, serializeExecutionContext(_, _, _)).Times(0);
    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .Times(2)
        .WillRepeatedly(Return(getExecutionContext()));
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _)).Times(2);
    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    size_t planByteSize = 0;
    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &planByteSize, nullptr));
    std::vector<uint8_t> reSaved(planByteSize);
    ASSERT_NO_THROW(plan->serializeBackendPlan(planByteSize, &planByteSize, reSaved.data()));
    ASSERT_EQ(reSaved, loadedBytes);

    const auto freshWrapper = createDescriptor<ExecutionPlanDescriptor>();
    const auto fresh = freshWrapper->asDescriptor<ExecutionPlanDescriptor>();
    ASSERT_NO_THROW(fresh->deserializeBackendPlan(
        _mockEnginePluginResourceManager, reSaved.data(), reSaved.size()));
    EXPECT_TRUE(fresh->isFinalized());
    EXPECT_EQ(fresh->getTensorUids(), _tensorUids);
}

TEST_F(TestExecutionPlanDescriptor, FailedRestoreLeavesPlanUnfinalizedAndUnserializable)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan();

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce(
            [](int64_t, const hipdnnPluginConstData_t*) -> hipdnnEnginePluginExecutionContext_t {
                throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Failed to restore context.");
            });
    EXPECT_CALL(*_mockEnginePluginResourceManager, serializeExecutionContext(_, _, _)).Times(0);

    ASSERT_THROW_HIPDNN_STATUS(plan->deserializeBackendPlan(_mockEnginePluginResourceManager,
                                                            serializedPlan.data(),
                                                            serializedPlan.size()),
                               HIPDNN_STATUS_PLUGIN_ERROR);
    EXPECT_FALSE(plan->isFinalized());

    size_t planByteSize = 0;
    ASSERT_THROW_HIPDNN_STATUS(plan->serializeBackendPlan(0, &planByteSize, nullptr),
                               HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestExecutionPlanDescriptor, SerializeRejectsInsufficientBuffer)
{
    const auto plan = getExecutionPlanDescriptor();
    auto serializedPlan = makeSerializedPlan();

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                createExecutionContextFromSerialized(ENGINE_ID, _))
        .WillOnce(Return(getExecutionContext()));
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));
    ASSERT_NO_THROW(plan->deserializeBackendPlan(
        _mockEnginePluginResourceManager, serializedPlan.data(), serializedPlan.size()));

    size_t planByteSize = 0;
    std::array<uint8_t, 1> serializedOutput{0};
    ASSERT_THROW_HIPDNN_STATUS(
        plan->serializeBackendPlan(serializedOutput.size(), &planByteSize, serializedOutput.data()),
        HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT);
}

TEST_F(TestExecutionPlanDescriptor, BuiltPlanSerializesEnvelopeFromPluginPayload)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();
    const std::vector<uint8_t> pluginPayload{9, 8, 7, 6};

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                serializeExecutionContext(ENGINE_ID, getExecutionContext(), _))
        .Times(1)
        .WillOnce([&pluginPayload](int64_t,
                                   hipdnnEnginePluginExecutionContext_t,
                                   std::vector<uint8_t>& serializedContext) {
            serializedContext = pluginPayload;
        });

    size_t planByteSize = 0;
    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &planByteSize, nullptr));
    ASSERT_GT(planByteSize, 0);
    std::vector<uint8_t> serializedOutput(planByteSize);
    ASSERT_NO_THROW(
        plan->serializeBackendPlan(planByteSize, &planByteSize, serializedOutput.data()));

    flatbuffers::Verifier verifier(serializedOutput.data(), serializedOutput.size());
    ASSERT_TRUE(
        hipdnn_flatbuffers_sdk::data_objects::VerifySerializedExecutionPlanBuffer(verifier));
    auto executionPlan
        = hipdnn_flatbuffers_sdk::data_objects::GetSerializedExecutionPlan(serializedOutput.data());
    ASSERT_EQ(executionPlan->version(), 2);
    ASSERT_EQ(executionPlan->engine_id(), ENGINE_ID);
    ASSERT_EQ(executionPlan->workspace_size(), 1024);
    ASSERT_FALSE(executionPlan->is_override_shape_enabled());
    ASSERT_EQ(std::vector<int64_t>(executionPlan->tensor_uids()->begin(),
                                   executionPlan->tensor_uids()->end()),
              _tensorUids);
    ASSERT_NE(executionPlan->tensor_alignments(), nullptr);
    ASSERT_EQ(std::vector<int64_t>(executionPlan->tensor_alignments()->begin(),
                                   executionPlan->tensor_alignments()->end()),
              _tensorAlignments);
    ASSERT_EQ(std::vector<uint8_t>(executionPlan->plugin_payload()->begin(),
                                   executionPlan->plugin_payload()->end()),
              pluginPayload);
}

TEST_F(TestExecutionPlanDescriptor, BuiltPlanCachesSerializedBytesAndCallsPluginOnce)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();
    const std::vector<uint8_t> pluginPayload{9, 8, 7, 6};

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                serializeExecutionContext(ENGINE_ID, getExecutionContext(), _))
        .Times(1)
        .WillOnce([&pluginPayload](int64_t,
                                   hipdnnEnginePluginExecutionContext_t,
                                   std::vector<uint8_t>& serializedContext) {
            serializedContext = pluginPayload;
        });

    size_t firstSize = 0;
    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &firstSize, nullptr));
    ASSERT_GT(firstSize, 0);
    std::vector<uint8_t> firstOutput(firstSize);
    ASSERT_NO_THROW(plan->serializeBackendPlan(firstSize, &firstSize, firstOutput.data()));

    size_t secondSize = 0;
    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &secondSize, nullptr));
    ASSERT_EQ(secondSize, firstSize);
    std::vector<uint8_t> secondOutput(secondSize);
    ASSERT_NO_THROW(plan->serializeBackendPlan(secondSize, &secondSize, secondOutput.data()));

    EXPECT_EQ(firstOutput, secondOutput);
}

TEST_F(TestExecutionPlanDescriptor, BuiltPlanSerializesOverrideShapeEnabledFlag)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized(/*isOverrideShapeEnabled=*/true);
    ASSERT_TRUE(plan->isOverrideShapeEnabled());

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                serializeExecutionContext(ENGINE_ID, getExecutionContext(), _))
        .WillOnce(
            [](int64_t,
               hipdnnEnginePluginExecutionContext_t,
               std::vector<uint8_t>& serializedContext) { serializedContext = {9, 8, 7, 6}; });

    size_t planByteSize = 0;
    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &planByteSize, nullptr));
    std::vector<uint8_t> serializedOutput(planByteSize);
    ASSERT_NO_THROW(
        plan->serializeBackendPlan(planByteSize, &planByteSize, serializedOutput.data()));

    auto executionPlan
        = hipdnn_flatbuffers_sdk::data_objects::GetSerializedExecutionPlan(serializedOutput.data());
    EXPECT_TRUE(executionPlan->is_override_shape_enabled());
}

TEST_F(TestExecutionPlanDescriptor, SerializeBackendPlanIsSafeFromManyThreads)
{
    auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();
    const std::vector<uint8_t> pluginPayload{9, 8, 7, 6};

    // The sleep keeps the first fill in progress while the other threads arrive.
    EXPECT_CALL(*_mockEnginePluginResourceManager,
                serializeExecutionContext(ENGINE_ID, getExecutionContext(), _))
        .Times(1)
        .WillOnce([&pluginPayload](int64_t,
                                   hipdnnEnginePluginExecutionContext_t,
                                   std::vector<uint8_t>& serializedContext) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            serializedContext = pluginPayload;
        });

    constexpr size_t THREAD_COUNT = 16;
    std::mutex gateMutex;
    std::condition_variable gateCondition;
    size_t checkedIn = 0;
    bool released = false;

    std::vector<std::vector<uint8_t>> outputs(THREAD_COUNT);
    std::vector<int> threw(THREAD_COUNT, 0);
    std::vector<std::thread> threads;
    threads.reserve(THREAD_COUNT);
    for(size_t i = 0; i < THREAD_COUNT; ++i)
    {
        threads.emplace_back([&, i]() {
            {
                std::unique_lock<std::mutex> lock(gateMutex);
                ++checkedIn;
                gateCondition.notify_all();
                gateCondition.wait(lock, [&released]() { return released; });
            }

            try
            {
                size_t planByteSize = 0;
                plan->serializeBackendPlan(0, &planByteSize, nullptr);
                outputs[i].resize(planByteSize);
                plan->serializeBackendPlan(planByteSize, &planByteSize, outputs[i].data());
            }
            catch(...)
            {
                threw[i] = 1;
            }
        });
    }

    {
        std::unique_lock<std::mutex> lock(gateMutex);
        gateCondition.wait(lock, [&checkedIn]() { return checkedIn == THREAD_COUNT; });
        released = true;
    }
    gateCondition.notify_all();

    for(auto& thread : threads)
    {
        thread.join();
    }

    for(size_t i = 0; i < THREAD_COUNT; ++i)
    {
        EXPECT_EQ(threw[i], 0) << "Thread " << i << " threw an exception.";
    }
    ASSERT_FALSE(outputs[0].empty());
    for(size_t i = 1; i < THREAD_COUNT; ++i)
    {
        EXPECT_EQ(outputs[i], outputs[0]) << "Thread " << i << " produced a different plan.";
    }
}

TEST_F(TestExecutionPlanDescriptor, SerializeBackendPlanRetriesAfterAFailedFill)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();
    const std::vector<uint8_t> pluginPayload{9, 8, 7, 6};

    EXPECT_CALL(*_mockEnginePluginResourceManager,
                serializeExecutionContext(ENGINE_ID, getExecutionContext(), _))
        .Times(2)
        .WillOnce([](int64_t, hipdnnEnginePluginExecutionContext_t, std::vector<uint8_t>&) {
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                                  "Failed to serialize execution context.");
        })
        .WillOnce([&pluginPayload](int64_t,
                                   hipdnnEnginePluginExecutionContext_t,
                                   std::vector<uint8_t>& serializedContext) {
            serializedContext = pluginPayload;
        });

    size_t planByteSize = 0;
    ASSERT_THROW_HIPDNN_STATUS(plan->serializeBackendPlan(0, &planByteSize, nullptr),
                               HIPDNN_STATUS_PLUGIN_ERROR);

    ASSERT_NO_THROW(plan->serializeBackendPlan(0, &planByteSize, nullptr));
    ASSERT_GT(planByteSize, 0);
    std::vector<uint8_t> serializedOutput(planByteSize);
    ASSERT_NO_THROW(
        plan->serializeBackendPlan(planByteSize, &planByteSize, serializedOutput.data()));

    flatbuffers::Verifier verifier(serializedOutput.data(), serializedOutput.size());
    ASSERT_TRUE(hipdnn_flatbuffers_sdk::data_objects::VerifySerializedExecutionPlanBuffer(verifier))
        << "The second call returned " << serializedOutput.size()
        << " bytes that are not a rebuilt plan.";

    auto executionPlan
        = hipdnn_flatbuffers_sdk::data_objects::GetSerializedExecutionPlan(serializedOutput.data());
    ASSERT_NE(executionPlan->plugin_payload(), nullptr);
    EXPECT_EQ(std::vector<uint8_t>(executionPlan->plugin_payload()->begin(),
                                   executionPlan->plugin_payload()->end()),
              pluginPayload);
}

TEST_F(TestExecutionPlanDescriptor, GetEngineConfig)
{
    const auto plan = getExecutionPlanDescriptor();

    ScopedDescriptor returnedEngineConfig;
    ScopedDescriptor nullCountEngineConfig;
    int64_t count = 0;

    makeExecutionPlanFinalized();

    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(returnedEngineConfig.getPtr())));

    ASSERT_EQ(count, 1);
    ASSERT_EQ(*returnedEngineConfig.get(), *(_mockEngineConfigWrapper.get()));

    ASSERT_NO_THROW(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       nullptr,
                                       static_cast<void*>(nullCountEngineConfig.getPtr())));

    ASSERT_EQ(*nullCountEngineConfig.get(), *(_mockEngineConfigWrapper.get()));
}

TEST_F(TestExecutionPlanDescriptor, GetEngineConfigErrors)
{
    const auto plan = getExecutionPlanDescriptor();
    hipdnnBackendDescriptor_t returnedEngineConfig = nullptr;
    int64_t count = 0;
    void* dummy = static_cast<void*>(&returnedEngineConfig);

    makeExecutionPlanFinalized();

    ASSERT_THROW_HIPDNN_STATUS(
        plan->getAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, HIPDNN_TYPE_INT64, 1, &count, &dummy),
        HIPDNN_STATUS_BAD_PARAM);

    ASSERT_THROW_HIPDNN_STATUS(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  0, // Too small (needs to be at least 1)
                                                  &count,
                                                  &dummy),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestExecutionPlanDescriptor, GetUnsupportedAttr)
{
    const auto plan = getExecutionPlanDescriptor();
    int64_t count = 0;
    std::array<char, 256> dummyBuffer{};

    makeExecutionPlanFinalized();

    ASSERT_THROW_HIPDNN_STATUS(plan->getAttribute(HIPDNN_ATTR_EXECUTION_PLAN_KERNEL_CACHE,
                                                  HIPDNN_TYPE_INT64,
                                                  1,
                                                  &count,
                                                  dummyBuffer.data()),
                               HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestExecutionPlanDescriptor, GetEngineConfigThrowsIfNotFinalized)
{
    const auto plan = getExecutionPlanDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(plan->getEngineConfig(), HIPDNN_STATUS_INTERNAL_ERROR);
}

TEST_F(TestExecutionPlanDescriptor, GetEngineConfigReturnsPointerIfFinalized)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();
    const auto engineConfigPtr = plan->getEngineConfig();
    ASSERT_NE(engineConfigPtr, nullptr);
    ASSERT_EQ(static_cast<const IBackendDescriptor*>(engineConfigPtr.get()),
              static_cast<const IBackendDescriptor*>(getMockEngineConfig().get()));
}

TEST_F(TestExecutionPlanDescriptor, GetExecutionContext)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();
    auto context = plan->getExecutionContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context, getExecutionContext());
}

TEST_F(TestExecutionPlanDescriptor, RecordExecutionCountsPerPlan)
{
    const auto plan = getExecutionPlanDescriptor();
    ExecutionPlanDescriptor otherPlan;

    EXPECT_EQ(plan->recordExecution(), 1u);
    EXPECT_EQ(plan->recordExecution(), 2u);
    EXPECT_EQ(otherPlan.recordExecution(), 1u);
    EXPECT_EQ(plan->recordExecution(), 3u);
}

TEST_F(TestExecutionPlanDescriptor, RecordExecutionGivesDistinctCountsAcrossThreads)
{
    constexpr size_t THREAD_COUNT = 8;
    // Enough increments per thread that the threads overlap after the start flag is set.
    constexpr size_t EXECUTIONS_PER_THREAD = 10000;
    auto plan = getExecutionPlanDescriptor();

    std::atomic<bool> startFlag{false};
    std::vector<std::vector<uint64_t>> countsPerThread(THREAD_COUNT);
    std::vector<std::thread> threads;
    threads.reserve(THREAD_COUNT);
    for(auto& counts : countsPerThread)
    {
        threads.emplace_back([&plan, &counts, &startFlag]() {
            counts.reserve(EXECUTIONS_PER_THREAD);
            // Wait so that all threads increment at the same time, not one after another.
            while(!startFlag.load())
            {
                std::this_thread::yield();
            }
            for(size_t i = 0; i < EXECUTIONS_PER_THREAD; ++i)
            {
                counts.push_back(plan->recordExecution());
            }
        });
    }
    startFlag.store(true);
    for(auto& thread : threads)
    {
        thread.join();
    }

    std::vector<uint64_t> allCounts;
    allCounts.reserve(THREAD_COUNT * EXECUTIONS_PER_THREAD);
    for(const auto& counts : countsPerThread)
    {
        allCounts.insert(allCounts.end(), counts.begin(), counts.end());
    }
    std::sort(allCounts.begin(), allCounts.end());

    // Each execution must get a unique count in [1, total].
    for(size_t i = 0; i < allCounts.size(); ++i)
    {
        ASSERT_EQ(allCounts[i], static_cast<uint64_t>(i + 1));
    }
}

TEST_F(TestExecutionPlanDescriptor, SetWorkspaceLimitValidAndInvalidParams)
{
    const auto plan = getExecutionPlanDescriptor();

    int64_t negativeLimit = -1;
    ASSERT_THROW_HIPDNN_STATUS(
        plan->setAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT, HIPDNN_TYPE_INT64, 1, &negativeLimit),
        HIPDNN_STATUS_BAD_PARAM);

    int32_t wrongTypeLimit = 1024;
    ASSERT_THROW_HIPDNN_STATUS(
        plan->setAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT, HIPDNN_TYPE_INT32, 1, &wrongTypeLimit),
        HIPDNN_STATUS_BAD_PARAM);

    std::array<int64_t, 2> tooManyLimits = {512, 1024};
    ASSERT_THROW_HIPDNN_STATUS(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT,
                                                  HIPDNN_TYPE_INT64,
                                                  2,
                                                  tooManyLimits.data()),
                               HIPDNN_STATUS_BAD_PARAM);

    int64_t zeroLimit = 0;
    ASSERT_NO_THROW(plan->setAttribute(
        HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT, HIPDNN_TYPE_INT64, 1, &zeroLimit));

    int64_t positiveLimit = 4096;
    ASSERT_NO_THROW(plan->setAttribute(
        HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT, HIPDNN_TYPE_INT64, 1, &positiveLimit));
}

TEST_F(TestExecutionPlanDescriptor, GetWorkspaceLimitReturnsNotSupported)
{
    const auto plan = getExecutionPlanDescriptor();
    makeExecutionPlanFinalized();

    int64_t count = 0;
    int64_t limit = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        plan->getAttribute(
            HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT, HIPDNN_TYPE_INT64, 1, &count, &limit),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestExecutionPlanDescriptor, FinalizeAppliesWorkspaceLimitToEngineConfig)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    constexpr auto NAME = hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME;

    EXPECT_CALL(*getMockGraph(), getHandle()).WillRepeatedly(Return(_mockHandle.get()));
    EXPECT_CALL(*getMockGraph(), getSerializedGraph()).WillRepeatedly(Invoke([this]() {
        return hipdnnPluginConstData_t{_serializedGraph.data(), _serializedGraph.size()};
    }));
    EXPECT_CALL(*getMockGraph(), isOverrideShapeEnabled()).WillRepeatedly(Return(false));
    EXPECT_CALL(*getMockEngine(), isFinalized()).WillRepeatedly(Return(true));
    EXPECT_CALL(*getMockEngine(), getEngineId()).WillRepeatedly(Return(ENGINE_ID));
    EXPECT_CALL(*getMockEngine(), getGraph()).WillRepeatedly(Return(getMockGraph()));
    EXPECT_CALL(*_mockHandle, getPluginResourceManager())
        .WillRepeatedly(Return(_mockEnginePluginResourceManager));

    EngineDetailsT details;
    details.engine_id = ENGINE_ID;
    auto knob = std::make_unique<KnobT>();
    knob->knob_id = NAME;
    IntValueT defaultValue;
    defaultValue.value = 1024;
    knob->default_value.Set(defaultValue);
    IntConstraintT range;
    range.max_value = 1024;
    range.step = 16;
    knob->constraint.Set(range);
    details.knobs.push_back(std::move(knob));
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(EngineDetails::Pack(builder, &details));
    EXPECT_CALL(*_mockEnginePluginResourceManager, getEngineDetails(_, _, _))
        .WillOnce([&](auto, auto, hipdnnPluginConstData_t* out) {
            *out = {builder.GetBufferPointer(), builder.GetSize()};
        });
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyEngineDetails(_, _));
    EXPECT_CALL(*_mockEnginePluginResourceManager, createExecutionContext(_, _, _))
        .WillOnce(Return(getExecutionContext()));
    EXPECT_CALL(*_mockEnginePluginResourceManager, destroyExecutionContext(_, _));
    EXPECT_CALL(*_mockEnginePluginResourceManager, getWorkspaceSize(_, _)).WillOnce(Return(496));

    auto realConfigWrapper = createDescriptor<EngineConfigDescriptor>();
    const auto realConfig = realConfigWrapper->asDescriptor<EngineConfigDescriptor>();
    ASSERT_NO_THROW(realConfig->setAttribute(
        HIPDNN_ATTR_ENGINECFG_ENGINE, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_mockEngineWrapper));
    EngineConfigT initialConfig;
    initialConfig.engine_id = ENGINE_ID;
    realConfig->setEngineConfig(initialConfig, /*deferWorkspace=*/true);
    ASSERT_NO_THROW(realConfig->finalize());

    const auto plan = getExecutionPlanDescriptor();
    ASSERT_NO_THROW(
        plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_HANDLE, HIPDNN_TYPE_HANDLE, 1, &_mockHandle));
    ASSERT_NO_THROW(plan->setAttribute(HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &realConfigWrapper));
    int64_t limit = 511;
    ASSERT_NO_THROW(plan->setAttribute(
        HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_LIMIT_EXT, HIPDNN_TYPE_INT64, 1, &limit));
    ASSERT_NO_THROW(plan->finalize());

    const auto appliedConfig = plan->getEngineConfig();
    ASSERT_NE(appliedConfig, nullptr);
    EXPECT_NE(appliedConfig.get(), realConfig.get());
    const auto* capped
        = flatbuffers::GetRoot<EngineConfig>(appliedConfig->getSerializedEngineConfig().ptr);
    ASSERT_EQ(capped->knobs()->size(), 1u);
    EXPECT_EQ(capped->knobs()->Get(0)->knob_id()->str(), NAME);
    EXPECT_EQ(capped->knobs()->Get(0)->value_as_IntValue()->value(), 496);
}
