// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "LastErrorTestUtils.hpp"
#include "descriptors/DescriptorTestUtils.hpp"
#include "descriptors/ScopedBackendDescriptor.hpp"
#include "descriptors/mocks/MockDescriptor.hpp"
#include "descriptors/mocks/MockEnginePluginResourceManager.hpp"
#include "descriptors/mocks/MockHandle.hpp"

#include "descriptors/ExecutionPlanDescriptor.hpp"
#include "descriptors/VariantDescriptor.hpp"
#include "hipdnn_backend.h"

#include <flatbuffers/flatbuffer_builder.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_flatbuffers_sdk/data_objects/execution_plan_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;
using namespace hipdnn_backend::test_utilities;
using namespace ::testing;

namespace
{

constexpr int64_t ENGINE_ID = 7;
constexpr int64_t INPUT_UID = 1;
constexpr int64_t OUTPUT_UID = 2;
constexpr int64_t VIRTUAL_UID = 3;
constexpr int64_t CONSTANT_UID = 4;
constexpr int64_t RUNTIME_DEFAULT_UID = 5;
constexpr int64_t EXTRA_UID = 6;

flatbuffers::FlatBufferBuilder makeExecutionGraph(bool withInternalTensors)
{
    namespace fbs = hipdnn_flatbuffers_sdk::data_objects;
    fbs::GraphT graph;
    const auto addTensor = [&graph](int64_t uid, bool isVirtual) -> fbs::TensorAttributesT& {
        auto tensor = std::make_unique<fbs::TensorAttributesT>();
        tensor->uid = uid;
        tensor->data_type = fbs::DataType::FLOAT;
        tensor->dims = {1};
        tensor->strides = {1};
        tensor->virtual_ = isVirtual;
        return *graph.tensors.emplace_back(std::move(tensor));
    };
    const auto addPointwise = [&graph](const fbs::PointwiseAttributesT& attributes) {
        auto node = std::make_unique<fbs::NodeT>();
        node->compute_data_type = fbs::DataType::FLOAT;
        node->attributes.Set(fbs::PointwiseAttributesT(attributes));
        graph.nodes.push_back(std::move(node));
    };

    addTensor(INPUT_UID, false);
    addTensor(OUTPUT_UID, false);

    fbs::PointwiseAttributesT first;
    first.in_0_tensor_uid = INPUT_UID;
    first.out_0_tensor_uid = OUTPUT_UID;
    first.operation = fbs::PointwiseMode::IDENTITY;
    if(withInternalTensors)
    {
        addTensor(VIRTUAL_UID, true);
        addTensor(CONSTANT_UID, false).value.Set(fbs::Float32Value(1.0F));
        auto& runtimeDefault = addTensor(RUNTIME_DEFAULT_UID, false);
        runtimeDefault.value.Set(fbs::Float32Value(2.0F));
        runtimeDefault.is_runtime_pass_by_value = true;

        first.out_0_tensor_uid = VIRTUAL_UID;
        first.in_1_tensor_uid = CONSTANT_UID;
        first.operation = fbs::PointwiseMode::ADD;
        addPointwise(first);

        fbs::PointwiseAttributesT second;
        second.in_0_tensor_uid = VIRTUAL_UID;
        second.in_1_tensor_uid = RUNTIME_DEFAULT_UID;
        second.out_0_tensor_uid = OUTPUT_UID;
        second.operation = fbs::PointwiseMode::MUL;
        addPointwise(second);
    }
    else
    {
        addPointwise(first);
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(fbs::Graph::Pack(builder, &graph));
    return builder;
}

auto reportDevice(int device)
{
    return DoAll(SetArgPointee<0>(device), Return(hipSuccess));
}

std::vector<uint8_t> makeSerializedPlan()
{
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<int64_t> tensorUids{1};
    const std::vector<int64_t> tensorAlignments{16};
    const std::vector<uint8_t> pluginPayload{1, 2, 3};
    const auto plan = hipdnn_flatbuffers_sdk::data_objects::CreateSerializedExecutionPlan(
        builder,
        2,
        ENGINE_ID,
        0,
        builder.CreateVector(tensorUids),
        builder.CreateVector(pluginPayload),
        false,
        builder.CreateVector(tensorAlignments));
    builder.Finish(plan);
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

} // namespace

// Devices are simulated through MockHandle::getDevice, so no GPU is needed. The plan is bound to
// the device of the handle it is finalized or deserialized on; _executeHandle is a second handle
// that owns its own resource manager, as when a plan is reused across per-thread handles.
class TestBackendExecuteDeviceCheck : public ::testing::Test
{
protected:
    std::shared_ptr<NiceMock<MockEnginePluginResourceManager>> _buildResourceManager
        = std::make_shared<NiceMock<MockEnginePluginResourceManager>>();
    std::shared_ptr<MockEnginePluginResourceManager> _executeResourceManager
        = std::make_shared<MockEnginePluginResourceManager>();
    NiceMock<MockHandle> _buildHandle;
    NiceMock<MockHandle> _executeHandle;

    std::unique_ptr<HipdnnBackendDescriptor> _graphWrapper
        = createDescriptor<MockGraphDescriptor>();
    std::unique_ptr<HipdnnBackendDescriptor> _engineWrapper
        = createDescriptor<MockEngineDescriptor>();
    std::unique_ptr<HipdnnBackendDescriptor> _engineConfigWrapper
        = createDescriptor<MockEngineConfigDescriptor>();
    std::unique_ptr<HipdnnBackendDescriptor> _planWrapper
        = createDescriptor<ExecutionPlanDescriptor>();
    std::unique_ptr<HipdnnBackendDescriptor> _variantPackWrapper
        = createDescriptor<MockVariantDescriptor>();

    void SetUp() override
    {
        ON_CALL(_buildHandle, getPluginResourceManager())
            .WillByDefault(Return(_buildResourceManager));
        ON_CALL(_executeHandle, getPluginResourceManager())
            .WillByDefault(Return(_executeResourceManager));

        ON_CALL(*_buildResourceManager, createExecutionContext(_, _, _))
            .WillByDefault(Return(getExecutionContext()));
        ON_CALL(*_buildResourceManager, createExecutionContextFromSerialized(_, _))
            .WillByDefault(Return(getExecutionContext()));
        ON_CALL(*_buildResourceManager, getWorkspaceSize(_, _)).WillByDefault(Return(0));
    }

    static hipdnnEnginePluginExecutionContext_t getExecutionContext()
    {
        return reinterpret_cast<hipdnnEnginePluginExecutionContext_t>(0xC0FFEE);
    }

    // Finalizes _planWrapper from a graph whose handle is _buildHandle.
    void finalizePlan(hipdnnPluginConstData_t serializedGraph = {nullptr, 0})
    {
        const auto graph
            = MockDescriptorUtility::asDescriptorUnsafe<MockGraphDescriptor>(_graphWrapper.get());
        const auto engine
            = MockDescriptorUtility::asDescriptorUnsafe<MockEngineDescriptor>(_engineWrapper.get());
        const auto engineConfig
            = MockDescriptorUtility::asDescriptorUnsafe<MockEngineConfigDescriptor>(
                _engineConfigWrapper.get());

        EXPECT_CALL(*graph, getHandle()).WillRepeatedly(Return(&_buildHandle));
        EXPECT_CALL(*graph, getSerializedGraph()).WillOnce(Return(serializedGraph));
        EXPECT_CALL(*graph, isOverrideShapeEnabled()).WillRepeatedly(Return(false));
        EXPECT_CALL(*engine, getEngineId()).WillRepeatedly(Return(ENGINE_ID));
        EXPECT_CALL(*engine, getGraph()).WillRepeatedly(Return(graph));
        EXPECT_CALL(*engineConfig, isFinalized()).WillRepeatedly(Return(true));
        EXPECT_CALL(*engineConfig, getEngine()).WillRepeatedly(Return(engine));
        EXPECT_CALL(*engineConfig, getSerializedEngineConfig())
            .WillRepeatedly(Return(hipdnnPluginConstData_t{nullptr, 0}));

        ASSERT_EQ(hipdnnBackendSetAttribute(_planWrapper.get(),
                                            HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
                                            HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                            1,
                                            &_engineConfigWrapper),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnBackendFinalize(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
    }

    hipdnnStatus_t execute(hipdnnBackendDescriptor_t plan)
    {
        return hipdnnBackendExecute(&_executeHandle, plan, _variantPackWrapper.get());
    }

    void expectNoProviderCall()
    {
        EXPECT_CALL(_executeHandle, getPluginResourceManager()).Times(0);
        EXPECT_CALL(*_executeResourceManager, executeOpGraph(_, _)).Times(0);
    }
};

TEST_F(TestBackendExecuteDeviceCheck, SameDeviceOnAnotherHandleReachesProvider)
{
    EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(reportDevice(1));
    ASSERT_NO_FATAL_FAILURE(finalizePlan());

    // One device query per execute, and the executing handle's resource manager runs the plan.
    EXPECT_CALL(_executeHandle, getDevice(_)).Times(2).WillRepeatedly(reportDevice(1));
    EXPECT_CALL(*_executeResourceManager,
                executeOpGraph(_planWrapper.get(), _variantPackWrapper.get()))
        .Times(2);

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
}

TEST_F(TestBackendExecuteDeviceCheck, DifferentDeviceReturnsBadParamBeforeProviderCall)
{
    EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(reportDevice(0));
    ASSERT_NO_FATAL_FAILURE(finalizePlan());

    EXPECT_CALL(_executeHandle, getDevice(_)).WillOnce(reportDevice(1));
    expectNoProviderCall();

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_BAD_PARAM);
    const auto message = takeLastErrorString();
    EXPECT_THAT(message, HasSubstr("created for device 0"));
    EXPECT_THAT(message, HasSubstr("stream is on device 1"));
}

TEST_F(TestBackendExecuteDeviceCheck, UnresolvedPlanDeviceSkipsCheck)
{
    EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(Return(hipErrorNoDevice));
    ASSERT_NO_FATAL_FAILURE(finalizePlan());

    EXPECT_CALL(_executeHandle, getDevice(_)).Times(0);
    EXPECT_CALL(*_executeResourceManager, executeOpGraph(_planWrapper.get(), _)).Times(1);

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
}

TEST_F(TestBackendExecuteDeviceCheck, UnresolvedExecutingDeviceReturnsInternalError)
{
    EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(reportDevice(0));
    ASSERT_NO_FATAL_FAILURE(finalizePlan());

    EXPECT_CALL(_executeHandle, getDevice(_)).WillOnce(Return(hipErrorInvalidHandle));
    expectNoProviderCall();

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_INTERNAL_ERROR);
    EXPECT_THAT(takeLastErrorString(), HasSubstr(hipGetErrorName(hipErrorInvalidHandle)));
}

TEST_F(TestBackendExecuteDeviceCheck, DeserializedPlanBindsToLoadHandleDevice)
{
    EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(reportDevice(3));

    const auto blob = makeSerializedPlan();
    hipdnnBackendDescriptor_t rawPlan = nullptr;
    ASSERT_EQ(hipdnnBackendCreateAndDeserializeExecutionPlan_ext(
                  &_buildHandle, &rawPlan, blob.data(), blob.size()),
              HIPDNN_STATUS_SUCCESS);
    const ScopedBackendDescriptor plan(rawPlan);

    EXPECT_CALL(_executeHandle, getDevice(_)).WillOnce(reportDevice(3)).WillOnce(reportDevice(4));
    EXPECT_CALL(*_executeResourceManager, executeOpGraph(plan.get(), _)).Times(1);

    EXPECT_EQ(execute(plan.get()), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(execute(plan.get()), HIPDNN_STATUS_BAD_PARAM);
}

class TestBackendExecuteVariantPack : public TestBackendExecuteDeviceCheck
{
protected:
    void buildPlan(bool withInternalTensors = false)
    {
        const auto graph = makeExecutionGraph(withInternalTensors);
        EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(reportDevice(0));
        ON_CALL(_executeHandle, getDevice(_)).WillByDefault(reportDevice(0));
        ASSERT_NO_FATAL_FAILURE(finalizePlan({graph.GetBufferPointer(), graph.GetSize()}));
    }

    void buildVariantPack(std::initializer_list<int64_t> uids)
    {
        _variantPackWrapper = createDescriptor<VariantDescriptor>();
        const std::vector<void*> pointers(uids.size(), &_data);
        const auto count = static_cast<int64_t>(uids.size());
        ASSERT_EQ(hipdnnBackendSetAttribute(_variantPackWrapper.get(),
                                            HIPDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                                            HIPDNN_TYPE_INT64,
                                            count,
                                            uids.begin()),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnBackendSetAttribute(_variantPackWrapper.get(),
                                            HIPDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                                            HIPDNN_TYPE_VOID_PTR,
                                            count,
                                            static_cast<const void*>(pointers.data())),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnBackendFinalize(_variantPackWrapper.get()), HIPDNN_STATUS_SUCCESS);
    }

private:
    alignas(16) float _data = 0.0F;
};

TEST_F(TestBackendExecuteVariantPack, MissingInputReturnsBadParamBeforeProviderCall)
{
    ASSERT_NO_FATAL_FAILURE(buildPlan());
    ASSERT_NO_FATAL_FAILURE(buildVariantPack({OUTPUT_UID, EXTRA_UID}));
    expectNoProviderCall();

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_BAD_PARAM);
    EXPECT_THAT(takeLastErrorString(), HasSubstr("missing required tensor UID 1"));
}

TEST_F(TestBackendExecuteVariantPack, MissingOutputReturnsBadParamBeforeProviderCall)
{
    ASSERT_NO_FATAL_FAILURE(buildPlan());
    ASSERT_NO_FATAL_FAILURE(buildVariantPack({INPUT_UID, INPUT_UID}));
    expectNoProviderCall();

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_BAD_PARAM);
    EXPECT_THAT(takeLastErrorString(), HasSubstr("missing required tensor UID 2"));
}

TEST_F(TestBackendExecuteVariantPack, CompletePackReachesProvider)
{
    ASSERT_NO_FATAL_FAILURE(buildPlan());
    ASSERT_NO_FATAL_FAILURE(buildVariantPack({OUTPUT_UID, INPUT_UID}));
    EXPECT_CALL(*_executeResourceManager,
                executeOpGraph(_planWrapper.get(), _variantPackWrapper.get()))
        .Times(1);

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
}

TEST_F(TestBackendExecuteVariantPack, VirtualAndByValueUidsAreNotRequired)
{
    ASSERT_NO_FATAL_FAILURE(buildPlan(true));
    ASSERT_NO_FATAL_FAILURE(buildVariantPack({INPUT_UID, OUTPUT_UID}));
    EXPECT_CALL(*_executeResourceManager,
                executeOpGraph(_planWrapper.get(), _variantPackWrapper.get()))
        .Times(1);

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
}

TEST_F(TestBackendExecuteVariantPack, ExtraAndDuplicateUidsDoNotPreventExecution)
{
    ASSERT_NO_FATAL_FAILURE(buildPlan());
    ASSERT_NO_FATAL_FAILURE(buildVariantPack({EXTRA_UID, INPUT_UID, INPUT_UID, OUTPUT_UID}));
    EXPECT_CALL(*_executeResourceManager,
                executeOpGraph(_planWrapper.get(), _variantPackWrapper.get()))
        .Times(1);

    EXPECT_EQ(execute(_planWrapper.get()), HIPDNN_STATUS_SUCCESS);
}

TEST_F(TestBackendExecuteVariantPack, DeserializedPlanChecksRequiredUids)
{
    ASSERT_NO_FATAL_FAILURE(buildPlan(true));
    EXPECT_CALL(*_buildResourceManager, serializeExecutionContext(ENGINE_ID, _, _))
        .WillOnce(SetArgReferee<2>(std::vector<uint8_t>{1, 2, 3}));

    size_t blobSize = 0;
    ASSERT_EQ(
        hipdnnBackendGetSerializedExecutionPlan_ext(_planWrapper.get(), 0, &blobSize, nullptr),
        HIPDNN_STATUS_SUCCESS);
    std::vector<uint8_t> blob(blobSize);
    ASSERT_EQ(hipdnnBackendGetSerializedExecutionPlan_ext(
                  _planWrapper.get(), blob.size(), &blobSize, blob.data()),
              HIPDNN_STATUS_SUCCESS);

    EXPECT_CALL(_buildHandle, getDevice(_)).WillOnce(reportDevice(0));
    hipdnnBackendDescriptor_t rawPlan = nullptr;
    ASSERT_EQ(hipdnnBackendCreateAndDeserializeExecutionPlan_ext(
                  &_buildHandle, &rawPlan, blob.data(), blob.size()),
              HIPDNN_STATUS_SUCCESS);
    const ScopedBackendDescriptor plan(rawPlan);

    ASSERT_NO_FATAL_FAILURE(buildVariantPack({INPUT_UID}));
    expectNoProviderCall();
    EXPECT_EQ(execute(plan.get()), HIPDNN_STATUS_BAD_PARAM);
    EXPECT_THAT(takeLastErrorString(), HasSubstr("missing required tensor UID 2"));

    ASSERT_NO_FATAL_FAILURE(buildVariantPack({INPUT_UID, OUTPUT_UID}));
    EXPECT_CALL(_executeHandle, getPluginResourceManager()).Times(1);
    EXPECT_CALL(*_executeResourceManager, executeOpGraph(plan.get(), _variantPackWrapper.get()))
        .Times(1);
    EXPECT_EQ(execute(plan.get()), HIPDNN_STATUS_SUCCESS);
}
