// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <set>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/EngineManager.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "MiopenContainer.hpp"
#include "mocks/MockEngine.hpp"
#include "mocks/MockHipdnnMiopenContext.hpp"

using namespace miopen_plugin;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_plugin_sdk;
using ::testing::Return;

TEST(TestMiopenEngineManager, ReturnsApplicableEngineIds)
{
    SKIP_IF_NO_DEVICES();

    const std::set<std::unique_ptr<
        hipdnn_plugin_sdk::IEngine<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>>>
        engines;

    auto mockEngine1 = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine1, id()).WillRepeatedly(Return(1));
    EXPECT_CALL(*mockEngine1, isApplicable(::testing::_, ::testing::_))
        .WillRepeatedly(Return(true));

    auto mockEngine2 = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine2, id()).WillRepeatedly(Return(2));
    EXPECT_CALL(*mockEngine2, isApplicable(::testing::_, ::testing::_))
        .WillRepeatedly(Return(false));

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;
    manager.addEngine(std::move(mockEngine1));
    manager.addEngine(std::move(mockEngine2));

    const MockGraph mockGraph;
    HipdnnMiopenHandle dummyHandle;
    auto applicable = manager.getApplicableEngineIds(dummyHandle, mockGraph);

    EXPECT_EQ(applicable.size(), 1);
    EXPECT_EQ(applicable[0], 1);
}

TEST(TestMiopenEngineManager, ReturnsMultipleApplicableEngineIds)
{
    SKIP_IF_NO_DEVICES();

    const std::set<std::unique_ptr<
        hipdnn_plugin_sdk::IEngine<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>>>
        engines;

    auto mockEngine1 = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine1, id()).WillRepeatedly(Return(1));
    EXPECT_CALL(*mockEngine1, isApplicable(::testing::_, ::testing::_))
        .WillRepeatedly(Return(true));

    auto mockEngine2 = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine2, id()).WillRepeatedly(Return(2));
    EXPECT_CALL(*mockEngine2, isApplicable(::testing::_, ::testing::_))
        .WillRepeatedly(Return(true));

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;
    manager.addEngine(std::move(mockEngine1));
    manager.addEngine(std::move(mockEngine2));

    const MockGraph mockGraph;
    HipdnnMiopenHandle dummyHandle;
    auto applicable = manager.getApplicableEngineIds(dummyHandle, mockGraph);

    EXPECT_EQ(applicable.size(), 2);
    EXPECT_TRUE(std::find(applicable.begin(), applicable.end(), 1) != applicable.end());
    EXPECT_TRUE(std::find(applicable.begin(), applicable.end(), 2) != applicable.end());
}

TEST(TestMiopenEngineManager, ReturnsNoApplicableEngineIds)
{
    SKIP_IF_NO_DEVICES();

    const std::set<std::unique_ptr<
        hipdnn_plugin_sdk::IEngine<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>>>
        engines;

    auto mockEngine1 = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine1, id()).WillRepeatedly(Return(1));
    EXPECT_CALL(*mockEngine1, isApplicable(::testing::_, ::testing::_))
        .WillRepeatedly(Return(false));

    auto mockEngine2 = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine2, id()).WillRepeatedly(Return(2));
    EXPECT_CALL(*mockEngine2, isApplicable(::testing::_, ::testing::_))
        .WillRepeatedly(Return(false));

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;
    manager.addEngine(std::move(mockEngine1));
    manager.addEngine(std::move(mockEngine2));

    const MockGraph mockGraph;
    HipdnnMiopenHandle dummyHandle;
    const auto applicable = manager.getApplicableEngineIds(dummyHandle, mockGraph);

    EXPECT_TRUE(applicable.empty());
}

TEST(TestMiopenEngineManager, ReturnsEngineDetails)
{
    SKIP_IF_NO_DEVICES();

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;

    hipdnnPluginConstData_t engineDetails;
    engineDetails.ptr = reinterpret_cast<const void*>(0x12345678);
    engineDetails.size = 200;
    auto mockEngine = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine, id()).WillRepeatedly(Return(1));
    EXPECT_CALL(*mockEngine, getDetails(::testing::_, ::testing::_, ::testing::_))
        .WillOnce(
            [&engineDetails](HipdnnMiopenHandle& handle,
                             const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                             hipdnnPluginConstData_t& out) {
                (void)handle;
                (void)graph;
                out.ptr = engineDetails.ptr;
                out.size = engineDetails.size;
            });

    manager.addEngine(std::move(mockEngine));

    const MockGraph mockGraph;
    HipdnnMiopenHandle dummyHandle = {};
    hipdnnPluginConstData_t details;
    manager.getEngineDetails(dummyHandle, mockGraph, 1, details);

    EXPECT_EQ(details.ptr, engineDetails.ptr);
    EXPECT_EQ(details.size, engineDetails.size);
}

TEST(TestMiopenEngineManager, ThrowsOnInvalidEngineId)
{
    SKIP_IF_NO_DEVICES();

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;

    const MockGraph mockGraph;
    hipdnnPluginConstData_t engineDetails;

    HipdnnMiopenHandle dummyHandle = {};
    EXPECT_THROW(manager.getEngineDetails(dummyHandle, mockGraph, 999, engineDetails),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenEngineManager, GetWorkspaceSizeReturnsCorrectValue)
{
    SKIP_IF_NO_DEVICES();

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;

    auto mockEngine = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine, id()).WillRepeatedly(Return(42));
    const HipdnnMiopenHandle dummyHandle = {};
    const MockGraph mockGraph;
    const MockEngineConfig mockEngineConfig;
    EXPECT_CALL(mockEngineConfig, engineId()).WillRepeatedly(Return(42));
    EXPECT_CALL(*mockEngine, getMaxWorkspaceSize(::testing::_, ::testing::_, ::testing::_))
        .WillOnce(Return(4096));

    manager.addEngine(std::move(mockEngine));

    const size_t workspaceSize
        = manager.getMaxWorkspaceSize(dummyHandle, mockGraph, mockEngineConfig);
    EXPECT_EQ(workspaceSize, 4096);
}

TEST(TestMiopenEngineManager, GetWorkspaceSizeThrowsOnInvalidEngineId)
{
    SKIP_IF_NO_DEVICES();

    const hipdnn_plugin_sdk::
        EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
            manager;
    const HipdnnMiopenHandle dummyHandle = {};
    const MockGraph mockGraph;
    const MockEngineConfig mockEngineConfig;
    EXPECT_CALL(mockEngineConfig, engineId()).WillRepeatedly(Return(999));

    EXPECT_THROW(manager.getMaxWorkspaceSize(dummyHandle, mockGraph, mockEngineConfig),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestMiopenEngineManager, InitializeExecutionContextCallsEngine)
{
    SKIP_IF_NO_DEVICES();

    auto mockEngine = std::make_unique<MockEngine>();
    EXPECT_CALL(*mockEngine, id()).WillRepeatedly(Return(7));
    EXPECT_CALL(*mockEngine,
                initializeExecutionContext(::testing::_, ::testing::_, ::testing::_, ::testing::_))
        .Times(1);

    hipdnn_plugin_sdk::EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
        manager;
    manager.addEngine(std::move(mockEngine));
    const HipdnnMiopenHandle dummyHandle = {};
    const MockGraph mockGraph;
    const MockEngineConfig mockEngineConfig;
    ON_CALL(mockEngineConfig, engineId()).WillByDefault(Return(7));
    EXPECT_CALL(mockEngineConfig, engineId()).Times(testing::AnyNumber()); // Uninteresting call
    MockHipdnnMiopenContext execCtx;

    manager.initializeExecutionContext(dummyHandle, mockGraph, mockEngineConfig, execCtx);
}

TEST(TestMiopenEngineManager, InitializeExecutionContextThrowsOnInvalidEngineId)
{
    SKIP_IF_NO_DEVICES();

    MockHipdnnMiopenContext execCtx;
    const hipdnn_plugin_sdk::
        EngineManager<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
            manager;
    const HipdnnMiopenHandle dummyHandle = {};
    const MockGraph mockGraph;
    const MockEngineConfig mockEngineConfig;

    EXPECT_CALL(mockEngineConfig, engineId()).Times(testing::AnyNumber()); // Uninteresting call
    EXPECT_THROW(
        manager.initializeExecutionContext(dummyHandle, mockGraph, mockEngineConfig, execCtx),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

// The real engine set: MIOpen's pooling forward is bit-reproducible (one thread per output, no
// atomics), so both the default and the deterministic engine take a ResampleFwd graph.
TEST(TestGpuMiopenContainer, DefaultAndDeterministicEnginesAcceptResampleFwd)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_data_sdk::utilities::MIOPEN_ENGINE_DETERMINISTIC_ID;
    using hipdnn_data_sdk::utilities::MIOPEN_ENGINE_ID;
    using hipdnn_flatbuffers_sdk::data_objects::PaddingMode;
    using hipdnn_flatbuffers_sdk::data_objects::ResampleMode;
    using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

    MiopenContainer container;
    HipdnnMiopenHandle handle;
    auto& manager = container.getEngineManager();

    for(const auto mode : {ResampleMode::MAXPOOL, ResampleMode::AVGPOOL_EXCLUDE_PADDING})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameResampleMode(mode));
        const auto fbb = createValidResampleFwdGraph(
            mode == ResampleMode::MAXPOOL ? std::optional<bool>(true) : std::nullopt,
            mode,
            mode == ResampleMode::MAXPOOL ? PaddingMode::NEG_INF_PAD : PaddingMode::ZERO_PAD);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        const auto applicable = manager.getApplicableEngineIds(handle, graph);
        EXPECT_THAT(applicable, ::testing::Contains(MIOPEN_ENGINE_ID));
        EXPECT_THAT(applicable, ::testing::Contains(MIOPEN_ENGINE_DETERMINISTIC_ID));
    }
}

TEST(TestGpuMiopenContainer, DefaultAndDeterministicEnginesAcceptRMSNormFwd)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_data_sdk::utilities::MIOPEN_ENGINE_DETERMINISTIC_ID;
    using hipdnn_data_sdk::utilities::MIOPEN_ENGINE_ID;
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;
    using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

    MiopenContainer container;
    HipdnnMiopenHandle handle;
    const RMSNormFwdGraphSpec inference;
    RMSNormFwdGraphSpec training;
    training.phase = NormFwdPhase::TRAINING;
    training.invRms = RMSNormTensorSpec{5, DataType::FLOAT, {2, 1, 1, 1}};

    for(const auto& spec : {inference, training})
    {
        const auto builder = createRMSNormFwdGraph(spec);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        const auto ids = container.getEngineManager().getApplicableEngineIds(handle, graph);
        EXPECT_THAT(ids, ::testing::Contains(MIOPEN_ENGINE_ID));
        EXPECT_THAT(ids, ::testing::Contains(MIOPEN_ENGINE_DETERMINISTIC_ID));
    }
}
