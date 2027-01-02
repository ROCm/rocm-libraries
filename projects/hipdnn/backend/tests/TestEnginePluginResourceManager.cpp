// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "FinishesWithin.hpp"
#include "HipdnnException.hpp"
#include "PlatformUtils.hpp"
#include "ScopedBackendWarningCapture.hpp"
#include "TestPluginConstants.hpp"
#include "descriptors/BackendDescriptor.hpp"
#include "descriptors/DescriptorFactory.hpp"
#include "descriptors/DescriptorTestUtils.hpp"
#include "descriptors/ExecutionPlanDescriptor.hpp"
#include "descriptors/FlatbufferTestUtils.hpp"
#include "descriptors/GraphDescriptor.hpp"
#include "descriptors/TestMacros.hpp"
#include "descriptors/VariantDescriptor.hpp"
#include "descriptors/mocks/MockDescriptor.hpp"
#include "descriptors/mocks/MockEnginePluginResourceManager.hpp"
#include "logging/Logging.hpp"
#include "plugin/EnginePluginManager.hpp"
#include "plugin/EnginePluginResourceManager.hpp"
#include "plugin/SharedLibrary.hpp"
#include "plugins/codegen_fixture/CodegenFixturePlugin.hpp"
#include "plugins/mocks/MockEnginePlugin.hpp"
#include "plugins/mocks/MockEnginePluginManager.hpp"
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_prediction_generated.h>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <hipdnn_plugin_sdk/engine_api_version.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;
using namespace hipdnn_backend::test_utilities;
using namespace ::testing;

TEST(TestEnginePluginResourceManager, PluginLoading)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};

    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));

    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);
    }
}

class TestEnginePredictionTransport : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _plugin = std::make_shared<NiceMock<MockEnginePlugin>>();
        _plugins.push_back(_plugin);
        _manager = std::make_shared<NiceMock<MockEnginePluginManager>>();
        ON_CALL(*_manager, getPlugins()).WillByDefault(ReturnRef(_plugins));
        ON_CALL(*_plugin, createHandle()).WillByDefault(Return(_handle));
        ON_CALL(*_plugin, getAllEngineIds()).WillByDefault(Return(std::vector<int64_t>{100}));
        _resources = std::make_unique<EnginePluginResourceManager>(_manager);
        ON_CALL(*_plugin, getPrediction(_, _, _, _, _, _))
            .WillByDefault([this](hipdnnEnginePluginHandle_t,
                                  const hipdnnPluginConstData_t*,
                                  const hipdnnPluginConstData_t*,
                                  hipdnnEnginePredictionKind_t,
                                  bool,
                                  hipdnnPluginConstData_t* out) {
                _response.Clear();
                _response.Finish(hipdnn_flatbuffers_sdk::data_objects::EnginePrediction::Pack(
                    _response, &_prediction));
                *out = {_response.GetBufferPointer(), _response.GetSize()};
                return true;
            });
        _prediction.engine_id = 100;
        _prediction.status = hipdnn_flatbuffers_sdk::data_objects::PredictionStatus::AVAILABLE;
        _prediction.value = 10.0;
        _prediction.metric = "tflops";
        _prediction.uhd_id = "b29341f4-7a55-4b9b-b9a2-8cb3cac13368";
        _config.engine_id = 100;
    }

    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT query(hipdnnEnginePredictionKind_t kind
                                                                  = HIPDNN_ENGINE_PREDICTION_ENGINE)
    {
        flatbuffers::FlatBufferBuilder configBytes;
        configBytes.Finish(
            hipdnn_flatbuffers_sdk::data_objects::EngineConfig::Pack(configBytes, &_config));
        const auto graphBytes = createValidGraph();
        return _resources->getEnginePrediction(
            {configBytes.GetBufferPointer(), configBytes.GetSize()},
            {graphBytes.GetBufferPointer(), graphBytes.GetSize()},
            kind);
    }

    std::shared_ptr<NiceMock<MockEnginePlugin>> _plugin;
    std::vector<std::shared_ptr<EnginePlugin>> _plugins;
    std::shared_ptr<NiceMock<MockEnginePluginManager>> _manager;
    std::unique_ptr<EnginePluginResourceManager> _resources;
    hipdnnEnginePluginHandle_t _handle = hipdnnEnginePluginHandle_t(0xdeadbeef);
    flatbuffers::FlatBufferBuilder _response;
    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT _prediction;
    hipdnn_flatbuffers_sdk::data_objects::EngineConfigT _config;
};

TEST_F(TestEnginePredictionTransport, NonfiniteEstimateCannotRankAnEngine)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    _prediction.value = std::numeric_limits<double>::infinity();
    const auto result = query();
    EXPECT_EQ(result.status, fb::PredictionStatus::INVALID);
    EXPECT_EQ(result.engine_config, nullptr);
}

TEST_F(TestEnginePredictionTransport, RejectsConfigurationThatChangesWorkspaceConstraint)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    auto knob = std::make_unique<fb::KnobSettingT>();
    knob->knob_id = "global.workspace_size_limit";
    fb::IntValueT limit;
    limit.value = 1024;
    knob->value.Set(limit);
    _config.knobs.push_back(std::move(knob));
    _prediction.kind = fb::PredictionKind::CONFIGURATION;
    _prediction.engine_config = std::make_unique<fb::EngineConfigT>(_config);
    ASSERT_EQ(query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION).status,
              fb::PredictionStatus::AVAILABLE);

    _prediction.engine_config->knobs.front()->value.AsIntValue()->value = 2048;
    const auto result = query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION);
    EXPECT_EQ(result.status, fb::PredictionStatus::INVALID);
    EXPECT_EQ(result.engine_config, nullptr);
}

// RFC 0019 §11.4: invalid whatever its status, and still named by the requested metric.
TEST_F(TestEnginePredictionTransport, AnswerInAnotherMetricIsInvalid)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    _prediction.metric = "time";
    auto result = query();
    EXPECT_EQ(result.status, fb::PredictionStatus::INVALID);
    EXPECT_EQ(result.metric, "tflops");

    _prediction.status = fb::PredictionStatus::UNAVAILABLE;
    EXPECT_EQ(query().status, fb::PredictionStatus::INVALID);
    _prediction.metric.clear();
    EXPECT_EQ(query().status, fb::PredictionStatus::INVALID);

    _prediction.metric = "tflops";
    result = query();
    EXPECT_EQ(result.status, fb::PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(result.metric, "tflops");
}

// Zero is never a legal value: a 0 throughput means "no measurement" on the kernel path.
TEST_F(TestEnginePredictionTransport, AvailableValueIsValidatedByTheRequestedMetric)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    _prediction.value = 0.0;
    EXPECT_EQ(query().status, fb::PredictionStatus::INVALID);

    _config.ranking_metric = "time";
    _prediction.metric = "time";
    EXPECT_EQ(query().status, fb::PredictionStatus::INVALID);
    _prediction.value = 2.5;
    const auto result = query();
    EXPECT_EQ(result.status, fb::PredictionStatus::AVAILABLE);
    EXPECT_EQ(result.metric, "time");
    EXPECT_DOUBLE_EQ(result.value, 2.5);
}

TEST_F(TestEnginePredictionTransport, UnregisteredRequestedMetricIsRefusedBeforeThePlugin)
{
    _config.ranking_metric = "flops";
    EXPECT_CALL(*_plugin, getPrediction(_, _, _, _, _, _)).Times(0);
    ASSERT_THROW_HIPDNN_STATUS(query(), HIPDNN_STATUS_BAD_PARAM);
}

// A configuration the plugin says it selected by another metric is refused.
TEST_F(TestEnginePredictionTransport, SelectedConfigurationCarriesTheRequestedMetric)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    _config.ranking_metric = "time";
    _prediction.metric = "time";
    _prediction.kind = fb::PredictionKind::CONFIGURATION;
    _prediction.engine_config = std::make_unique<fb::EngineConfigT>();
    _prediction.engine_config->engine_id = 100;
    const auto result = query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION);
    ASSERT_EQ(result.status, fb::PredictionStatus::AVAILABLE);
    ASSERT_NE(result.engine_config, nullptr);
    EXPECT_EQ(result.engine_config->ranking_metric, "time");

    _prediction.engine_config->ranking_metric = "tflops";
    EXPECT_EQ(query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION).status, fb::PredictionStatus::INVALID);
}

// A measured configuration value names no UHD (RFC 0019 §5 step 9); an engine-level
// estimate must name one.
TEST_F(TestEnginePredictionTransport, MeasuredConfigurationNeedsNoUhdButEngineEstimateDoes)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    _config.ranking_metric = "time";
    _prediction.metric = "time";
    _prediction.value = 1.0;
    _prediction.uhd_id.clear();

    EXPECT_EQ(query().status, fb::PredictionStatus::INVALID);

    _prediction.kind = fb::PredictionKind::CONFIGURATION;
    _prediction.engine_config = std::make_unique<fb::EngineConfigT>();
    _prediction.engine_config->engine_id = 100;
    const auto result = query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION);
    ASSERT_EQ(result.status, fb::PredictionStatus::AVAILABLE);
    EXPECT_DOUBLE_EQ(result.value, 1.0);
    EXPECT_TRUE(result.uhd_id.empty());
    ASSERT_NE(result.engine_config, nullptr);
    EXPECT_EQ(result.engine_config->engine_id, 100);

    _prediction.value = 0.0;
    EXPECT_EQ(query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION).status, fb::PredictionStatus::INVALID);
}

// A KnobSetting tagged with no payload table passes VerifyBuffer; the host must refuse it
// before UnPackTo() dereferences the missing payload.
TEST_F(TestEnginePredictionTransport, KnobTaggedWithoutItsValueIsInvalidNotUnpacked)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    for(const auto tag :
        {fb::KnobValue::IntValue, fb::KnobValue::FloatValue, fb::KnobValue::StringValue})
    {
        SCOPED_TRACE(fb::EnumNameKnobValue(tag));
        ON_CALL(*_plugin, getPrediction(_, _, _, _, _, _))
            .WillByDefault([this, tag](hipdnnEnginePluginHandle_t,
                                       const hipdnnPluginConstData_t*,
                                       const hipdnnPluginConstData_t*,
                                       hipdnnEnginePredictionKind_t,
                                       bool,
                                       hipdnnPluginConstData_t* out) {
                _response.Clear();
                // Offset 0 for the payload: the builder omits the field, leaving the tag.
                const std::vector<flatbuffers::Offset<fb::KnobSetting>> knobs{
                    fb::CreateKnobSettingDirect(_response, "test.knob", tag, 0)};
                const auto config = fb::CreateEngineConfigDirect(_response, 100, &knobs);
                _response.Finish(fb::CreateEnginePredictionDirect(_response,
                                                                  100,
                                                                  fb::PredictionKind::CONFIGURATION,
                                                                  fb::PredictionStatus::AVAILABLE,
                                                                  10.0,
                                                                  _prediction.uhd_id.c_str(),
                                                                  nullptr,
                                                                  config,
                                                                  nullptr,
                                                                  nullptr,
                                                                  "tflops"));
                *out = {_response.GetBufferPointer(), _response.GetSize()};
                return true;
            });

        const auto result = query(HIPDNN_ENGINE_PREDICTION_CONFIGURATION);

        // The precondition that makes this a host-side obligation: the buffer verifies.
        flatbuffers::Verifier verifier(_response.GetBufferPointer(), _response.GetSize());
        ASSERT_TRUE(verifier.VerifyBuffer<fb::EnginePrediction>());
        EXPECT_EQ(result.status, fb::PredictionStatus::INVALID);
        EXPECT_EQ(result.engine_config, nullptr);
    }
}

TEST(TestEngineDetailsWrapper, DestroysPluginDetailsWhenFlatbufferVerificationFails)
{
    const auto resourceManager = std::make_shared<MockEnginePluginResourceManager>();
    std::array<uint8_t, 4> malformedBytes{1, 2, 3, 4};
    hipdnnPluginConstData_t returnedDetails{malformedBytes.data(), malformedBytes.size()};

    EXPECT_CALL(*resourceManager, getEngineDetails(100, nullptr, _))
        .WillOnce([&returnedDetails](
                      int64_t, const GraphDescriptor*, hipdnnPluginConstData_t* engineDetails) {
            *engineDetails = returnedDetails;
        });
    EXPECT_CALL(*resourceManager, destroyEngineDetails(100, _))
        .WillOnce([](int64_t, hipdnnPluginConstData_t* engineDetails) {
            EXPECT_NE(engineDetails, nullptr);
            EXPECT_NE(engineDetails->ptr, nullptr);
            EXPECT_EQ(engineDetails->size, 4u);
        });

    ASSERT_THROW_HIPDNN_STATUS(EngineDetailsWrapper(resourceManager, 100, nullptr),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST(TestEngineDetailsWrapper, MoveAssignmentDestroysDestinationDetailsAndTransfersSourceDetails)
{
    const auto resourceManager = std::make_shared<MockEnginePluginResourceManager>();
    const auto detailsA = createValidEngineDetails(100);
    const auto detailsB = createValidEngineDetails(200);
    hipdnnPluginConstData_t returnedDetailsA{detailsA.GetBufferPointer(), detailsA.GetSize()};
    hipdnnPluginConstData_t returnedDetailsB{detailsB.GetBufferPointer(), detailsB.GetSize()};

    EXPECT_CALL(*resourceManager, getEngineDetails(100, nullptr, _))
        .WillOnce([&returnedDetailsA](
                      int64_t, const GraphDescriptor*, hipdnnPluginConstData_t* engineDetails) {
            *engineDetails = returnedDetailsA;
        });
    EXPECT_CALL(*resourceManager, getEngineDetails(200, nullptr, _))
        .WillOnce([&returnedDetailsB](
                      int64_t, const GraphDescriptor*, hipdnnPluginConstData_t* engineDetails) {
            *engineDetails = returnedDetailsB;
        });

    bool destroyedA = false;
    bool destroyedB = false;

    {
        EngineDetailsWrapper destination(resourceManager, 100, nullptr);
        EngineDetailsWrapper source(resourceManager, 200, nullptr);

        EXPECT_CALL(*resourceManager, destroyEngineDetails(100, _))
            .WillOnce(
                [&destroyedA, &returnedDetailsA](int64_t, hipdnnPluginConstData_t* engineDetails) {
                    destroyedA = true;
                    EXPECT_EQ(engineDetails->ptr, returnedDetailsA.ptr);
                    EXPECT_EQ(engineDetails->size, returnedDetailsA.size);
                });
        EXPECT_CALL(*resourceManager, destroyEngineDetails(200, _)).Times(0);

        destination = std::move(source);

        EXPECT_TRUE(destroyedA);
        Mock::VerifyAndClearExpectations(resourceManager.get());

        EXPECT_CALL(*resourceManager, destroyEngineDetails(200, _))
            .WillOnce(
                [&destroyedB, &returnedDetailsB](int64_t, hipdnnPluginConstData_t* engineDetails) {
                    destroyedB = true;
                    EXPECT_EQ(engineDetails->ptr, returnedDetailsB.ptr);
                    EXPECT_EQ(engineDetails->size, returnedDetailsB.size);
                });
    }

    EXPECT_TRUE(destroyedB);
}

TEST(TestEngineExecutionContextWrapper,
     MoveAssignmentDestroysDestinationContextAndTransfersSourceContext)
{
    const auto resourceManager = std::make_shared<MockEnginePluginResourceManager>();
    auto contextA = hipdnnEnginePluginExecutionContext_t(0xaaaaaaaa);
    auto contextB = hipdnnEnginePluginExecutionContext_t(0xbbbbbbbb);
    const hipdnnPluginConstData_t fakeEngineConfig{reinterpret_cast<const void*>("fake_config"),
                                                   11};

    EXPECT_CALL(*resourceManager, createExecutionContext(100, &fakeEngineConfig, nullptr))
        .WillOnce(::testing::Return(contextA));
    EXPECT_CALL(*resourceManager, createExecutionContext(200, &fakeEngineConfig, nullptr))
        .WillOnce(::testing::Return(contextB));

    bool destroyedA = false;
    bool destroyedB = false;

    {
        EngineExecutionContextWrapper destination(resourceManager, 100, &fakeEngineConfig, nullptr);
        EngineExecutionContextWrapper source(resourceManager, 200, &fakeEngineConfig, nullptr);

        EXPECT_CALL(*resourceManager, destroyExecutionContext(100, contextA))
            .WillOnce([&destroyedA](int64_t, hipdnnEnginePluginExecutionContext_t) {
                destroyedA = true;
            });
        EXPECT_CALL(*resourceManager, destroyExecutionContext(200, contextB)).Times(0);

        destination = std::move(source);

        EXPECT_TRUE(destroyedA);
        Mock::VerifyAndClearExpectations(resourceManager.get());

        EXPECT_CALL(*resourceManager, destroyExecutionContext(200, contextB))
            .WillOnce([&destroyedB](int64_t, hipdnnEnginePluginExecutionContext_t) {
                destroyedB = true;
            });
    }

    EXPECT_TRUE(destroyedB);
}

TEST(TestEnginePluginResourceManager, SetStream)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};

    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));

    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(*mockPlugin,
                setStream(hipdnnEnginePluginHandle_t(0xdeadbeef), hipStream_t(0x12345678)));

    EXPECT_CALL(*mockPlugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        resourceManager.setStream(hipStream_t(0x12345678));
    }
}

TEST(TestEnginePluginResourceManager, StaticPluginPathManagementSetAndGetSinglePath)
{
    std::vector<std::filesystem::path> pluginPaths = {"/test/plugin/path"};

    EnginePluginResourceManager::setPluginPaths(pluginPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const auto retrievedPaths = EnginePluginResourceManager::getPluginPaths();

    const std::set<std::filesystem::path> expectedPaths(pluginPaths.begin(), pluginPaths.end());
    EXPECT_EQ(retrievedPaths, expectedPaths);
}

TEST(TestEnginePluginResourceManager, StaticPluginPathManagementSetAndGetMultiplePaths)
{
    std::vector<std::filesystem::path> pluginPaths
        = {"/test/plugin/path1", "/test/plugin/path2", "/test/plugin/path3"};

    EnginePluginResourceManager::setPluginPaths(pluginPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const auto retrievedPaths = EnginePluginResourceManager::getPluginPaths();

    const std::set<std::filesystem::path> expectedPaths(pluginPaths.begin(), pluginPaths.end());
    EXPECT_EQ(retrievedPaths, expectedPaths);
}

TEST(TestEnginePluginResourceManager, StaticPluginPathManagementAdditiveLoadingMode)
{
    const std::vector<std::filesystem::path> initialPaths = {"/test/path1"};
    EnginePluginResourceManager::setPluginPaths(initialPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const std::vector<std::filesystem::path> additionalPaths = {"/test/path2", "/test/path3"};
    EnginePluginResourceManager::setPluginPaths(additionalPaths, HIPDNN_PLUGIN_LOADING_ADDITIVE);

    const auto retrievedPaths = EnginePluginResourceManager::getPluginPaths();

    const std::set<std::filesystem::path> expectedPaths
        = {"/test/path1", "/test/path2", "/test/path3"};
    EXPECT_EQ(retrievedPaths, expectedPaths);
}

TEST(TestEnginePluginResourceManager, StaticPluginPathManagementAbsoluteLoadingModeReplacesExisting)
{
    const std::vector<std::filesystem::path> initialPaths = {"/test/path1", "/test/path2"};
    EnginePluginResourceManager::setPluginPaths(initialPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    std::vector<std::filesystem::path> newPaths = {"/test/path3", "/test/path4"};
    EnginePluginResourceManager::setPluginPaths(newPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto retrievedPaths = EnginePluginResourceManager::getPluginPaths();

    const std::set<std::filesystem::path> expectedPaths(newPaths.begin(), newPaths.end());
    EXPECT_EQ(retrievedPaths, expectedPaths);
}

TEST(TestEnginePluginResourceManager, StaticPluginPathManagementEmptyPathsClearing)
{
    const std::vector<std::filesystem::path> pluginPaths = {"/test/path1", "/test/path2"};
    EnginePluginResourceManager::setPluginPaths(pluginPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const std::vector<std::filesystem::path> emptyPaths;
    EnginePluginResourceManager::setPluginPaths(emptyPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto retrievedPaths = EnginePluginResourceManager::getPluginPaths();
    EXPECT_TRUE(retrievedPaths.empty());
}

TEST(TestEnginePluginResourceManager, MoveConstructor)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, setStream(hipdnnEnginePluginHandle_t(0xdeadbeef), nullptr));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EnginePluginResourceManager rm1(pluginManager);

    const EnginePluginResourceManager rm2 = std::move(rm1);

    EXPECT_NO_THROW(rm2.setStream(nullptr));
}

TEST(TestEnginePluginResourceManager, MoveAssignment)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin1 = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> mockPlugin2 = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins1{mockPlugin1};
    std::vector<std::shared_ptr<EnginePlugin>> plugins2{mockPlugin2};
    const std::shared_ptr<MockEnginePluginManager> pluginManager1
        = std::make_shared<MockEnginePluginManager>();
    const std::shared_ptr<MockEnginePluginManager> pluginManager2
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager1, getPlugins()).WillOnce(::testing::ReturnRef(plugins1));
    EXPECT_CALL(*mockPlugin1, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin1, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin1, setStream(hipdnnEnginePluginHandle_t(0xdeadbeef), nullptr));
    EXPECT_CALL(*mockPlugin1, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*pluginManager2, getPlugins()).WillOnce(::testing::ReturnRef(plugins2));
    EXPECT_CALL(*mockPlugin2, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xcafebabe)));
    EXPECT_CALL(*mockPlugin2, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{200}));
    EXPECT_CALL(*mockPlugin2, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xcafebabe))))
        .Times(testing::AtMost(1));

    EnginePluginResourceManager rm1(pluginManager1);
    EnginePluginResourceManager rm2(pluginManager2);

    rm2 = std::move(rm1);

    EXPECT_NO_THROW(rm2.setStream(nullptr));
}

TEST(TestEnginePluginResourceManager, SelfMoveAssignment)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101}));
    EXPECT_CALL(*mockPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));

    EXPECT_CALL(*mockPlugin, setStream(hipdnnEnginePluginHandle_t(0xdeadbeef), nullptr)).Times(2);

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    EXPECT_CALL(*mockPlugin,
                getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), testing::_))
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101}));

    std::set<std::filesystem::path> expectedPluginFiles = {"/path/to/plugin.so"};
    EXPECT_CALL(*pluginManager, getLoadedPluginFiles())
        .WillOnce(::testing::ReturnRef(expectedPluginFiles));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EnginePluginResourceManager rm(pluginManager);

    EXPECT_NO_THROW(rm.setStream(nullptr));

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wself-move"
    rm = std::move(rm);
#pragma clang diagnostic pop

    EXPECT_NO_THROW(rm.setStream(nullptr));

    auto engineIds = rm.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_EQ(engineIds.size(), 2);
    EXPECT_EQ(engineIds[0], 100);
    EXPECT_EQ(engineIds[1], 101);

    size_t numPlugins = 0;
    size_t maxStringLen = 0;
    EXPECT_NO_THROW(rm.getLoadedPluginFiles(&numPlugins, nullptr, &maxStringLen));
    EXPECT_EQ(numPlugins, 1);
    EXPECT_GT(maxStringLen, 0);
}

TEST(TestEnginePluginResourceManager, RapidCreationDestruction)
{
    const int numIterations = 100;

    for(int i = 0; i < numIterations; ++i)
    {
        const auto pluginManager = std::make_shared<MockEnginePluginManager>();
        const auto mockPlugin = std::make_shared<MockEnginePlugin>();
        std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};

        EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
        EXPECT_CALL(*mockPlugin, createHandle())
            .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
        EXPECT_CALL(*mockPlugin, getAllEngineIds())
            .WillOnce(::testing::Return(std::vector<int64_t>{100}));
        EXPECT_CALL(*mockPlugin,
                    destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

        {
            const EnginePluginResourceManager rm(pluginManager);
        }
    }
}

TEST(TestEnginePluginResourceManager, ConcurrentCreationAndPublicMethods)
{
    const size_t numThreads = 4;
    const size_t managersPerThread = 10;
    std::vector<std::thread> threads;
    std::vector<std::vector<std::shared_ptr<EnginePluginResourceManager>>> allManagers(numThreads);
    std::vector<std::vector<std::shared_ptr<MockEnginePluginManager>>> allPluginManagers(
        numThreads);
    std::vector<std::vector<std::shared_ptr<MockEnginePlugin>>> allMockPlugins(numThreads);
    std::vector<std::vector<std::vector<std::shared_ptr<EnginePlugin>>>> allPlugins(numThreads);
    std::atomic<size_t> successfulCreations{0};

    threads.reserve(numThreads);

    for(size_t t = 0; t < numThreads; ++t)
    {
        allManagers[t].reserve(managersPerThread);
        allPluginManagers[t].reserve(managersPerThread);
        allMockPlugins[t].reserve(managersPerThread);
        allPlugins[t].reserve(managersPerThread);
    }

    for(size_t t = 0; t < numThreads; ++t)
    {
        threads.emplace_back([t,
                              &allManagers,
                              &allPluginManagers,
                              &allMockPlugins,
                              &allPlugins,
                              &successfulCreations]() {
            for(size_t i = 0; i < managersPerThread; ++i)
            {
                const auto pluginManager = std::make_shared<MockEnginePluginManager>();
                const auto mockPlugin = std::make_shared<MockEnginePlugin>();
                const std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};

                allPluginManagers[t].push_back(pluginManager);
                allMockPlugins[t].push_back(mockPlugin);
                allPlugins[t].push_back(plugins);

                EXPECT_CALL(*pluginManager, getPlugins())
                    .WillOnce(::testing::ReturnRef(allPlugins[t][i]));
                EXPECT_CALL(*mockPlugin, createHandle())
                    .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
                EXPECT_CALL(*mockPlugin, getAllEngineIds())
                    .WillOnce(::testing::Return(
                        std::vector<int64_t>{static_cast<int64_t>(100 + (t * 1000) + i)}));
                EXPECT_CALL(*mockPlugin,
                            setStream(hipdnnEnginePluginHandle_t(0xdeadbeef), nullptr));
                EXPECT_CALL(*mockPlugin,
                            destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

                allManagers[t].push_back(
                    std::make_shared<EnginePluginResourceManager>(pluginManager));
                successfulCreations++;

                EXPECT_NO_THROW(allManagers[t].back()->setStream(nullptr));
            }
        });
    }

    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(successfulCreations.load(), numThreads * managersPerThread);

    allManagers.clear();
}

TEST(TestEnginePluginResourceManager, GetApplicableEngineIdsNullGraphDescriptor)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(resourceManager.getApplicableEngineIds(nullptr),
                                   HIPDNN_STATUS_INTERNAL_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, SetNullStream)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, setStream(hipdnnEnginePluginHandle_t(0xdeadbeef), nullptr));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        EXPECT_NO_THROW(resourceManager.setStream(nullptr));
    }
}

TEST(TestEnginePluginResourceManager, GetApplicableEngineIdsWithLoadedPlugin)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData = {
        reinterpret_cast<const void*>("fake_graph_data"),
        15 // length of "fake_graph_data"
    };

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));

    EXPECT_CALL(*mockPlugin,
                getApplicableEngineIds(
                    hipdnnEnginePluginHandle_t(0xdeadbeef),
                    testing::Pointee(testing::AllOf(
                        testing::Field(&hipdnnPluginConstData_t::ptr, fakeSerializedData.ptr),
                        testing::Field(&hipdnnPluginConstData_t::size, fakeSerializedData.size)))))
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);

        EXPECT_EQ(engineIds.size(), 3);
        EXPECT_EQ(engineIds[0], 100);
        EXPECT_EQ(engineIds[1], 101);
        EXPECT_EQ(engineIds[2], 102);
    }
}

TEST(TestEnginePluginResourceManager, GetWorkspaceSize)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeEngineConfig = {
        reinterpret_cast<const void*>("fake_config"),
        11 // length of "fake_config"
    };
    const hipdnnPluginConstData_t fakeSerializedData = {
        reinterpret_cast<const void*>("fake_graph_data"),
        15 // length of "fake_graph_data"
    };

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));

    EXPECT_CALL(*mockPlugin,
                getWorkspaceSize(
                    hipdnnEnginePluginHandle_t(0xdeadbeef),
                    testing::Pointee(testing::AllOf(
                        testing::Field(&hipdnnPluginConstData_t::ptr, fakeEngineConfig.ptr),
                        testing::Field(&hipdnnPluginConstData_t::size, fakeEngineConfig.size))),
                    testing::Pointee(testing::AllOf(
                        testing::Field(&hipdnnPluginConstData_t::ptr, fakeSerializedData.ptr),
                        testing::Field(&hipdnnPluginConstData_t::size, fakeSerializedData.size)))))
        .WillOnce(::testing::Return(size_t(8192)));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        const auto workspaceSize
            = resourceManager.getWorkspaceSize(100, &fakeEngineConfig, &mockGraphDesc);

        EXPECT_EQ(workspaceSize, 8192);
    }
}

TEST(TestEnginePluginResourceManager, GetWorkspaceSizeFromExecutionContext)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(reinterpret_cast<hipdnnEnginePluginHandle_t>(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, getWorkspaceSize(_, _)).WillOnce(::testing::Return(size_t(4096)));
    EXPECT_CALL(*mockPlugin, destroyHandle(_));

    const EnginePluginResourceManager resourceManager(pluginManager);

    const auto workspaceSize = resourceManager.getWorkspaceSize(
        100, reinterpret_cast<hipdnnEnginePluginExecutionContext_t>(0x12345678));
    EXPECT_EQ(workspaceSize, 4096);
}

TEST(TestEnginePluginResourceManager, GetEngineDetails)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData = {
        reinterpret_cast<const void*>("fake_graph_data"),
        15 // length of "fake_graph_data"
    };

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));

    EXPECT_CALL(
        *mockPlugin,
        getEngineDetails(hipdnnEnginePluginHandle_t(0xdeadbeef),
                         int64_t(100), // engineId
                         testing::Pointee(testing::AllOf(
                             testing::Field(&hipdnnPluginConstData_t::ptr, fakeSerializedData.ptr),
                             testing::Field(&hipdnnPluginConstData_t::size,
                                            fakeSerializedData.size))), // opGraph
                         testing::_ // output engineDetails
                         ))
        .WillOnce(testing::Invoke([](hipdnnEnginePluginHandle_t,
                                     int64_t engineId,
                                     const hipdnnPluginConstData_t*,
                                     hipdnnPluginConstData_t* output) {
            // Create valid flatbuffer engine details
            static const auto s_builder = createValidEngineDetails(engineId);
            output->ptr = s_builder.GetBufferPointer();
            output->size = s_builder.GetSize();
        }));

    EXPECT_CALL(*mockPlugin,
                destroyEngineDetails(hipdnnEnginePluginHandle_t(0xdeadbeef), testing::_));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        EnginePluginResourceManager resourceManager(pluginManager);

        // Test getEngineDetails functionality with valid flatbuffer data
        const auto engineDetails = EnginePluginResourceManager::getEngineDetails(
            std::make_shared<EnginePluginResourceManager>(std::move(resourceManager)),
            100,
            &mockGraphDesc);

        // Verify that we got valid engine details
        EXPECT_NE(engineDetails, nullptr);
        EXPECT_NE(engineDetails->get(), nullptr);
        EXPECT_EQ(engineDetails->get()->engine_id(), 100);
    }
}

TEST(TestEnginePluginResourceManager, CreateExecutionContext)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeEngineConfig = {
        reinterpret_cast<const void*>("fake_config"),
        11 // length of "fake_config"
    };
    const hipdnnPluginConstData_t fakeSerializedData = {
        reinterpret_cast<const void*>("fake_graph_data"),
        15 // length of "fake_graph_data"
    };

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));

    EXPECT_CALL(*mockPlugin,
                createExecutionContext(
                    hipdnnEnginePluginHandle_t(0xdeadbeef),
                    testing::Pointee(testing::AllOf(
                        testing::Field(&hipdnnPluginConstData_t::ptr, fakeEngineConfig.ptr),
                        testing::Field(&hipdnnPluginConstData_t::size, fakeEngineConfig.size))),
                    testing::Pointee(testing::AllOf(
                        testing::Field(&hipdnnPluginConstData_t::ptr, fakeSerializedData.ptr),
                        testing::Field(&hipdnnPluginConstData_t::size, fakeSerializedData.size)))))
        .WillOnce(::testing::Return(hipdnnEnginePluginExecutionContext_t(0xcafebabe)));

    EXPECT_CALL(*mockPlugin,
                destroyExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                        hipdnnEnginePluginExecutionContext_t(0xcafebabe)));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        EnginePluginResourceManager resourceManager(pluginManager);

        const auto executionContext = EnginePluginResourceManager::createExecutionContext(
            std::make_shared<EnginePluginResourceManager>(std::move(resourceManager)),
            100,
            &fakeEngineConfig,
            &mockGraphDesc);

        EXPECT_NE(executionContext, nullptr);
        EXPECT_NE(executionContext->get(), nullptr);
    }
}

TEST(TestEnginePluginResourceManager, CreateExecutionContextWithInvalidEngineId)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeEngineConfig = {
        reinterpret_cast<const void*>("fake_config"),
        11 // length of "fake_config"
    };

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));

    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        EnginePluginResourceManager resourceManager(pluginManager);

        // Try to create execution context with an invalid engine ID (999 is not in the list)
        ASSERT_THROW_HIPDNN_STATUS(
            EnginePluginResourceManager::createExecutionContext(
                std::make_shared<EnginePluginResourceManager>(std::move(resourceManager)),
                999, // Invalid engine ID
                &fakeEngineConfig,
                &mockGraphDesc),
            HIPDNN_STATUS_INTERNAL_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, ExecuteOpGraphWithNullParameters)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(resourceManager.executeOpGraph(nullptr, nullptr),
                                   HIPDNN_STATUS_INTERNAL_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, SerializeExecutionContextFailsForUnsupportedPlugin)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    std::vector<uint8_t> serializedContext;

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin,
                serializeExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                          hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                                          _))
        .WillOnce(::testing::Throw(
            HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                            "Engine plugin does not support execution context serialization")));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.serializeExecutionContext(
                100, hipdnnEnginePluginExecutionContext_t(0xcafebabe), serializedContext),
            HIPDNN_STATUS_NOT_SUPPORTED);
    }
}

TEST(TestEnginePluginResourceManager, SerializeExecutionContextRejectsNullPluginPayload)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    std::vector<uint8_t> serializedContext;

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin,
                serializeExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                          hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                                          _))
        .WillOnce([](hipdnnEnginePluginHandle_t,
                     hipdnnEnginePluginExecutionContext_t,
                     hipdnnPluginConstData_t* serializedContext) {
            *serializedContext = hipdnnPluginConstData_t{nullptr, 4};
        });
    EXPECT_CALL(*mockPlugin,
                destroySerializedExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef), _));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.serializeExecutionContext(
                100, hipdnnEnginePluginExecutionContext_t(0xcafebabe), serializedContext),
            HIPDNN_STATUS_PLUGIN_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, SerializeExecutionContextRejectsEmptyPluginPayload)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const std::array<uint8_t, 1> payloadBytes{9};
    std::vector<uint8_t> serializedContext;

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin,
                serializeExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                          hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                                          _))
        .WillOnce([&payloadBytes](hipdnnEnginePluginHandle_t,
                                  hipdnnEnginePluginExecutionContext_t,
                                  hipdnnPluginConstData_t* serializedContext) {
            *serializedContext = hipdnnPluginConstData_t{payloadBytes.data(), 0};
        });
    EXPECT_CALL(*mockPlugin,
                destroySerializedExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef), _));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.serializeExecutionContext(
                100, hipdnnEnginePluginExecutionContext_t(0xcafebabe), serializedContext),
            HIPDNN_STATUS_PLUGIN_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, SerializeExecutionContextCopiesPluginPayload)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const std::array<uint8_t, 4> payloadBytes{9, 8, 7, 6};
    std::vector<uint8_t> serializedContext;

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin,
                serializeExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                          hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                                          _))
        .WillOnce([&payloadBytes](hipdnnEnginePluginHandle_t,
                                  hipdnnEnginePluginExecutionContext_t,
                                  hipdnnPluginConstData_t* serializedContext) {
            *serializedContext = hipdnnPluginConstData_t{payloadBytes.data(), payloadBytes.size()};
        });
    EXPECT_CALL(*mockPlugin,
                destroySerializedExecutionContext(hipdnnEnginePluginHandle_t(0xdeadbeef), _));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_NO_THROW(resourceManager.serializeExecutionContext(
            100, hipdnnEnginePluginExecutionContext_t(0xcafebabe), serializedContext));
    }

    ASSERT_EQ(serializedContext, std::vector<uint8_t>(payloadBytes.begin(), payloadBytes.end()));
}

TEST(TestEnginePluginResourceManager, SerializeExecutionContextRejectsInvalidInputs)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    std::vector<uint8_t> serializedContext;

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.serializeExecutionContext(100, nullptr, serializedContext),
            HIPDNN_STATUS_BAD_PARAM);
        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.serializeExecutionContext(
                101, hipdnnEnginePluginExecutionContext_t(0xcafebabe), serializedContext),
            HIPDNN_STATUS_INTERNAL_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, CreateExecutionContextFromSerializedFailsForUnsupportedPlugin)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const std::array<uint8_t, 3> serializedContextBytes{4, 5, 6};
    const hipdnnPluginConstData_t serializedContext{serializedContextBytes.data(),
                                                    serializedContextBytes.size()};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin,
                createExecutionContextFromSerialized(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                                     &serializedContext))
        .WillOnce(::testing::Throw(
            HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                            "Engine plugin does not support execution context serialization")));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            EnginePluginResourceManager::createExecutionContextFromSerialized(
                std::make_shared<EnginePluginResourceManager>(std::move(resourceManager)),
                100,
                &serializedContext),
            HIPDNN_STATUS_NOT_SUPPORTED);
    }
}

TEST(TestEnginePluginResourceManager, CreateExecutionContextFromSerializedPropagatesPluginFailure)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const std::array<uint8_t, 3> serializedContextBytes{4, 5, 6};
    const hipdnnPluginConstData_t serializedContext{serializedContextBytes.data(),
                                                    serializedContextBytes.size()};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin,
                createExecutionContextFromSerialized(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                                     &serializedContext))
        .WillOnce(::testing::Throw(HipdnnException(
            HIPDNN_STATUS_PLUGIN_ERROR, "Plugin rejected serialized execution context")));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            EnginePluginResourceManager::createExecutionContextFromSerialized(
                std::make_shared<EnginePluginResourceManager>(std::move(resourceManager)),
                100,
                &serializedContext),
            HIPDNN_STATUS_PLUGIN_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, ExecuteOpGraphFailNonFinalizedPlan)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const auto executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    const auto variantWrapper = createDescriptor<MockVariantDescriptor>();

    const auto mockExecutionPlan
        = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
            executionPlanWrapper.get());
    const auto mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(variantWrapper.get());

    const std::vector<int64_t> tensorIds = {1, 2, 3};
    const std::vector<const void*> dataPtrs = {reinterpret_cast<void*>(0x1000),
                                               reinterpret_cast<void*>(0x2000),
                                               reinterpret_cast<void*>(0x3000)};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockExecutionPlan, isFinalized()).WillOnce(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.executeOpGraph(executionPlanWrapper.get(), variantWrapper.get()),
            HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST(TestEnginePluginResourceManager, ExecuteOpGraphFailNonFinalizedVariant)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const auto executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    const auto variantWrapper = createDescriptor<MockVariantDescriptor>();

    const auto mockExecutionPlan
        = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
            executionPlanWrapper.get());
    const auto mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(variantWrapper.get());

    const std::vector<int64_t> tensorIds = {1, 2, 3};
    const std::vector<const void*> dataPtrs = {reinterpret_cast<void*>(0x1000),
                                               reinterpret_cast<void*>(0x2000),
                                               reinterpret_cast<void*>(0x3000)};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockExecutionPlan, isFinalized()).WillOnce(::testing::Return(true));
    EXPECT_CALL(*mockVariantPack, isFinalized()).WillOnce(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.executeOpGraph(executionPlanWrapper.get(), variantWrapper.get()),
            HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST(TestEnginePluginResourceManager, ExecuteOpGraphFailTensorMismatch)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const auto executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    const auto variantWrapper = createDescriptor<MockVariantDescriptor>();

    const auto mockExecutionPlan
        = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
            executionPlanWrapper.get());
    const auto mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(variantWrapper.get());

    // More data ptrs than tensor ids
    std::vector<int64_t> tensorIds = {1};
    std::vector<const void*> dataPtrs = {reinterpret_cast<void*>(0x1000),
                                         reinterpret_cast<void*>(0x2000),
                                         reinterpret_cast<void*>(0x3000)};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockExecutionPlan, isFinalized()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*mockVariantPack, isFinalized()).WillOnce(::testing::Return(true));

    EXPECT_CALL(*mockExecutionPlan, getEngineId()).WillOnce(::testing::Return(int64_t(100)));
    EXPECT_CALL(*mockVariantPack, getWorkspace())
        .WillOnce(::testing::Return(reinterpret_cast<void*>(0x4000)));
    EXPECT_CALL(*mockVariantPack, getTensorIds()).WillOnce(::testing::ReturnRef(tensorIds));
    EXPECT_CALL(*mockVariantPack, getDataPointers()).WillOnce(::testing::ReturnRef(dataPtrs));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.executeOpGraph(executionPlanWrapper.get(), variantWrapper.get()),
            HIPDNN_STATUS_BAD_PARAM);
    }
}

namespace
{
// NOLINTNEXTLINE(readability-identifier-naming)
MATCHER_P2(MatchesMemory, data, size, "")
{
    return memcmp(arg, data, size) == 0;
}
} // namespace

TEST(TestEnginePluginResourceManager, ExecuteOpGraphSuccessWithValidDescriptors)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const auto executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    const auto variantWrapper = createDescriptor<MockVariantDescriptor>();

    const auto mockExecutionPlan
        = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
            executionPlanWrapper.get());
    const auto mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(variantWrapper.get());

    std::vector<int64_t> tensorIds = {1, 2, 3};
    std::vector<const void*> dataPtrs = {reinterpret_cast<void*>(0x1000),
                                         reinterpret_cast<void*>(0x2000),
                                         reinterpret_cast<void*>(0x3000)};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockExecutionPlan, isFinalized()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*mockVariantPack, isFinalized()).WillOnce(::testing::Return(true));

    EXPECT_CALL(*mockExecutionPlan, getEngineId()).WillOnce(::testing::Return(int64_t(100)));
    EXPECT_CALL(*mockVariantPack, getWorkspace())
        .WillOnce(::testing::Return(reinterpret_cast<void*>(0x4000)));
    EXPECT_CALL(*mockVariantPack, getTensorIds()).WillOnce(::testing::ReturnRef(tensorIds));
    EXPECT_CALL(*mockVariantPack, getDataPointers()).WillOnce(::testing::ReturnRef(dataPtrs));
    EXPECT_CALL(*mockExecutionPlan, getExecutionContext())
        .WillOnce(::testing::Return(hipdnnEnginePluginExecutionContext_t(0xcafebabe)));

    std::vector<hipdnnPluginDeviceBuffer_t> expectedDeviceBuffers;
    expectedDeviceBuffers.reserve(tensorIds.size());
    for(size_t i = 0; i < tensorIds.size(); ++i)
    {
        hipdnnPluginDeviceBuffer_t buffer;
        buffer.uid = tensorIds[i];
        buffer.ptr = const_cast<void*>(dataPtrs[i]);
        expectedDeviceBuffers.push_back(buffer);
    }

    EXPECT_CALL(*mockPlugin,
                executeOpGraph(hipdnnEnginePluginHandle_t(0xdeadbeef),
                               hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                               reinterpret_cast<void*>(0x4000),
                               MatchesMemory(expectedDeviceBuffers.data(),
                                             expectedDeviceBuffers.size()
                                                 * sizeof(hipdnnPluginDeviceBuffer_t)),
                               static_cast<uint32_t>(tensorIds.size())));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        resourceManager.executeOpGraph(executionPlanWrapper.get(), variantWrapper.get());
    }
}

TEST(TestEnginePluginResourceManager, ExecuteOpGraphThrowsOnMisalignedTensorPointer)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const auto executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    const auto variantWrapper = createDescriptor<MockVariantDescriptor>();

    const auto mockExecutionPlan
        = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
            executionPlanWrapper.get());
    const auto mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(variantWrapper.get());

    std::vector<int64_t> tensorIds = {1, 2};
    // Second tensor's pointer (0x1001) violates its 16-byte alignment requirement.
    std::vector<const void*> dataPtrs
        = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x1001)};
    std::vector<int64_t> planUids = {1, 2};
    std::vector<int64_t> planAlignments = {16, 16};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockExecutionPlan, isFinalized()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*mockVariantPack, isFinalized()).WillOnce(::testing::Return(true));

    EXPECT_CALL(*mockExecutionPlan, getEngineId()).WillOnce(::testing::Return(int64_t(100)));
    EXPECT_CALL(*mockVariantPack, getWorkspace())
        .WillOnce(::testing::Return(reinterpret_cast<void*>(0x4000)));
    EXPECT_CALL(*mockVariantPack, getTensorIds()).WillOnce(::testing::ReturnRef(tensorIds));
    EXPECT_CALL(*mockVariantPack, getDataPointers()).WillOnce(::testing::ReturnRef(dataPtrs));
    EXPECT_CALL(*mockExecutionPlan, getTensorUids()).WillRepeatedly(::testing::ReturnRef(planUids));
    EXPECT_CALL(*mockExecutionPlan, getTensorAlignments())
        .WillRepeatedly(::testing::ReturnRef(planAlignments));

    // The op graph must never be dispatched when alignment validation fails.
    EXPECT_CALL(*mockPlugin, executeOpGraph(_, _, _, _, _)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.executeOpGraph(executionPlanWrapper.get(), variantWrapper.get()),
            HIPDNN_STATUS_BAD_PARAM);
    }
}

TEST(TestEnginePluginResourceManager, ExecuteOpGraphSucceedsWhenTensorPointersAreAligned)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    const auto executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    const auto variantWrapper = createDescriptor<MockVariantDescriptor>();

    const auto mockExecutionPlan
        = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
            executionPlanWrapper.get());
    const auto mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(variantWrapper.get());

    std::vector<int64_t> tensorIds = {1, 2};
    // 0x1000 satisfies 256-byte alignment, 0x2000 satisfies 64-byte alignment.
    std::vector<const void*> dataPtrs
        = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000)};
    std::vector<int64_t> planUids = {1, 2};
    std::vector<int64_t> planAlignments = {256, 64};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockExecutionPlan, isFinalized()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*mockVariantPack, isFinalized()).WillOnce(::testing::Return(true));

    EXPECT_CALL(*mockExecutionPlan, getEngineId()).WillOnce(::testing::Return(int64_t(100)));
    EXPECT_CALL(*mockVariantPack, getWorkspace())
        .WillOnce(::testing::Return(reinterpret_cast<void*>(0x4000)));
    EXPECT_CALL(*mockVariantPack, getTensorIds()).WillOnce(::testing::ReturnRef(tensorIds));
    EXPECT_CALL(*mockVariantPack, getDataPointers()).WillOnce(::testing::ReturnRef(dataPtrs));
    EXPECT_CALL(*mockExecutionPlan, getTensorUids()).WillRepeatedly(::testing::ReturnRef(planUids));
    EXPECT_CALL(*mockExecutionPlan, getTensorAlignments())
        .WillRepeatedly(::testing::ReturnRef(planAlignments));
    EXPECT_CALL(*mockExecutionPlan, getExecutionContext())
        .WillOnce(::testing::Return(hipdnnEnginePluginExecutionContext_t(0xcafebabe)));

    EXPECT_CALL(*mockPlugin,
                executeOpGraph(hipdnnEnginePluginHandle_t(0xdeadbeef),
                               hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                               reinterpret_cast<void*>(0x4000),
                               _,
                               static_cast<uint32_t>(tensorIds.size())));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        resourceManager.executeOpGraph(executionPlanWrapper.get(), variantWrapper.get());
    }
}

TEST(TestEnginePluginResourceManager, GetLoadedPluginFiles)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    std::set<std::filesystem::path> expectedPluginFiles
        = {"/path/to/plugin1.so", "/path/to/plugin2.so"};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*pluginManager, getLoadedPluginFiles())
        .Times(2)
        .WillRepeatedly(::testing::ReturnRef(expectedPluginFiles));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        size_t numPlugins = 0;
        size_t maxStringLen = 0;

        EXPECT_NO_THROW(resourceManager.getLoadedPluginFiles(&numPlugins, nullptr, &maxStringLen));

        EXPECT_EQ(numPlugins, 2);
        EXPECT_GT(maxStringLen, 0);

        std::vector<std::string> pluginStrings(numPlugins);
        std::vector<char*> pluginPaths(numPlugins);
        for(size_t i = 0; i < numPlugins; ++i)
        {
            pluginStrings[i].resize(maxStringLen);
            pluginPaths[i] = pluginStrings[i].data();
        }

        EXPECT_NO_THROW(
            resourceManager.getLoadedPluginFiles(&numPlugins, pluginPaths.data(), &maxStringLen));

        // Note: std::set ordering may differ, so we check that both paths are present
        const std::set<std::string> returnedPaths
            = {std::string(pluginPaths[0]), std::string(pluginPaths[1])};
        const std::set<std::string> expectedPaths = {"/path/to/plugin1.so", "/path/to/plugin2.so"};
        EXPECT_EQ(returnedPaths, expectedPaths);
    }
}

TEST(TestEnginePluginResourceManager, GetWorkspaceSizeNullEngineConfig)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(resourceManager.getWorkspaceSize(100, nullptr, &mockGraphDesc),
                                   HIPDNN_STATUS_INTERNAL_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, GetWorkspaceSizeThrowsExceptionForInvalidEngineId)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeEngineConfig = {
        reinterpret_cast<const void*>("fake_config"),
        11 // length of "fake_config"
    };

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.getWorkspaceSize(200, &fakeEngineConfig, &mockGraphDesc),
            HIPDNN_STATUS_INTERNAL_ERROR);
    }
}

TEST(TestEnginePluginResourceManager, GetWorkspaceSizeFromExecutionContextNullExecutionContext)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(reinterpret_cast<hipdnnEnginePluginHandle_t>(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(_));

    const EnginePluginResourceManager resourceManager(pluginManager);

    ASSERT_THROW_HIPDNN_STATUS(resourceManager.getWorkspaceSize(100, nullptr),
                               HIPDNN_STATUS_INTERNAL_ERROR);
}

TEST(TestEnginePluginResourceManager,
     GetWorkspaceSizeFromExecutionContextThrowsExceptionForInvalidEngineId)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(reinterpret_cast<hipdnnEnginePluginHandle_t>(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(_));

    const EnginePluginResourceManager resourceManager(pluginManager);

    ASSERT_THROW_HIPDNN_STATUS(
        resourceManager.getWorkspaceSize(
            200, reinterpret_cast<hipdnnEnginePluginExecutionContext_t>(0x12345678)),
        HIPDNN_STATUS_INTERNAL_ERROR);
}

TEST(TestEnginePluginResourceManager, SetPluginPathsWithActiveResourceManager)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100, 101, 102}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);
        std::vector<std::filesystem::path> pluginPaths = {"/test/path"};

        EXPECT_NO_THROW(EnginePluginResourceManager::setPluginPaths(
            pluginPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));

        const auto retrievedPaths = EnginePluginResourceManager::getPluginPaths();
        const std::set<std::filesystem::path> expectedPaths(pluginPaths.begin(), pluginPaths.end());
        EXPECT_EQ(retrievedPaths, expectedPaths);

        const std::vector<std::filesystem::path> emptyPaths;
        EXPECT_NO_THROW(EnginePluginResourceManager::setPluginPaths(
            emptyPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
    }
}

TEST(TestEnginePluginResourceManager, ConstructorSkipsPluginWhenCreateHandleThrowsHipdnnException)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, name()).WillRepeatedly(::testing::Return("BadPlugin"));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Throw(HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Test error")));

    // Plugin should never be queried since it failed to load
    EXPECT_CALL(*mockPlugin, getApplicableEngineIds(testing::_, testing::_)).Times(0);

    // No destroyHandle call expected since handle creation failed

    {
        // Constructor should not throw, but the plugin should be skipped
        const EnginePluginResourceManager resourceManager(pluginManager);

        // Verify no engines were registered
        EXPECT_CALL(mockGraphDesc, getSerializedGraph())
            .WillOnce(::testing::Return(fakeSerializedData));
        const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
        EXPECT_TRUE(engineIds.empty());
    }
}

TEST(TestEnginePluginResourceManager, ConstructorSkipsPluginWhenCreateHandleThrowsStdException)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, name()).WillRepeatedly(::testing::Return("BadPlugin"));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Throw(std::runtime_error("Test std::exception")));

    // Plugin should never be queried since it failed to load
    EXPECT_CALL(*mockPlugin, getApplicableEngineIds(testing::_, testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        // Verify no engines were registered
        EXPECT_CALL(mockGraphDesc, getSerializedGraph())
            .WillOnce(::testing::Return(fakeSerializedData));
        const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
        EXPECT_TRUE(engineIds.empty());
    }
}

TEST(TestEnginePluginResourceManager, ConstructorSkipsPluginWhenCreateHandleReturnsNull)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, name()).WillRepeatedly(::testing::Return("NullHandlePlugin"));
    EXPECT_CALL(*mockPlugin, createHandle()).WillOnce(::testing::Return(nullptr));

    // Plugin should never be queried since it returned null handle
    EXPECT_CALL(*mockPlugin, getApplicableEngineIds(testing::_, testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        // Verify no engines were registered
        EXPECT_CALL(mockGraphDesc, getSerializedGraph())
            .WillOnce(::testing::Return(fakeSerializedData));
        const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
        EXPECT_TRUE(engineIds.empty());
    }
}

TEST(TestEnginePluginResourceManager, ConstructorSkipsPluginOnHandleCollision)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin1 = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> mockPlugin2 = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin1, mockPlugin2};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    // Both plugins return the same handle (simulating a collision)
    auto collisionHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0x123);

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    // First plugin succeeds
    EXPECT_CALL(*mockPlugin1, createHandle()).WillOnce(::testing::Return(collisionHandle));
    EXPECT_CALL(*mockPlugin1, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin1, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*mockPlugin1, destroyHandle(collisionHandle));

    // Second plugin returns same handle - should be skipped
    EXPECT_CALL(*mockPlugin2, name()).WillRepeatedly(::testing::Return("CollidingPlugin"));
    EXPECT_CALL(*mockPlugin2, createHandle()).WillOnce(::testing::Return(collisionHandle));
    EXPECT_CALL(*mockPlugin2, destroyHandle(collisionHandle));

    // Second plugin should never be queried since it had handle collision
    EXPECT_CALL(*mockPlugin2, getApplicableEngineIds(testing::_, testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        // Verify first plugin loaded successfully, second was skipped
        EXPECT_CALL(mockGraphDesc, getSerializedGraph())
            .WillOnce(::testing::Return(fakeSerializedData));
        EXPECT_CALL(*mockPlugin1, getApplicableEngineIds(collisionHandle, testing::_))
            .WillOnce(::testing::Return(std::vector<int64_t>{100}));

        auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
        EXPECT_EQ(engineIds.size(), 1);
        EXPECT_EQ(engineIds[0], 100);
    }
}

// A plugin whose engine set cannot be read never gets this far -- the plugin manager
// rejects it whole while validating the load. What can arrive here is a plugin that
// loaded with none of its engines admitted.
TEST(TestEnginePluginResourceManager, ConstructorContributesNothingWhenNoEngineWasAccepted)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    auto handle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xdeadbeef);

    // Every engine this plugin declares lost admission.
    pluginManager->setAcceptedEngineIds(*mockPlugin, {});

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, name()).WillRepeatedly(::testing::Return("AllEnginesDroppedPlugin"));
    EXPECT_CALL(*mockPlugin, createHandle()).WillOnce(::testing::Return(handle));
    EXPECT_CALL(*mockPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*mockPlugin, destroyHandle(handle));

    // The plugin was never told its engines were dropped and keeps offering them,
    // so the filtering has to happen on this side.
    EXPECT_CALL(*mockPlugin, getApplicableEngineIds(handle, testing::_))
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        EXPECT_CALL(mockGraphDesc, getSerializedGraph())
            .WillOnce(::testing::Return(fakeSerializedData));
        const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
        EXPECT_TRUE(engineIds.empty());
    }
}

// Once process exit has begun getOrCreatePluginManager() returns null, and a handle created
// then still constructs its resource manager.
TEST(TestEnginePluginResourceManager, ConstructorWithNullPluginManagerHoldsNoPlugins)
{
    const std::shared_ptr<EnginePluginManager> noPluginManager;
    const EnginePluginResourceManager resourceManager(noPluginManager);

    // Lookups first, so they fill the empty index on the path without a plugin manager.
    EXPECT_EQ(resourceManager.findEngineIdByName("0x0000000000000064"), std::nullopt);
    EXPECT_EQ(resourceManager.findEngineNameById(100), std::nullopt);
    EXPECT_TRUE(resourceManager.getEngineInfos().empty());

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    EXPECT_TRUE(resourceManager.getApplicableEngineIds(&mockGraphDesc).empty());
}

TEST(TestEnginePluginResourceManager, ConstructorContinuesAfterBadPluginWithGoodPlugin)
{
    const std::shared_ptr<MockEnginePlugin> badPlugin = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> goodPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{badPlugin, goodPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    // Bad plugin throws during createHandle
    EXPECT_CALL(*badPlugin, name()).WillRepeatedly(::testing::Return("BadPlugin"));
    EXPECT_CALL(*badPlugin, createHandle())
        .WillOnce(::testing::Throw(HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Test error")));

    // Good plugin succeeds
    auto goodHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xcafe);
    EXPECT_CALL(*goodPlugin, createHandle()).WillOnce(::testing::Return(goodHandle));
    EXPECT_CALL(*goodPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{200, 201}));
    EXPECT_CALL(*goodPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*goodPlugin, destroyHandle(goodHandle));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    EXPECT_CALL(*goodPlugin, getApplicableEngineIds(goodHandle, testing::_))
        .WillOnce(::testing::Return(std::vector<int64_t>{200, 201}));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        // Verify good plugin's engines are available
        auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
        EXPECT_EQ(engineIds.size(), 2);
        EXPECT_EQ(engineIds[0], 200);
        EXPECT_EQ(engineIds[1], 201);
    }
}

// A plugin that loads fine but throws when asked which engines apply to a graph must not
// take the other plugins' engines down with it. ROCm/rocm-libraries#14266.
TEST(TestEnginePluginResourceManager, GetApplicableEngineIdsSkipsPluginThatThrows)
{
    const std::shared_ptr<MockEnginePlugin> badPlugin = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> goodPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{badPlugin, goodPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    auto badHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xbad);
    EXPECT_CALL(*badPlugin, name()).WillRepeatedly(::testing::Return("BadPlugin"));
    EXPECT_CALL(*badPlugin, createHandle()).WillOnce(::testing::Return(badHandle));
    EXPECT_CALL(*badPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*badPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*badPlugin, destroyHandle(badHandle));
    EXPECT_CALL(*badPlugin, getApplicableEngineIds(badHandle, testing::_))
        .Times(1)
        .WillRepeatedly(
            ::testing::Throw(HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "no applicable solver")));

    auto goodHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xcafe);
    EXPECT_CALL(*goodPlugin, createHandle()).WillOnce(::testing::Return(goodHandle));
    EXPECT_CALL(*goodPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{200}));
    EXPECT_CALL(*goodPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*goodPlugin, destroyHandle(goodHandle));
    EXPECT_CALL(*goodPlugin, getApplicableEngineIds(goodHandle, testing::_))
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{200}));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillRepeatedly(::testing::Return(fakeSerializedData));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        std::vector<int64_t> engineIds;
        EXPECT_NO_THROW(engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc));
        EXPECT_EQ(engineIds, std::vector<int64_t>{200});
    }
}

// A plugin that throws something that is not a std::exception must be skipped just the same.
TEST(TestEnginePluginResourceManager, GetApplicableEngineIdsSkipsPluginThatThrowsNonStandardType)
{
    const std::shared_ptr<MockEnginePlugin> badPlugin = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> goodPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{badPlugin, goodPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    auto badHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xbad);
    EXPECT_CALL(*badPlugin, name()).WillRepeatedly(::testing::Return("BadPlugin"));
    EXPECT_CALL(*badPlugin, createHandle()).WillOnce(::testing::Return(badHandle));
    EXPECT_CALL(*badPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*badPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*badPlugin, destroyHandle(badHandle));
    EXPECT_CALL(*badPlugin, getApplicableEngineIds(badHandle, testing::_))
        .Times(1)
        .WillRepeatedly(::testing::Throw(42));

    auto goodHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xcafe);
    EXPECT_CALL(*goodPlugin, createHandle()).WillOnce(::testing::Return(goodHandle));
    EXPECT_CALL(*goodPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{200}));
    EXPECT_CALL(*goodPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*goodPlugin, destroyHandle(goodHandle));
    EXPECT_CALL(*goodPlugin, getApplicableEngineIds(goodHandle, testing::_))
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{200}));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillRepeatedly(::testing::Return(fakeSerializedData));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        std::vector<int64_t> engineIds;
        EXPECT_NO_THROW(engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc));
        EXPECT_EQ(engineIds, std::vector<int64_t>{200});
    }
}

// An engine a plugin offers but another plugin owns must be skipped, not fail the query: the
// owner's engine is still reported, once, along with the offering plugin's own engines, and a
// pinned query for one of the offering plugin's own engines still answers.
TEST(TestEnginePluginResourceManager, GetApplicableEngineIdsSurvivesPluginOfferingForeignEngine)
{
    const std::shared_ptr<MockEnginePlugin> pluginA = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> pluginB = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{pluginA, pluginB};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};

    // Admission kept engine 100 for A and left B with engine 200 only, yet B still
    // offers 100 for the graph, as a plugin that lost a duplicate engine does.
    pluginManager->setAcceptedEngineIds(*pluginB, {200});

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    auto handleA = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xaaa);
    EXPECT_CALL(*pluginA, name()).WillRepeatedly(::testing::Return("PluginA"));
    EXPECT_CALL(*pluginA, createHandle()).WillOnce(::testing::Return(handleA));
    EXPECT_CALL(*pluginA, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*pluginA, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*pluginA, destroyHandle(handleA));
    EXPECT_CALL(*pluginA, getApplicableEngineIds(handleA, testing::_))
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100}));

    auto handleB = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xbbb);
    EXPECT_CALL(*pluginB, name()).WillRepeatedly(::testing::Return("PluginB"));
    EXPECT_CALL(*pluginB, createHandle()).WillOnce(::testing::Return(handleB));
    EXPECT_CALL(*pluginB, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*pluginB, destroyHandle(handleB));
    EXPECT_CALL(*pluginB, getApplicableEngineIds(handleB, testing::_))
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{200, 100}));

    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillRepeatedly(::testing::Return(fakeSerializedData));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        std::vector<int64_t> engineIds;
        EXPECT_NO_THROW(engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc));
        EXPECT_EQ(std::count(engineIds.begin(), engineIds.end(), 100), 1);
        EXPECT_EQ(std::count(engineIds.begin(), engineIds.end(), 200), 1);

        bool isApplicable = false;
        EXPECT_NO_THROW(isApplicable = resourceManager.isEngineApplicable(200, &mockGraphDesc));
        EXPECT_TRUE(isApplicable);
    }
}

// An explicitly chosen engine is answered by the plugin that owns it alone: that plugin's own
// failure is the answer, and no other plugin's failure can fail the choice.
class TestEnginePluginResourceManagerPinnedEngine : public ::testing::Test
{
protected:
    static constexpr int64_t OWNER_ENGINE_ID = 100;
    static constexpr int64_t OWNER_SIBLING_ENGINE_ID = 101;
    static constexpr int64_t OTHER_ENGINE_ID = 200;

    void SetUp() override
    {
        _ownerPlugin = std::make_shared<NiceMock<MockEnginePlugin>>();
        _otherPlugin = std::make_shared<NiceMock<MockEnginePlugin>>();
        _plugins = {_ownerPlugin, _otherPlugin};
        _manager = std::make_shared<NiceMock<MockEnginePluginManager>>();
        ON_CALL(*_manager, getPlugins()).WillByDefault(ReturnRef(_plugins));

        setUpPlugin(
            *_ownerPlugin, "OwnerPlugin", _ownerHandle, {OWNER_ENGINE_ID, OWNER_SIBLING_ENGINE_ID});
        setUpPlugin(*_otherPlugin, "OtherPlugin", _otherHandle, {OTHER_ENGINE_ID});

        ON_CALL(_graph, getSerializedGraph()).WillByDefault(Return(_serializedGraph));
        _resources = std::make_unique<EnginePluginResourceManager>(_manager);
    }

    static void setUpPlugin(MockEnginePlugin& plugin,
                            std::string_view pluginName,
                            hipdnnEnginePluginHandle_t handle,
                            const std::vector<int64_t>& engineIds)
    {
        ON_CALL(plugin, name()).WillByDefault(Return(pluginName));
        ON_CALL(plugin, createHandle()).WillByDefault(Return(handle));
        ON_CALL(plugin, getAllEngineIds()).WillByDefault(Return(engineIds));
        ON_CALL(plugin, apiVersion())
            .WillByDefault(Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    }

    std::shared_ptr<NiceMock<MockEnginePlugin>> _ownerPlugin;
    std::shared_ptr<NiceMock<MockEnginePlugin>> _otherPlugin;
    std::vector<std::shared_ptr<EnginePlugin>> _plugins;
    std::shared_ptr<NiceMock<MockEnginePluginManager>> _manager;
    std::unique_ptr<EnginePluginResourceManager> _resources;
    MockGraphDescriptor _graph;
    hipdnnEnginePluginHandle_t _ownerHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xcafe);
    hipdnnEnginePluginHandle_t _otherHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xbeef);
    hipdnnPluginConstData_t _serializedGraph{reinterpret_cast<const void*>("fake_graph_data"), 15};
};

TEST_F(TestEnginePluginResourceManagerPinnedEngine, OwnerPluginFailurePropagatesUnchanged)
{
    const std::string message = "Failed to get applicable engine IDs. Status: 7, Error: no solver";
    EXPECT_CALL(*_ownerPlugin, getApplicableEngineIds(_ownerHandle, _))
        .Times(1)
        .WillOnce(Throw(HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, message)));
    EXPECT_CALL(*_otherPlugin, getApplicableEngineIds(_, _)).Times(0);

    try
    {
        (void)_resources->isEngineApplicable(OWNER_ENGINE_ID, &_graph);
        FAIL() << "Expected the owning plugin's error to propagate";
    }
    catch(const HipdnnException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_STATUS_PLUGIN_ERROR);
        EXPECT_EQ(e.getMessage(), message);
    }
}

TEST_F(TestEnginePluginResourceManagerPinnedEngine, OwnerPluginNonStandardFailurePropagates)
{
    EXPECT_CALL(*_ownerPlugin, getApplicableEngineIds(_ownerHandle, _))
        .Times(1)
        .WillOnce(Throw(42));

    EXPECT_THROW((void)_resources->isEngineApplicable(OWNER_ENGINE_ID, &_graph), int);
}

TEST_F(TestEnginePluginResourceManagerPinnedEngine, NonOwnerPluginFailureDoesNotFailTheChoice)
{
    EXPECT_CALL(*_otherPlugin, getApplicableEngineIds(_otherHandle, _))
        .WillRepeatedly(Throw(HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "other plugin broke")));
    EXPECT_CALL(*_ownerPlugin, getApplicableEngineIds(_ownerHandle, _))
        .Times(1)
        .WillOnce(Return(std::vector<int64_t>{OWNER_ENGINE_ID}));

    bool applicable = false;
    EXPECT_NO_THROW(applicable = _resources->isEngineApplicable(OWNER_ENGINE_ID, &_graph));
    EXPECT_TRUE(applicable);
}

TEST_F(TestEnginePluginResourceManagerPinnedEngine, InapplicablePinnedEngineIsNotApplicable)
{
    EXPECT_CALL(*_ownerPlugin, getApplicableEngineIds(_ownerHandle, _))
        .WillRepeatedly(Return(std::vector<int64_t>{OWNER_SIBLING_ENGINE_ID}));
    EXPECT_CALL(*_otherPlugin, getApplicableEngineIds(_, _)).Times(0);

    EXPECT_FALSE(_resources->isEngineApplicable(OWNER_ENGINE_ID, &_graph));
    EXPECT_TRUE(_resources->isEngineApplicable(OWNER_SIBLING_ENGINE_ID, &_graph));
}

TEST_F(TestEnginePluginResourceManagerPinnedEngine, UnknownEngineIsNotApplicable)
{
    EXPECT_CALL(*_ownerPlugin, getApplicableEngineIds(_, _)).Times(0);
    EXPECT_CALL(*_otherPlugin, getApplicableEngineIds(_, _)).Times(0);

    EXPECT_FALSE(_resources->isEngineApplicable(999, &_graph));
}

TEST_F(TestEnginePluginResourceManagerPinnedEngine, NullGraphIsRejected)
{
    ASSERT_THROW_HIPDNN_STATUS((void)_resources->isEngineApplicable(OWNER_ENGINE_ID, nullptr),
                               HIPDNN_STATUS_INTERNAL_ERROR);
}

TEST(TestEnginePluginResourceManager, GetEngineInfosSinglePlugin)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100, 101}));
    EXPECT_CALL(*mockPlugin, name()).WillRepeatedly(::testing::Return("test-plugin"));
    EXPECT_CALL(*mockPlugin, version()).WillRepeatedly(::testing::Return("1.0"));
    EXPECT_CALL(*mockPlugin, type()).WillRepeatedly(::testing::Return(HIPDNN_PLUGIN_TYPE_ENGINE));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 2);

        // Results are sorted by engineName. formatEngineIdHex(100) = "0x0000000000000064",
        // formatEngineIdHex(101) = "0x0000000000000065"
        EXPECT_EQ(infos[0].engineId, 100);
        EXPECT_EQ(infos[0].engineName, "0x0000000000000064");
        EXPECT_EQ(infos[0].pluginName, "test-plugin");
        EXPECT_EQ(infos[0].version, "1.0");
        EXPECT_EQ(infos[0].type, "HIPDNN_PLUGIN_TYPE_ENGINE");

        EXPECT_EQ(infos[1].engineId, 101);
        EXPECT_EQ(infos[1].engineName, "0x0000000000000065");
        EXPECT_EQ(infos[1].pluginName, "test-plugin");
        EXPECT_EQ(infos[1].version, "1.0");
        EXPECT_EQ(infos[1].type, "HIPDNN_PLUGIN_TYPE_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosMultiplePlugins)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin1 = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> mockPlugin2 = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin1, mockPlugin2};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));

    EXPECT_CALL(*mockPlugin1, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin1, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{200}));
    EXPECT_CALL(*mockPlugin1, name()).WillRepeatedly(::testing::Return("plugin-alpha"));
    EXPECT_CALL(*mockPlugin1, version()).WillRepeatedly(::testing::Return("2.0"));
    EXPECT_CALL(*mockPlugin1, type()).WillRepeatedly(::testing::Return(HIPDNN_PLUGIN_TYPE_ENGINE));
    EXPECT_CALL(*mockPlugin1, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));

    EXPECT_CALL(*mockPlugin2, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xcafebabe)));
    EXPECT_CALL(*mockPlugin2, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin2, name()).WillRepeatedly(::testing::Return("plugin-beta"));
    EXPECT_CALL(*mockPlugin2, version()).WillRepeatedly(::testing::Return("3.0"));
    EXPECT_CALL(*mockPlugin2, type())
        .WillRepeatedly(::testing::Return(HIPDNN_PLUGIN_TYPE_UNSPECIFIED));
    EXPECT_CALL(*mockPlugin2, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xcafebabe))));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 2);

        // Sorted by engineName: "0x0000000000000064" (100) < "0x00000000000000C8" (200)
        EXPECT_EQ(infos[0].engineId, 100);
        EXPECT_EQ(infos[0].engineName, "0x0000000000000064");
        EXPECT_EQ(infos[0].pluginName, "plugin-beta");
        EXPECT_EQ(infos[0].version, "3.0");
        EXPECT_EQ(infos[0].type, "HIPDNN_PLUGIN_TYPE_UNSPECIFIED");

        EXPECT_EQ(infos[1].engineId, 200);
        EXPECT_EQ(infos[1].engineName, "0x00000000000000C8");
        EXPECT_EQ(infos[1].pluginName, "plugin-alpha");
        EXPECT_EQ(infos[1].version, "2.0");
        EXPECT_EQ(infos[1].type, "HIPDNN_PLUGIN_TYPE_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosNoPlugins)
{
    std::vector<std::shared_ptr<EnginePlugin>> plugins;
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        const auto infos = resourceManager.getEngineInfos();

        EXPECT_TRUE(infos.empty());
    }
}

// A plugin getter that logs can reach a synchronous log callback that queries the same handle
// while the first query is still building the engine index.
TEST(TestEnginePluginResourceManager, EngineInfosQueryFromPluginGetterDoesNotDeadlock)
{
    const auto plugin = std::make_shared<NiceMock<MockEnginePlugin>>();
    const auto plugins = std::make_shared<std::vector<std::shared_ptr<EnginePlugin>>>(
        std::vector<std::shared_ptr<EnginePlugin>>{plugin});
    const auto pluginManager = std::make_shared<NiceMock<MockEnginePluginManager>>();
    ON_CALL(*pluginManager, getPlugins()).WillByDefault(ReturnRef(*plugins));
    ON_CALL(*plugin, createHandle()).WillByDefault(Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    ON_CALL(*plugin, getAllEngineIds()).WillByDefault(Return(std::vector<int64_t>{100, 101}));
    ON_CALL(*plugin, name()).WillByDefault(Return("reentrant-plugin"));
    ON_CALL(*plugin, type()).WillByDefault(Return(HIPDNN_PLUGIN_TYPE_ENGINE));

    const auto resourceManager = std::make_shared<EnginePluginResourceManager>(pluginManager);

    const auto armed = std::make_shared<std::atomic<bool>>(true);
    const auto nested = std::make_shared<std::vector<EngineInfo>>();
    const EnginePluginResourceManager* const target = resourceManager.get();
    // The nested query builds and stores first. The outer build reads a different version, so
    // the rows show which index was kept: the first stored one, as callers may hold references.
    ON_CALL(*plugin, version()).WillByDefault([armed, nested, target]() -> std::string_view {
        if(armed->exchange(false))
        {
            *nested = target->getEngineInfos();
            return "outer-build";
        }
        return "nested-build";
    });

    const auto outer = std::make_shared<std::vector<EngineInfo>>();
    const bool finished = finishesWithin(
        std::chrono::seconds(30), [resourceManager, pluginManager, plugins, plugin, outer]() {
            *outer = resourceManager->getEngineInfos();
        });
    if(!finished)
    {
        // The blocked thread keeps both mocks alive.
        Mock::AllowLeak(plugin.get());
        Mock::AllowLeak(pluginManager.get());
    }
    ASSERT_TRUE(finished) << "getEngineInfos() deadlocked when a plugin getter queried it again";

    EXPECT_FALSE(armed->load());
    ASSERT_EQ(nested->size(), 2u);
    ASSERT_EQ(outer->size(), 2u);
    for(size_t i = 0; i < outer->size(); ++i)
    {
        EXPECT_EQ((*outer)[i].engineId, (*nested)[i].engineId);
        EXPECT_EQ((*outer)[i].engineName, (*nested)[i].engineName);
        EXPECT_EQ((*nested)[i].version, "nested-build");
        EXPECT_EQ((*outer)[i].version, "nested-build");
    }
    EXPECT_EQ(resourceManager->findEngineIdByName((*outer)[0].engineName), (*outer)[0].engineId);
}

namespace
{

/// MockEnginePluginManager rebuilds its live-engine map on every call, which races when several
/// threads read it. A real manager fills that map once at load, so freeze it before the threads.
class FrozenLiveEnginePluginManager : public MockEnginePluginManager
{
public:
    void freezeLiveEngines()
    {
        _frozen = MockEnginePluginManager::liveEngines();
    }

    const std::unordered_map<int64_t, const EnginePlugin*>& liveEngines() const override
    {
        return _frozen;
    }

private:
    std::unordered_map<int64_t, const EnginePlugin*> _frozen;
};

} // namespace

TEST(TestEnginePluginResourceManager, ConcurrentFirstEngineQueriesAgree)
{
    constexpr int THREAD_COUNT = 8;
    constexpr int ROUNDS = 200;

    for(int round = 0; round < ROUNDS; ++round)
    {
        const auto plugin = std::make_shared<NiceMock<MockEnginePlugin>>();
        std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
        const auto pluginManager = std::make_shared<NiceMock<FrozenLiveEnginePluginManager>>();
        ON_CALL(*pluginManager, getPlugins()).WillByDefault(ReturnRef(plugins));
        ON_CALL(*plugin, createHandle())
            .WillByDefault(Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
        ON_CALL(*plugin, getAllEngineIds())
            .WillByDefault(Return(std::vector<int64_t>{100, 101, 102}));
        ON_CALL(*plugin, name()).WillByDefault(Return("concurrent-plugin"));
        ON_CALL(*plugin, version()).WillByDefault(Return("1.0"));
        ON_CALL(*plugin, type()).WillByDefault(Return(HIPDNN_PLUGIN_TYPE_ENGINE));
        pluginManager->freezeLiveEngines();
        const EnginePluginResourceManager resourceManager(pluginManager);

        std::atomic<int> ready{0};
        std::atomic<bool> start{false};
        std::vector<std::vector<EngineInfo>> infos(THREAD_COUNT);
        std::vector<std::optional<int64_t>> ids(THREAD_COUNT);
        std::vector<std::thread> threads;
        threads.reserve(THREAD_COUNT);
        for(int i = 0; i < THREAD_COUNT; ++i)
        {
            threads.emplace_back([&, i]() {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while(!start.load(std::memory_order_acquire))
                {
                    std::this_thread::yield();
                }
                // Half the threads fill through the name lookup, half through the enumeration.
                const auto index = static_cast<size_t>(i);
                if(i % 2 == 0)
                {
                    ids[index] = resourceManager.findEngineIdByName("0x0000000000000065");
                    infos[index] = resourceManager.getEngineInfos();
                }
                else
                {
                    infos[index] = resourceManager.getEngineInfos();
                    ids[index] = resourceManager.findEngineIdByName("0x0000000000000065");
                }
            });
        }
        while(ready.load(std::memory_order_acquire) < THREAD_COUNT)
        {
            std::this_thread::yield();
        }
        start.store(true, std::memory_order_release);
        for(auto& thread : threads)
        {
            thread.join();
        }

        for(size_t i = 0; i < infos.size(); ++i)
        {
            ASSERT_EQ(infos[i].size(), 3u);
            EXPECT_EQ(ids[i], std::optional<int64_t>(101));
            for(size_t j = 0; j < infos[i].size(); ++j)
            {
                EXPECT_EQ(infos[i][j].engineId, infos[0][j].engineId);
                EXPECT_EQ(infos[i][j].engineName, infos[0][j].engineName);
            }
        }
    }
}

// Test subclass to access the protected default constructor
class TestableEnginePluginResourceManager : public EnginePluginResourceManager
{
public:
    TestableEnginePluginResourceManager() = default;
};

TEST(TestEnginePluginResourceManager, GetEngineInfosNullPluginManager)
{
    const TestableEnginePluginResourceManager resourceManager;

    const auto infos = resourceManager.getEngineInfos();

    EXPECT_TRUE(infos.empty());
}

TEST(TestEnginePluginResourceManager, ConstructorHandlesMultipleBadPlugins)
{
    const std::shared_ptr<MockEnginePlugin> nullPlugin = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> throwingPlugin = std::make_shared<MockEnginePlugin>();
    const std::shared_ptr<MockEnginePlugin> goodPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{nullPlugin, throwingPlugin, goodPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    // First plugin returns null
    EXPECT_CALL(*nullPlugin, name()).WillRepeatedly(::testing::Return("NullPlugin"));
    EXPECT_CALL(*nullPlugin, createHandle()).WillOnce(::testing::Return(nullptr));

    // Second plugin throws
    EXPECT_CALL(*throwingPlugin, name()).WillRepeatedly(::testing::Return("ThrowingPlugin"));
    EXPECT_CALL(*throwingPlugin, createHandle())
        .WillOnce(::testing::Throw(std::runtime_error("Plugin initialization failed")));

    // Third plugin succeeds
    auto goodHandle = reinterpret_cast<hipdnnEnginePluginHandle_t>(0xbeef);
    EXPECT_CALL(*goodPlugin, createHandle()).WillOnce(::testing::Return(goodHandle));
    EXPECT_CALL(*goodPlugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{300}));
    EXPECT_CALL(*goodPlugin, setStream(goodHandle, nullptr));
    EXPECT_CALL(*goodPlugin, destroyHandle(goodHandle));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);
        // Verify good plugin was loaded by calling setStream
        EXPECT_NO_THROW(resourceManager.setStream(nullptr));
    }
}

// =============================================================================
// Override execute applicability and dispatch tests.
// =============================================================================

namespace
{

/// Programs `mockGraphDesc.getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT, ...)`
/// to report `flag`. Uses the shared `SetArg4ToBool` action helper from
/// `MockDescriptor.hpp`. Other attribute lookups remain unhandled (StrictMock
/// would fail; NaggyMock will warn, which is the existing test convention).
void programOverrideFlag(MockGraphDescriptor& mockGraphDesc, bool flag)
{
    EXPECT_CALL(mockGraphDesc,
                getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                             HIPDNN_TYPE_BOOLEAN,
                             1,
                             ::testing::_,
                             ::testing::_))
        .WillRepeatedly(SetArg4ToBool(flag));
}

enum class OverrideFlagReadMode
{
    RETURNS_TRUE,
    RETURNS_FALSE,
    THROWS_NOT_SUPPORTED,
    RETURNS_COUNT_ZERO,
    THROWS_INTERNAL_ERROR
};

void programOverrideFlagRead(MockGraphDescriptor& mockGraphDesc, OverrideFlagReadMode mode)
{
    switch(mode)
    {
    case OverrideFlagReadMode::RETURNS_TRUE:
        programOverrideFlag(mockGraphDesc, /*flag=*/true);
        break;
    case OverrideFlagReadMode::RETURNS_FALSE:
        programOverrideFlag(mockGraphDesc, /*flag=*/false);
        break;
    case OverrideFlagReadMode::THROWS_NOT_SUPPORTED:
        EXPECT_CALL(mockGraphDesc,
                    getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                 HIPDNN_TYPE_BOOLEAN,
                                 1,
                                 ::testing::_,
                                 ::testing::_))
            .WillOnce(::testing::Throw(
                HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED, "override flag not supported")));
        break;
    case OverrideFlagReadMode::RETURNS_COUNT_ZERO:
        EXPECT_CALL(mockGraphDesc,
                    getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                 HIPDNN_TYPE_BOOLEAN,
                                 1,
                                 ::testing::_,
                                 ::testing::_))
            .WillOnce([](hipdnnBackendAttributeName_t,
                         hipdnnBackendAttributeType_t,
                         int64_t,
                         int64_t* elementCount,
                         void*) { *elementCount = 0; });
        break;
    case OverrideFlagReadMode::THROWS_INTERNAL_ERROR:
        EXPECT_CALL(mockGraphDesc,
                    getAttribute(HIPDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                 HIPDNN_TYPE_BOOLEAN,
                                 1,
                                 ::testing::_,
                                 ::testing::_))
            .WillOnce(::testing::Throw(
                HipdnnException(HIPDNN_STATUS_INTERNAL_ERROR, "override flag read failed")));
        break;
    default:
        break;
    }
}

} // namespace

struct ApplicabilityFilterCase
{
    const char* name;
    std::string_view apiVersion;
    OverrideFlagReadMode flagReadMode;
    int hasOverrideExecute = -1; // -1: not queried, 0: queried false, 1: queried true.
    std::vector<int64_t> expectedEngineIds;
    hipdnnStatus_t expectedThrow = HIPDNN_STATUS_SUCCESS;
};

class TestEnginePluginResourceManagerApplicabilityFilter
    : public ::testing::TestWithParam<ApplicabilityFilterCase>
{
};

TEST_P(TestEnginePluginResourceManagerApplicabilityFilter, SinglePluginVersionAndFlagMatrix)
{
    const auto& testCase = GetParam();
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("MockPlugin"));
    EXPECT_CALL(*plugin, apiVersion()).WillRepeatedly(::testing::Return(testCase.apiVersion));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlagRead(mockGraphDesc, testCase.flagReadMode);

    if(testCase.hasOverrideExecute >= 0)
    {
        EXPECT_CALL(*plugin, hasOverrideExecute())
            .WillOnce(::testing::Return(testCase.hasOverrideExecute == 1));
    }
    else
    {
        EXPECT_CALL(*plugin, hasOverrideExecute()).Times(0);
    }

    if(testCase.expectedThrow == HIPDNN_STATUS_SUCCESS && !testCase.expectedEngineIds.empty())
    {
        EXPECT_CALL(*plugin, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), _))
            .WillOnce(::testing::Return(testCase.expectedEngineIds));
    }
    else
    {
        EXPECT_CALL(*plugin, getApplicableEngineIds(_, _)).Times(0);
    }

    const EnginePluginResourceManager resourceManager(pluginManager);
    if(testCase.expectedThrow != HIPDNN_STATUS_SUCCESS)
    {
        ASSERT_THROW_HIPDNN_STATUS(resourceManager.getApplicableEngineIds(&mockGraphDesc),
                                   testCase.expectedThrow);
        return;
    }

    const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_EQ(engineIds, testCase.expectedEngineIds);
}

INSTANTIATE_TEST_SUITE_P(
    SinglePlugin,
    TestEnginePluginResourceManagerApplicabilityFilter,
    ::testing::Values(
        ApplicabilityFilterCase{"BaselineExcludedForOverrideGraph",
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                OverrideFlagReadMode::RETURNS_TRUE,
                                -1,
                                {}},
        ApplicabilityFilterCase{"BaselineIncludedForRegularGraph",
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                OverrideFlagReadMode::RETURNS_FALSE,
                                -1,
                                {100}},
        ApplicabilityFilterCase{"BaselineIncludedWhenOverrideFlagUnsupported",
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                OverrideFlagReadMode::THROWS_NOT_SUPPORTED,
                                -1,
                                {100}},
        ApplicabilityFilterCase{"BaselineIncludedWhenOverrideFlagCountZero",
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                OverrideFlagReadMode::RETURNS_COUNT_ZERO,
                                -1,
                                {100}},
        ApplicabilityFilterCase{"OverrideFlagReadFailurePropagates",
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                OverrideFlagReadMode::THROWS_INTERNAL_ERROR,
                                -1,
                                {},
                                HIPDNN_STATUS_INTERNAL_ERROR},
        ApplicabilityFilterCase{"OverrideCapableIncludedForOverrideGraph",
                                hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION,
                                OverrideFlagReadMode::RETURNS_TRUE,
                                1,
                                {100}},
        ApplicabilityFilterCase{"OverrideVersionWithoutSymbolExcludedForOverrideGraph",
                                hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION,
                                OverrideFlagReadMode::RETURNS_TRUE,
                                0,
                                {}},
        ApplicabilityFilterCase{"OverrideCapableIncludedForRegularGraph",
                                hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION,
                                OverrideFlagReadMode::RETURNS_FALSE,
                                -1,
                                {100}}),
    [](const auto& info) { return std::string(info.param.name); });

// Two plugins at K_OVERRIDE_EXECUTE_MIN_API_VERSION both contribute engines for
// an override-flag graph; the filter does not short-circuit.
TEST(TestEnginePluginResourceManager,
     ApplicabilityFilterIncludesAllOverrideCapablePluginsForOverrideGraph)
{
    const auto pluginA = std::make_shared<MockEnginePlugin>();
    const auto pluginB = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{pluginA, pluginB};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*pluginA, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xaaaaaaaa)));
    EXPECT_CALL(*pluginA, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*pluginA, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION));
    EXPECT_CALL(*pluginA, destroyHandle(hipdnnEnginePluginHandle_t(0xaaaaaaaa)));

    EXPECT_CALL(*pluginB, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xbbbbbbbb)));
    EXPECT_CALL(*pluginB, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{200}));
    EXPECT_CALL(*pluginB, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION));
    EXPECT_CALL(*pluginB, destroyHandle(hipdnnEnginePluginHandle_t(0xbbbbbbbb)));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/true);

    EXPECT_CALL(*pluginA, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xaaaaaaaa), _))
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*pluginB, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xbbbbbbbb), _))
        .WillOnce(::testing::Return(std::vector<int64_t>{200}));
    EXPECT_CALL(*pluginA, hasOverrideExecute()).WillOnce(::testing::Return(true));
    EXPECT_CALL(*pluginB, hasOverrideExecute()).WillOnce(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    ASSERT_EQ(engineIds.size(), 2);
    // Order of plugins iteration is unordered_map-defined; assert as set.
    const std::set<int64_t> idSet(engineIds.begin(), engineIds.end());
    EXPECT_EQ(idSet, (std::set<int64_t>{100, 200}));
}

// With no plugins loaded, an override-flag graph yields an empty applicable
// engine list; the caller surfaces NOT_SUPPORTED.
TEST(TestEnginePluginResourceManager, ApplicabilityFilterEmptyWhenNoPluginsLoaded)
{
    std::vector<std::shared_ptr<EnginePlugin>> plugins;
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();
    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/true);

    const EnginePluginResourceManager resourceManager(pluginManager);
    const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_TRUE(engineIds.empty());
}

namespace
{

// Common mock setup for executeOpGraph dispatch tests.
struct DispatchHarness
{
    std::shared_ptr<MockEnginePlugin> plugin;
    std::shared_ptr<MockEnginePluginManager> pluginManager;
    std::vector<std::shared_ptr<EnginePlugin>> pluginsList;
    std::unique_ptr<HipdnnBackendDescriptor> executionPlanWrapper;
    std::unique_ptr<HipdnnBackendDescriptor> variantWrapper;
    std::shared_ptr<MockExecutionPlanDescriptor> mockExecutionPlan;
    std::shared_ptr<MockVariantDescriptor> mockVariantPack;
};

DispatchHarness makeDispatchHarness(int64_t engineId,
                                    hipdnnEnginePluginHandle_t handle,
                                    hipdnnEnginePluginExecutionContext_t execCtx)
{
    DispatchHarness h;
    h.plugin = std::make_shared<MockEnginePlugin>();
    h.pluginsList = {h.plugin};
    h.pluginManager = std::make_shared<MockEnginePluginManager>();

    h.executionPlanWrapper = createDescriptor<MockExecutionPlanDescriptor>();
    h.variantWrapper = createDescriptor<MockVariantDescriptor>();

    h.mockExecutionPlan = MockDescriptorUtility::asDescriptorUnsafe<MockExecutionPlanDescriptor>(
        h.executionPlanWrapper.get());
    h.mockVariantPack
        = MockDescriptorUtility::asDescriptorUnsafe<MockVariantDescriptor>(h.variantWrapper.get());

    EXPECT_CALL(*h.pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(h.pluginsList));
    EXPECT_CALL(*h.plugin, createHandle()).WillOnce(::testing::Return(handle));
    EXPECT_CALL(*h.plugin, getAllEngineIds())
        .WillOnce(::testing::Return(std::vector<int64_t>{engineId}));
    EXPECT_CALL(*h.plugin, destroyHandle(handle));

    EXPECT_CALL(*h.mockExecutionPlan, isFinalized()).WillOnce(::testing::Return(true));
    EXPECT_CALL(*h.mockVariantPack, isFinalized()).WillOnce(::testing::Return(true));

    EXPECT_CALL(*h.mockExecutionPlan, getEngineId()).WillOnce(::testing::Return(engineId));
    // getExecutionContext() is called only on the successful dispatch path (not when dispatch
    // throws before reaching it, e.g. safety-net or bad-param tests).
    EXPECT_CALL(*h.mockExecutionPlan, getExecutionContext())
        .WillRepeatedly(::testing::Return(execCtx));
    return h;
}

enum class DispatchExpectedPath
{
    LEGACY_EXECUTE,
    THROW_BEFORE_EXECUTE
};

struct DispatchCase
{
    const char* name;
    int hasOverrideExecute; // -1: not queried, 0: queried false, 1: queried true.
    bool planOverrideShapeEnabled = true;
    std::vector<int64_t> overrideUniqueIds;
    std::vector<int64_t> overrideShapes;
    std::vector<int64_t> overrideStrides;
    std::vector<int64_t> overrideLengths;
    DispatchExpectedPath expectedPath;
    hipdnnStatus_t expectedThrow = HIPDNN_STATUS_SUCCESS;
    std::string_view apiVersion = hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION;
};

} // namespace

class TestEnginePluginResourceManagerDispatchMatrix : public ::testing::TestWithParam<DispatchCase>
{
};

TEST_P(TestEnginePluginResourceManagerDispatchMatrix, RoutesOrRejectsOverrideDispatch)
{
    const auto& testCase = GetParam();
    const auto h = makeDispatchHarness(/*engineId=*/100,
                                       hipdnnEnginePluginHandle_t(0xdeadbeef),
                                       hipdnnEnginePluginExecutionContext_t(0xcafebabe));

    std::vector<int64_t> tensorIds{1, 2, 3};
    std::vector<const void*> dataPtrs{reinterpret_cast<void*>(0x1000),
                                      reinterpret_cast<void*>(0x2000),
                                      reinterpret_cast<void*>(0x3000)};
    std::vector<int64_t> overrideUniqueIds = testCase.overrideUniqueIds;
    std::vector<int64_t> overrideShapes = testCase.overrideShapes;
    std::vector<int64_t> overrideStrides = testCase.overrideStrides;
    std::vector<int64_t> overrideLengths = testCase.overrideLengths;

    EXPECT_CALL(*h.mockVariantPack, getWorkspace())
        .WillOnce(::testing::Return(reinterpret_cast<void*>(0x4000)));
    EXPECT_CALL(*h.mockVariantPack, getTensorIds()).WillOnce(::testing::ReturnRef(tensorIds));
    EXPECT_CALL(*h.mockVariantPack, getDataPointers()).WillOnce(::testing::ReturnRef(dataPtrs));
    EXPECT_CALL(*h.mockVariantPack, getOverrideUniqueIds())
        .WillOnce(::testing::ReturnRef(overrideUniqueIds));
    EXPECT_CALL(*h.mockVariantPack, getOverrideShapes())
        .WillOnce(::testing::ReturnRef(overrideShapes));
    EXPECT_CALL(*h.mockVariantPack, getOverrideStrides())
        .WillOnce(::testing::ReturnRef(overrideStrides));
    EXPECT_CALL(*h.mockVariantPack, getOverrideLengths())
        .WillOnce(::testing::ReturnRef(overrideLengths));

    const bool hasOverrides = !overrideUniqueIds.empty() || !overrideShapes.empty()
                              || !overrideStrides.empty() || !overrideLengths.empty();
    if(hasOverrides)
    {
        EXPECT_CALL(*h.mockExecutionPlan, isOverrideShapeEnabled())
            .WillOnce(::testing::Return(testCase.planOverrideShapeEnabled));
    }

    if(hasOverrides && testCase.planOverrideShapeEnabled && testCase.hasOverrideExecute >= 0)
    {
        EXPECT_CALL(*h.plugin, hasOverrideExecute())
            .WillOnce(::testing::Return(testCase.hasOverrideExecute == 1));
    }
    else
    {
        EXPECT_CALL(*h.plugin, hasOverrideExecute()).Times(0);
    }

    if(hasOverrides && testCase.planOverrideShapeEnabled && testCase.hasOverrideExecute == 1)
    {
        EXPECT_CALL(*h.plugin, apiVersion()).WillOnce(::testing::Return(testCase.apiVersion));
    }
    else
    {
        EXPECT_CALL(*h.plugin, apiVersion()).Times(0);
    }

    EXPECT_CALL(*h.plugin, executeOpGraphWithOverrides(_, _, _, _, _, _, _, _, _, _)).Times(0);

    if(testCase.expectedPath == DispatchExpectedPath::LEGACY_EXECUTE)
    {
        EXPECT_CALL(*h.plugin,
                    executeOpGraph(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                   hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                                   reinterpret_cast<void*>(0x4000),
                                   ::testing::NotNull(),
                                   static_cast<uint32_t>(3)));
    }
    else
    {
        EXPECT_CALL(*h.plugin, executeOpGraph(_, _, _, _, _)).Times(0);
    }

    const EnginePluginResourceManager resourceManager(h.pluginManager);
    if(testCase.expectedThrow != HIPDNN_STATUS_SUCCESS)
    {
        ASSERT_THROW_HIPDNN_STATUS(
            resourceManager.executeOpGraph(h.executionPlanWrapper.get(), h.variantWrapper.get()),
            testCase.expectedThrow);
        return;
    }

    resourceManager.executeOpGraph(h.executionPlanWrapper.get(), h.variantWrapper.get());
}

INSTANTIATE_TEST_SUITE_P(
    OverrideDispatch,
    TestEnginePluginResourceManagerDispatchMatrix,
    ::testing::Values(DispatchCase{"VersionLiarPluginRejected",
                                   /*hasOverrideExecute=*/0,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1},
                                   {2, 3, 4},
                                   {12, 4, 1},
                                   {3},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_NOT_SUPPORTED},
                      DispatchCase{"NoOverridesRoutesToLegacyEntry",
                                   /*hasOverrideExecute=*/-1,
                                   /*planOverrideShapeEnabled=*/false,
                                   {},
                                   {},
                                   {},
                                   {},
                                   DispatchExpectedPath::LEGACY_EXECUTE},
                      DispatchCase{"NoOverridesRoutesToLegacyEntryWhenPlanOverrideEnabled",
                                   /*hasOverrideExecute=*/-1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {},
                                   {},
                                   {},
                                   {},
                                   DispatchExpectedPath::LEGACY_EXECUTE},
                      DispatchCase{"MismatchedOverrideLengthsRejected",
                                   /*hasOverrideExecute=*/-1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1, 2},
                                   {2, 3, 4, 5},
                                   {12, 4, 1, 1},
                                   {3},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_BAD_PARAM},
                      DispatchCase{"OverrideShapesFlatCountMismatchRejected",
                                   /*hasOverrideExecute=*/1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1},
                                   {2, 3},
                                   {12, 4, 1},
                                   {3},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_BAD_PARAM},
                      DispatchCase{"OverrideStridesFlatCountMismatchRejected",
                                   /*hasOverrideExecute=*/1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1},
                                   {2, 3, 4},
                                   {12, 4, 1, 1},
                                   {3},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_BAD_PARAM},
                      DispatchCase{"ZeroOverrideLengthRejected",
                                   /*hasOverrideExecute=*/1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1},
                                   {},
                                   {},
                                   {0},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_BAD_PARAM_OUT_OF_BOUND},
                      DispatchCase{"OverrideLengthExceedsUint32Rejected",
                                   /*hasOverrideExecute=*/1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1},
                                   {},
                                   {},
                                   {static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_BAD_PARAM_OUT_OF_BOUND},
                      DispatchCase{"OverrideMetadataRejectedWhenPlanNotOverrideEnabled",
                                   /*hasOverrideExecute=*/1,
                                   /*planOverrideShapeEnabled=*/false,
                                   {1},
                                   {2, 3, 4},
                                   {12, 4, 1},
                                   {3},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_NOT_SUPPORTED},
                      DispatchCase{"OldApiVersionWithOverrideSymbolRejected",
                                   /*hasOverrideExecute=*/1,
                                   /*planOverrideShapeEnabled=*/true,
                                   {1},
                                   {2, 3, 4},
                                   {12, 4, 1},
                                   {3},
                                   DispatchExpectedPath::THROW_BEFORE_EXECUTE,
                                   HIPDNN_STATUS_NOT_SUPPORTED,
                                   hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE}),
    [](const auto& info) { return std::string(info.param.name); });

// When the variant pack carries override tensors and the plugin exports the
// override symbol, dispatch must:
//   - call `executeOpGraphWithOverrides` (NOT `executeOpGraph`),
//   - reconstruct per-UID shape/stride pointer arrays from the flat buffers
//     (3 tensors of ranks 3, 4, 4 over an 11-element buffer),
//   - narrow lengths from int64 to uint32,
//   - read each variant-pack accessor exactly once (lifetime / mutation safety).
TEST(TestEnginePluginResourceManager, DispatchRoutesToOverrideEntryWithReconstructedPtrArrays)
{
    const auto h = makeDispatchHarness(/*engineId=*/100,
                                       hipdnnEnginePluginHandle_t(0xdeadbeef),
                                       hipdnnEnginePluginExecutionContext_t(0xcafebabe));

    std::vector<int64_t> tensorIds{1, 2, 3};
    std::vector<const void*> dataPtrs{reinterpret_cast<void*>(0x1000),
                                      reinterpret_cast<void*>(0x2000),
                                      reinterpret_cast<void*>(0x3000)};

    // Three tensors of ranks {3, 4, 4}: flat-buffer offsets are {0, 3, 7}.
    std::vector<int64_t> overrideUniqueIds{1, 2, 3};
    std::vector<int64_t> overrideLengths{3, 4, 4};
    std::vector<int64_t> overrideShapes{// tensor 1 (rank 3)
                                        2,
                                        3,
                                        4,
                                        // tensor 2 (rank 4)
                                        1,
                                        2,
                                        3,
                                        4,
                                        // tensor 3 (rank 4)
                                        5,
                                        6,
                                        7,
                                        8};
    std::vector<int64_t> overrideStrides{// tensor 1
                                         12,
                                         4,
                                         1,
                                         // tensor 2
                                         24,
                                         12,
                                         4,
                                         1,
                                         // tensor 3
                                         336,
                                         56,
                                         8,
                                         1};

    EXPECT_CALL(*h.mockVariantPack, getWorkspace())
        .WillOnce(::testing::Return(reinterpret_cast<void*>(0x4000)));
    EXPECT_CALL(*h.mockVariantPack, getTensorIds()).WillOnce(::testing::ReturnRef(tensorIds));
    EXPECT_CALL(*h.mockVariantPack, getDataPointers()).WillOnce(::testing::ReturnRef(dataPtrs));

    // Each accessor is read exactly once by the dispatch wrapper. WillOnce
    // here doubles as a strict-arity check.
    EXPECT_CALL(*h.mockVariantPack, getOverrideUniqueIds())
        .WillOnce(::testing::ReturnRef(overrideUniqueIds));
    EXPECT_CALL(*h.mockVariantPack, getOverrideShapes())
        .WillOnce(::testing::ReturnRef(overrideShapes));
    EXPECT_CALL(*h.mockVariantPack, getOverrideStrides())
        .WillOnce(::testing::ReturnRef(overrideStrides));
    EXPECT_CALL(*h.mockVariantPack, getOverrideLengths())
        .WillOnce(::testing::ReturnRef(overrideLengths));

    EXPECT_CALL(*h.plugin, hasOverrideExecute()).WillOnce(::testing::Return(true));
    EXPECT_CALL(*h.plugin, apiVersion())
        .WillOnce(::testing::Return(hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION));
    EXPECT_CALL(*h.mockExecutionPlan, isOverrideShapeEnabled()).WillOnce(::testing::Return(true));

    // Capture the call to verify length narrowing and pointer reconstruction.
    EXPECT_CALL(*h.plugin,
                executeOpGraphWithOverrides(hipdnnEnginePluginHandle_t(0xdeadbeef),
                                            hipdnnEnginePluginExecutionContext_t(0xcafebabe),
                                            reinterpret_cast<void*>(0x4000),
                                            ::testing::NotNull(), // deviceBuffers
                                            static_cast<uint32_t>(3), // numDeviceBuffers
                                            static_cast<uint32_t>(3), // numOverrides
                                            ::testing::_, // overrideUniqueIds
                                            ::testing::_, // overrideLengths (uint32)
                                            ::testing::_, // overrideShapes (ptr-array)
                                            ::testing::_)) // overrideStrides (ptr-array)
        .WillOnce(::testing::Invoke([&overrideUniqueIds, &overrideShapes, &overrideStrides](
                                        hipdnnEnginePluginHandle_t,
                                        hipdnnEnginePluginExecutionContext_t,
                                        void*,
                                        const hipdnnPluginDeviceBuffer_t*,
                                        uint32_t,
                                        uint32_t numOverrides,
                                        const int64_t* uniqueIds,
                                        const uint32_t* lengths,
                                        const int64_t* const* shapesPerUid,
                                        const int64_t* const* stridesPerUid) {
            ASSERT_EQ(numOverrides, 3u);
            // Lengths are narrowed to uint32 with values matching the int64 source.
            EXPECT_EQ(lengths[0], 3u);
            EXPECT_EQ(lengths[1], 4u);
            EXPECT_EQ(lengths[2], 4u);
            // unique ids forwarded by-pointer; values match.
            EXPECT_EQ(uniqueIds[0], overrideUniqueIds[0]);
            EXPECT_EQ(uniqueIds[1], overrideUniqueIds[1]);
            EXPECT_EQ(uniqueIds[2], overrideUniqueIds[2]);
            // Per-UID shape pointers reference offsets {0, 3, 7} into the flat
            // shape buffer owned by the variant pack.
            EXPECT_EQ(shapesPerUid[0], overrideShapes.data() + 0);
            EXPECT_EQ(shapesPerUid[1], overrideShapes.data() + 3);
            EXPECT_EQ(shapesPerUid[2], overrideShapes.data() + 7);
            // Stride pointers use the same offsets.
            EXPECT_EQ(stridesPerUid[0], overrideStrides.data() + 0);
            EXPECT_EQ(stridesPerUid[1], overrideStrides.data() + 3);
            EXPECT_EQ(stridesPerUid[2], overrideStrides.data() + 7);
            // Spot-check a value through each pointer to confirm the slice
            // really sees the per-tensor data (lifetime safety: the data
            // is still live at dispatch time).
            EXPECT_EQ(shapesPerUid[1][0], 1);
            EXPECT_EQ(shapesPerUid[2][3], 8);
            EXPECT_EQ(stridesPerUid[1][3], 1);
        }));

    // Legacy entry must NOT be reached.
    EXPECT_CALL(*h.plugin, executeOpGraph(_, _, _, _, _)).Times(0);

    const EnginePluginResourceManager resourceManager(h.pluginManager);
    resourceManager.executeOpGraph(h.executionPlanWrapper.get(), h.variantWrapper.get());
}

// =============================================================================
// `PluginBase` metadata.
// =============================================================================
TEST(TestPluginBase, MockPluginCachedNameUsesDeterministicFallback)
{
    const MockEnginePlugin plugin;

    EXPECT_EQ(plugin.cachedName(), "mock_plugin");
}

// =============================================================================
// `EnginePlugin` API version parsing. These cover the parse helper; the value
// cached at load is covered by `ParsedApiVersionIsCapturedOnceAtLoad` below.
// =============================================================================
TEST(TestEnginePlugin, ParseApiVersionReturnsNulloptAndWarnsForMalformedString)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const auto parsed = MockEnginePlugin::parseApiVersion("not.a.version", "malformed_plugin");

    EXPECT_FALSE(parsed.has_value()) << "Malformed version string must yield nullopt.";
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 1U) << recorder.getRecordedLogsAsString();
    EXPECT_NE(recorder.getRecordedLogsAsString().find("malformed_plugin"), std::string::npos)
        << "The warning must name the plugin: " << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePlugin, ParseApiVersionReturnsParsedValueForWellFormedString)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const auto parsed = MockEnginePlugin::parseApiVersion(
        hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION, "well_formed_plugin");

    ASSERT_TRUE(parsed.has_value()) << "Well-formed version string must parse successfully.";
    EXPECT_EQ(parsed->major, 1);
    EXPECT_EQ(parsed->minor, 1);
    EXPECT_EQ(parsed->patch, 0);
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 0U) << recorder.getRecordedLogsAsString();
}

// Ragged tensor version gating: a plugin at the baseline version is excluded
// when the graph reports ragged tensors, and a plugin at
// K_RAGGED_TENSOR_MIN_API_VERSION is included.
TEST(TestEnginePluginResourceManager, RaggedTensorGraphExcludesBaselinePlugin)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("BaselinePlugin"));
    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(_, _)).Times(0);

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);
    EXPECT_CALL(mockGraphDesc, hasRaggedTensors()).WillRepeatedly(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_TRUE(engineIds.empty());
}

TEST(TestEnginePluginResourceManager, RaggedTensorGraphIncludesRaggedCapablePlugin)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("RaggedPlugin"));
    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), _))
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);
    EXPECT_CALL(mockGraphDesc, hasRaggedTensors()).WillRepeatedly(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    ASSERT_EQ(engineIds.size(), 1u);
    EXPECT_EQ(engineIds[0], 100);
}

TEST(TestEnginePluginResourceManager, NonRaggedGraphUnaffectedByRaggedVersionConstant)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("BaselinePlugin"));
    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), _))
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));

    // Non-ragged graph: hasRaggedTensors() defaults to the real base-class
    // accessor, which reports false for a descriptor with no ragged tensors.
    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);

    const EnginePluginResourceManager resourceManager(pluginManager);
    auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    ASSERT_EQ(engineIds.size(), 1u);
    EXPECT_EQ(engineIds[0], 100);
}

// Ragged-offset-multiplier version gating: the multiplier floor
// (K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION) dominates the ragged floor, so a
// ragged-capable plugin one minor below it is still excluded, and a plugin at
// the multiplier floor is included.
TEST(TestEnginePluginResourceManager, RaggedOffsetMultiplierGraphExcludesPreMultiplierPlugin)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("RaggedPlugin"));
    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(_, _)).Times(0);

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);
    EXPECT_CALL(mockGraphDesc, hasRaggedOffsetMultiplier()).WillRepeatedly(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_TRUE(engineIds.empty());
}

TEST(TestEnginePluginResourceManager, RaggedOffsetMultiplierGraphIncludesMultiplierCapablePlugin)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("MultiplierPlugin"));
    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(
            ::testing::Return(hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), _))
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);
    EXPECT_CALL(mockGraphDesc, hasRaggedOffsetMultiplier()).WillRepeatedly(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    ASSERT_EQ(engineIds.size(), 1u);
    EXPECT_EQ(engineIds[0], 100);
}

// A cu_seq_len graph needs a plugin at or above K_CU_SEQ_LEN_MIN_API_VERSION. Older plugins
// would silently ignore the fields, so they must be excluded before getApplicableEngineIds.
// - 1.4.0: the ragged-offset multiplier floor, the newest graph-feature floor below cu_seq_len.
// - 1.5.0: UHD prediction entry points; a graph-feature-free release with no cu_seq_len support.
namespace
{
void expectCuSeqLenGraphExcludesPluginAt(std::string_view pluginApiVersion)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("PreCuSeqLenPlugin"));
    EXPECT_CALL(*plugin, apiVersion()).WillRepeatedly(::testing::Return(pluginApiVersion));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(_, _)).Times(0);

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);
    EXPECT_CALL(mockGraphDesc, hasCuSeqLen()).WillRepeatedly(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_TRUE(engineIds.empty());
}
} // namespace

TEST(TestEnginePluginResourceManager, CuSeqLenGraphExcludesPluginAtRaggedOffsetMultiplierFloor)
{
    expectCuSeqLenGraphExcludesPluginAt(hipdnn_plugin_sdk::K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION);
}

TEST(TestEnginePluginResourceManager, CuSeqLenGraphExcludesUhdApiVersionPlugin)
{
    expectCuSeqLenGraphExcludesPluginAt("1.5.0");
}

TEST(TestEnginePluginResourceManager, CuSeqLenGraphIncludesCuSeqLenCapablePlugin)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("CuSeqLenPlugin"));
    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_CU_SEQ_LEN_MIN_API_VERSION));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), _))
        .WillOnce(::testing::Return(std::vector<int64_t>{100}));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    programOverrideFlag(mockGraphDesc, /*flag=*/false);
    EXPECT_CALL(mockGraphDesc, hasCuSeqLen()).WillRepeatedly(::testing::Return(true));

    const EnginePluginResourceManager resourceManager(pluginManager);
    auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    ASSERT_EQ(engineIds.size(), 1u);
    EXPECT_EQ(engineIds[0], 100);
}

// =============================================================================
// Ragged-tensor applicability filter (mock-based matrix).
//
// Mirrors the override-dispatch matrix (RoutesOrRejectsOverrideDispatch): drives
// the version-gating logic in getApplicableEngineIds() in isolation by mocking
// GraphDescriptor::hasRaggedTensors() directly, rather than building a descriptor
// containing an actual ragged tensor (covered by the standalone tests above and
// by TestGraphDescriptor). A graph reporting ragged tensors requires a plugin
// advertising at least K_RAGGED_TENSOR_MIN_API_VERSION; otherwise the baseline
// applies.
// =============================================================================
namespace
{

// Whether the plugin's hasOverrideExecute() capability is expected to be queried,
// and with what result. It is only queried when the graph enables override-shape
// and the plugin has already cleared the version gate.
enum class OverrideExecuteQuery
{
    NOT_QUERIED,
    RETURNS_FALSE,
    RETURNS_TRUE,
};

struct RaggedApplicabilityCase
{
    const char* name;
    bool raggedEnabled;
    std::string_view apiVersion;
    std::vector<int64_t> expectedEngineIds; // empty => plugin excluded
    bool overrideEnabled = false;
    OverrideExecuteQuery overrideExecuteQuery = OverrideExecuteQuery::NOT_QUERIED;
};

} // namespace

class TestEnginePluginResourceManagerRaggedApplicabilityMatrix
    : public ::testing::TestWithParam<RaggedApplicabilityCase>
{
};

TEST_P(TestEnginePluginResourceManagerRaggedApplicabilityMatrix, RoutesOrRejectsRaggedApplicability)
{
    const auto& testCase = GetParam();
    const auto plugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillOnce(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*plugin, getAllEngineIds()).WillOnce(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("MockPlugin"));
    EXPECT_CALL(*plugin, apiVersion()).WillRepeatedly(::testing::Return(testCase.apiVersion));
    EXPECT_CALL(*plugin, destroyHandle(hipdnnEnginePluginHandle_t(0xdeadbeef)));

    MockGraphDescriptor mockGraphDesc;
    const hipdnnPluginConstData_t fakeSerializedData
        = {reinterpret_cast<const void*>("fake_graph_data"), 15};
    EXPECT_CALL(mockGraphDesc, getSerializedGraph())
        .WillOnce(::testing::Return(fakeSerializedData));
    // The override-shape flag is read first (via getAttribute). Most cases keep it
    // off so only the ragged-tensor gate decides applicability; the combined
    // override+ragged cases turn it on to exercise the version-max composition.
    programOverrideFlag(mockGraphDesc, testCase.overrideEnabled);
    EXPECT_CALL(mockGraphDesc, hasRaggedTensors())
        .WillRepeatedly(::testing::Return(testCase.raggedEnabled));

    switch(testCase.overrideExecuteQuery)
    {
    case OverrideExecuteQuery::NOT_QUERIED:
        EXPECT_CALL(*plugin, hasOverrideExecute()).Times(0);
        break;
    case OverrideExecuteQuery::RETURNS_FALSE:
        EXPECT_CALL(*plugin, hasOverrideExecute()).WillOnce(::testing::Return(false));
        break;
    case OverrideExecuteQuery::RETURNS_TRUE:
        EXPECT_CALL(*plugin, hasOverrideExecute()).WillOnce(::testing::Return(true));
        break;
    default:
        FAIL();
    }

    if(!testCase.expectedEngineIds.empty())
    {
        EXPECT_CALL(*plugin, getApplicableEngineIds(hipdnnEnginePluginHandle_t(0xdeadbeef), _))
            .WillOnce(::testing::Return(testCase.expectedEngineIds));
    }
    else
    {
        EXPECT_CALL(*plugin, getApplicableEngineIds(_, _)).Times(0);
    }

    const EnginePluginResourceManager resourceManager(pluginManager);
    const auto engineIds = resourceManager.getApplicableEngineIds(&mockGraphDesc);
    EXPECT_EQ(engineIds, testCase.expectedEngineIds);
}

INSTANTIATE_TEST_SUITE_P(
    RaggedApplicability,
    TestEnginePluginResourceManagerRaggedApplicabilityMatrix,
    ::testing::Values(
        RaggedApplicabilityCase{"BaselineExcludedForRaggedGraph",
                                /*raggedEnabled=*/true,
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                {}},
        RaggedApplicabilityCase{"OverrideMinExcludedForRaggedGraph",
                                /*raggedEnabled=*/true,
                                hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION,
                                {}},
        RaggedApplicabilityCase{"RaggedMinIncludedForRaggedGraph",
                                /*raggedEnabled=*/true,
                                hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION,
                                {100}},
        RaggedApplicabilityCase{"AboveRaggedMinIncludedForRaggedGraph",
                                /*raggedEnabled=*/true,
                                std::string_view{"1.3.0"},
                                {100}},
        RaggedApplicabilityCase{"BaselineIncludedForNonRaggedGraph",
                                /*raggedEnabled=*/false,
                                hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE,
                                {100}},
        // Combined override + ragged: the required version is the MAX of both
        // features' minimums (ragged, 1.2.0), not whichever an if-chain checks
        // first. An override-min (1.1.0) plugin is rejected by the version gate
        // before its override capability is even queried.
        RaggedApplicabilityCase{"OverrideMinExcludedForOverrideAndRaggedGraph",
                                /*raggedEnabled=*/true,
                                hipdnn_plugin_sdk::K_OVERRIDE_EXECUTE_MIN_API_VERSION,
                                {},
                                /*overrideEnabled=*/true,
                                OverrideExecuteQuery::NOT_QUERIED},
        // A ragged-min (1.2.0) plugin clears the version gate; with override also
        // enabled its override capability is then queried and, being present,
        // the plugin is included.
        RaggedApplicabilityCase{"RaggedMinIncludedForOverrideAndRaggedGraph",
                                /*raggedEnabled=*/true,
                                hipdnn_plugin_sdk::K_RAGGED_TENSOR_MIN_API_VERSION,
                                {100},
                                /*overrideEnabled=*/true,
                                OverrideExecuteQuery::RETURNS_TRUE}),
    [](const auto& info) { return std::string(info.param.name); });

// ---------------------------------------------------------------------------
// Engine name resolution, driven through getEngineInfos() (no graph, so no
// EngineDetails candidate).
// ---------------------------------------------------------------------------

namespace
{

const auto K_HARNESS_HANDLE = hipdnnEnginePluginHandle_t(0xdeadbeef);
const auto K_HARNESS_SECOND_HANDLE = hipdnnEnginePluginHandle_t(0xcafebabe);

/// One mock engine plugin behind a mock plugin manager. The plugin vector is a
/// member because getPlugins() hands back a reference to it.
struct SingleEnginePluginHarness
{
    explicit SingleEnginePluginHarness(int64_t engineId)
        : SingleEnginePluginHarness(std::vector<int64_t>{engineId})
    {
    }

    explicit SingleEnginePluginHarness(std::vector<int64_t> engineIds)
    {
        EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));
        EXPECT_CALL(*plugin, createHandle()).WillOnce(::testing::Return(K_HARNESS_HANDLE));
        EXPECT_CALL(*plugin, getAllEngineIds())
            .WillRepeatedly(::testing::Return(std::move(engineIds)));
        EXPECT_CALL(*plugin, destroyHandle(::testing::Eq(K_HARNESS_HANDLE)));
    }

    /// Stubs the plugin identity that getEngineInfos() copies into every row. The
    /// resolveEngineName() cases read none of those fields and leave the plugin
    /// nameless, so cachedName() reports its "mock_plugin" fallback there.
    void stubIdentity(const char* pluginName, const char* pluginVersion) const
    {
        EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return(pluginName));
        EXPECT_CALL(*plugin, version()).WillRepeatedly(::testing::Return(pluginVersion));
        EXPECT_CALL(*plugin, type()).WillRepeatedly(::testing::Return(HIPDNN_PLUGIN_TYPE_ENGINE));
    }

    std::shared_ptr<MockEnginePlugin> plugin = std::make_shared<MockEnginePlugin>();
    std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};
};

/// Two-plugin counterpart. The handles differ because the resource manager drops
/// a plugin whose handle collides with one already registered.
struct DualEnginePluginHarness
{
    DualEnginePluginHarness(int64_t firstEngineId, int64_t secondEngineId)
    {
        EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));
        stubPlugin(firstPlugin, firstEngineId, K_HARNESS_HANDLE);
        stubPlugin(secondPlugin, secondEngineId, K_HARNESS_SECOND_HANDLE);
    }

    static void stubPlugin(const std::shared_ptr<MockEnginePlugin>& plugin,
                           int64_t engineId,
                           hipdnnEnginePluginHandle_t handle)
    {
        EXPECT_CALL(*plugin, createHandle()).WillOnce(::testing::Return(handle));
        EXPECT_CALL(*plugin, getAllEngineIds())
            .WillRepeatedly(::testing::Return(std::vector<int64_t>{engineId}));
        EXPECT_CALL(*plugin, type()).WillRepeatedly(::testing::Return(HIPDNN_PLUGIN_TYPE_ENGINE));
        EXPECT_CALL(*plugin, destroyHandle(::testing::Eq(handle)));
    }

    std::shared_ptr<MockEnginePlugin> firstPlugin = std::make_shared<MockEnginePlugin>();
    std::shared_ptr<MockEnginePlugin> secondPlugin = std::make_shared<MockEnginePlugin>();
    std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{firstPlugin, secondPlugin};
};

} // namespace

namespace
{
struct SdpaBwdRoutingCase
{
    const char* name;
    bool admitsOldPlugin;
    bool withSink = false;
    bool withDsink = false;
    bool withRngDump = false;
    bool deterministic = false;
};

class TestEnginePluginResourceManagerSdpaBwdFloor : public TestWithParam<SdpaBwdRoutingCase>
{
protected:
    static constexpr int64_t K_OLD_ENGINE = 100;
    static constexpr int64_t K_CURRENT_ENGINE = 200;

    void SetUp() override
    {
        using hipdnn_flatbuffers_sdk::data_objects::DataType;
        using hipdnn_test_sdk::utilities::createValidSdpaBwdGraph;
        const auto& testCase = GetParam();
        const std::vector<int64_t> dims{2, 8, 16, 64};
        const std::vector<int64_t> strides{8192, 1024, 64, 1};
        const auto builder = createValidSdpaBwdGraph(dims,
                                                     strides,
                                                     dims,
                                                     strides,
                                                     dims,
                                                     strides,
                                                     dims,
                                                     strides,
                                                     DataType::HALF,
                                                     /*withScale=*/false,
                                                     /*alibiMask=*/false,
                                                     /*paddingMask=*/false,
                                                     /*causalMask=*/false,
                                                     /*overrideShapeEnabled=*/false,
                                                     testCase.withSink,
                                                     testCase.withDsink,
                                                     testCase.withRngDump,
                                                     testCase.deterministic);
        ASSERT_NO_THROW(_graph.deserializeGraph(builder.GetBufferPointer(), builder.GetSize()));
        ASSERT_NO_THROW(_graph.buildSerializedGraph());

        EXPECT_CALL(*_plugins.firstPlugin, apiVersion())
            .WillRepeatedly(Return(std::string_view{"1.6.0"}));
        EXPECT_CALL(*_plugins.secondPlugin, apiVersion())
            .WillRepeatedly(Return(std::string_view{"1.7.0"}));
        ON_CALL(*_plugins.firstPlugin, getApplicableEngineIds(K_HARNESS_HANDLE, _))
            .WillByDefault(Return(std::vector<int64_t>{K_OLD_ENGINE}));
        EXPECT_CALL(*_plugins.firstPlugin, getApplicableEngineIds(K_HARNESS_HANDLE, _))
            .Times(testCase.admitsOldPlugin ? 1 : 0);
        EXPECT_CALL(*_plugins.secondPlugin, getApplicableEngineIds(K_HARNESS_SECOND_HANDLE, _))
            .WillOnce(Return(std::vector<int64_t>{K_CURRENT_ENGINE}));
    }

    const DualEnginePluginHarness _plugins{K_OLD_ENGINE, K_CURRENT_ENGINE};
    GraphDescriptor _graph;
};
} // namespace

TEST_P(TestEnginePluginResourceManagerSdpaBwdFloor, FiltersEnumeration)
{
    const EnginePluginResourceManager resources(_plugins.pluginManager);
    const auto engineIds = resources.getApplicableEngineIds(&_graph, /*findFirst=*/false);
    if(GetParam().admitsOldPlugin)
    {
        EXPECT_THAT(engineIds, UnorderedElementsAre(K_OLD_ENGINE, K_CURRENT_ENGINE));
    }
    else
    {
        EXPECT_THAT(engineIds, ElementsAre(K_CURRENT_ENGINE));
    }
}

TEST_P(TestEnginePluginResourceManagerSdpaBwdFloor, FiltersPinnedEngine)
{
    const EnginePluginResourceManager resources(_plugins.pluginManager);
    EXPECT_EQ(resources.isEngineApplicable(K_OLD_ENGINE, &_graph), GetParam().admitsOldPlugin);
    EXPECT_TRUE(resources.isEngineApplicable(K_CURRENT_ENGINE, &_graph));
}

INSTANTIATE_TEST_SUITE_P(
    SdpaBwdFeatures,
    TestEnginePluginResourceManagerSdpaBwdFloor,
    Values(SdpaBwdRoutingCase{"Default", true},
           SdpaBwdRoutingCase{"SinkOnly", true, true},
           SdpaBwdRoutingCase{"Dsink", false, true, true},
           SdpaBwdRoutingCase{"RngDump", false, false, false, true},
           SdpaBwdRoutingCase{"Deterministic", false, false, false, false, true}),
    [](const TestParamInfo<SdpaBwdRoutingCase>& info) { return info.param.name; });

TEST(TestEnginePluginResourceManager, GetEngineInfosUsesPluginSuppliedEngineName)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, apiVersion())
        .WillRepeatedly(::testing::Return(HIPDNN_ENGINE_API_VERSION));
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("PLUGIN_SUPPLIED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineId, 100);
        EXPECT_EQ(infos[0].engineName, "PLUGIN_SUPPLIED_ENGINE");
        EXPECT_EQ(infos[0].pluginName, "test-plugin");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosFallsBackToHexWhenPluginExportsNoEngineName)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    // A plugin that never exported the symbol reaches the hexadecimal fallback
    // with the entry point untouched. apiVersion() is never consulted, because
    // naming turns on symbol presence alone.
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*harness.plugin, apiVersion()).Times(0);
    EXPECT_CALL(*harness.plugin, getEngineName(::testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineId, 100);
        EXPECT_EQ(infos[0].engineName, "0x0000000000000064");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosNamesAnEngineWhosePluginHasNoHandle)
{
    // A plugin whose createHandle() fails is absent from the routing maps, but
    // enumeration walks the accepted set, so its engines are still listed. Names
    // come from load-time ownership, which no handle is involved in, so the
    // engine is listed under its own name rather than the hexadecimal fallback.
    const auto plugin = std::make_shared<MockEnginePlugin>();
    const auto pluginManager = std::make_shared<MockEnginePluginManager>();
    const std::vector<std::shared_ptr<EnginePlugin>> plugins{plugin};

    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));
    EXPECT_CALL(*plugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(nullptr)));
    EXPECT_CALL(*plugin, destroyHandle(::testing::_)).Times(0);
    EXPECT_CALL(*plugin, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("handleless-plugin"));
    EXPECT_CALL(*plugin, version()).WillRepeatedly(::testing::Return("1.0"));
    EXPECT_CALL(*plugin, type()).WillRepeatedly(::testing::Return(HIPDNN_PLUGIN_TYPE_ENGINE));
    EXPECT_CALL(*plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("HANDLELESS_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineId, 100);
        EXPECT_EQ(infos[0].engineName, "HANDLELESS_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosUsesEngineNameRegardlessOfReportedApiVersion)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    // A plugin reporting the 1.0.0 baseline, which is what every plugin that omits
    // HIPDNN_PLUGIN_API_VERSION reports. Tier 1 is still taken: the predicate is
    // symbol presence, not API version.
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("BASELINE_NAMED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineName, "BASELINE_NAMED_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosOmitsEnginesDroppedAtLoad)
{
    // Engine 100 lost admission. Enumeration follows the accepted set rather than
    // what the plugin declares, so only engine 300 is reported.
    const SingleEnginePluginHarness harness(std::vector<int64_t>{300, 100});
    harness.stubIdentity("test-plugin", "1.0");
    harness.pluginManager->setAcceptedEngineIds(*harness.plugin, {300});

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineId, 300);
    }
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameDoesNotResolveADroppedEngine)
{
    // A dropped engine is missing from the reverse index too, so its hexadecimal
    // name no longer resolves.
    const SingleEnginePluginHarness harness(std::vector<int64_t>{300, 100});
    harness.stubIdentity("test-plugin", "1.0");
    harness.pluginManager->setAcceptedEngineIds(*harness.plugin, {300});

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_FALSE(resourceManager.findEngineIdByName("0x0000000000000064").has_value());
        EXPECT_TRUE(resourceManager.findEngineIdByName("0x000000000000012C").has_value());
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosAcceptsPluginNameWhoseHashMatchesId)
{
    // A plugin that derived its engine ID from the name, as production plugins
    // do: the hash matches, so no mismatch diagnostic applies.
    const int64_t matchingId = hipdnn_data_sdk::utilities::engineNameToId("HASH_MATCHED_ENGINE");

    const SingleEnginePluginHarness harness(matchingId);
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, apiVersion())
        .WillRepeatedly(::testing::Return(HIPDNN_ENGINE_API_VERSION));
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(matchingId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("HASH_MATCHED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineId, matchingId);
        EXPECT_EQ(infos[0].engineName, "HASH_MATCHED_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosFallsBackToHexWhenPluginDeclinesToName)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, apiVersion())
        .WillRepeatedly(::testing::Return(HIPDNN_ENGINE_API_VERSION));

    // The entry point exists but has no name for this particular engine. That is
    // an ordinary answer, and resolution continues to the next tier.
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineName, "0x0000000000000064");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosSortsByResolvedNameNotEngineId)
{
    // Engine 200 is named "AAA_ENGINE" and engine 100 "ZZZ_ENGINE", so the name
    // order is the exact reverse of both the ID order and the hexadecimal order
    // ("0x0000000000000064" < "0x00000000000000C8"). Nothing but the resolved name
    // can produce the expected sequence.
    const DualEnginePluginHarness harness(200, 100);

    EXPECT_CALL(*harness.firstPlugin, name()).WillRepeatedly(::testing::Return("plugin-alpha"));
    EXPECT_CALL(*harness.firstPlugin, version()).WillRepeatedly(::testing::Return("2.0"));
    EXPECT_CALL(*harness.firstPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(HIPDNN_ENGINE_API_VERSION));
    EXPECT_CALL(*harness.firstPlugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.firstPlugin, getEngineName(200))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("AAA_ENGINE")));

    EXPECT_CALL(*harness.secondPlugin, name()).WillRepeatedly(::testing::Return("plugin-beta"));
    EXPECT_CALL(*harness.secondPlugin, version()).WillRepeatedly(::testing::Return("3.0"));
    EXPECT_CALL(*harness.secondPlugin, apiVersion())
        .WillRepeatedly(::testing::Return(HIPDNN_ENGINE_API_VERSION));
    EXPECT_CALL(*harness.secondPlugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.secondPlugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("ZZZ_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 2);

        EXPECT_EQ(infos[0].engineId, 200);
        EXPECT_EQ(infos[0].engineName, "AAA_ENGINE");
        EXPECT_EQ(infos[0].pluginName, "plugin-alpha");

        EXPECT_EQ(infos[1].engineId, 100);
        EXPECT_EQ(infos[1].engineName, "ZZZ_ENGINE");
        EXPECT_EQ(infos[1].pluginName, "plugin-beta");
    }
}

TEST(TestEnginePluginResourceManager, GetEngineInfosOrdersHexFallbackAgainstNamedEngines)
{
    const SingleEnginePluginHarness harness(std::vector<int64_t>{300, 100});
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, apiVersion())
        .WillRepeatedly(::testing::Return(HIPDNN_ENGINE_API_VERSION));

    // One plugin, one engine named and one not: a declared name and a hexadecimal
    // fallback coexist in a single result set and sort together as plain strings.
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(300))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("NAMED_ENGINE")));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 2);

        // '0' (0x30) precedes 'N' (0x4E), so the hexadecimal fallback sorts ahead
        // of the name even though its engine was reported second.
        EXPECT_EQ(infos[0].engineId, 100);
        EXPECT_EQ(infos[0].engineName, "0x0000000000000064");

        EXPECT_EQ(infos[1].engineId, 300);
        EXPECT_EQ(infos[1].engineName, "NAMED_ENGINE");
    }
}

// ---------------------------------------------------------------------------
// Name -> ID resolution. findEngineIdByName() inverts getEngineInfos() exactly:
// a plugin declares names through one channel only, so the enumeration cannot
// hold a name the index has never seen.
// ---------------------------------------------------------------------------

TEST(TestEnginePluginResourceManager, FindEngineIdByNameResolvesPluginSuppliedEngineName)
{
    // Admission requires the ID to be the hash of the name, so the fixture derives
    // it that way.
    const int64_t engineId = hipdnn_data_sdk::utilities::engineNameToId("PLUGIN_SUPPLIED_ENGINE");

    const SingleEnginePluginHarness harness(engineId);
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(engineId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("PLUGIN_SUPPLIED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        const auto resolved = resourceManager.findEngineIdByName("PLUGIN_SUPPLIED_ENGINE");

        ASSERT_TRUE(resolved.has_value());
        EXPECT_EQ(*resolved, engineId);
    }
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameResolvesHexFallbackName)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    // An unnamed engine is enumerated under its hexadecimal ID, so that string has
    // to resolve too or the index would not be a true inverse of getEngineInfos().
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        const auto resolved = resourceManager.findEngineIdByName("0x0000000000000064");

        ASSERT_TRUE(resolved.has_value());
        EXPECT_EQ(*resolved, 100);
    }
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameInvertsEveryEnumeratedName)
{
    const SingleEnginePluginHarness harness(std::vector<int64_t>{300, 100});
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(300))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("NAMED_ENGINE")));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        // The invariant that makes the API usable: whatever a caller reads out of
        // the enumeration can be fed straight back in. Both a declared name and a
        // hexadecimal fallback are present here.
        for(const auto& info : resourceManager.getEngineInfos())
        {
            const auto resolved = resourceManager.findEngineIdByName(info.engineName);

            ASSERT_TRUE(resolved.has_value()) << "unresolved name: " << info.engineName;
            EXPECT_EQ(*resolved, info.engineId);
        }
    }
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameRejectsUnknownAndEmptyNames)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("PLUGIN_SUPPLIED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_FALSE(resourceManager.findEngineIdByName("NO_SUCH_ENGINE").has_value());
        EXPECT_FALSE(resourceManager.findEngineIdByName("").has_value());

        // Names are matched exactly; no case folding and no partial matches.
        EXPECT_FALSE(resourceManager.findEngineIdByName("plugin_supplied_engine").has_value());
        EXPECT_FALSE(resourceManager.findEngineIdByName("PLUGIN_SUPPLIED").has_value());
    }
}

TEST(TestEnginePluginResourceManager, FindEngineNameByIdResolvesPluginSuppliedEngineName)
{
    const int64_t engineId = hipdnn_data_sdk::utilities::engineNameToId("PLUGIN_SUPPLIED_ENGINE");

    const SingleEnginePluginHarness harness(engineId);
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(engineId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("PLUGIN_SUPPLIED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        const auto resolved = resourceManager.findEngineNameById(engineId);

        ASSERT_TRUE(resolved.has_value());
        EXPECT_EQ(*resolved, "PLUGIN_SUPPLIED_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, FindEngineNameByIdResolvesHexFallbackName)
{
    const SingleEnginePluginHarness harness(100);
    harness.stubIdentity("test-plugin", "1.0");

    // An unnamed engine still has a name on this API: the same hexadecimal
    // spelling the enumeration reports.
    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        const auto resolved = resourceManager.findEngineNameById(100);

        ASSERT_TRUE(resolved.has_value());
        EXPECT_EQ(*resolved, "0x0000000000000064");
    }
}

TEST(TestEnginePluginResourceManager, FindEngineNameByIdRoundTripsWithFindEngineIdByName)
{
    const SingleEnginePluginHarness harness(std::vector<int64_t>{300, 100});
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(300))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("NAMED_ENGINE")));
    EXPECT_CALL(*harness.plugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        // Either direction, from either end, lands back where it began. Covers a
        // declared name and a hexadecimal fallback in one sweep.
        for(const auto& info : resourceManager.getEngineInfos())
        {
            const auto name = resourceManager.findEngineNameById(info.engineId);
            ASSERT_TRUE(name.has_value()) << "unnamed engine ID: " << info.engineId;
            EXPECT_EQ(*name, info.engineName);

            const auto id = resourceManager.findEngineIdByName(*name);
            ASSERT_TRUE(id.has_value()) << "unresolved name: " << *name;
            EXPECT_EQ(*id, info.engineId);
        }
    }
}

TEST(TestEnginePluginResourceManager, FindEngineNameByIdRejectsUnknownAndDroppedEngines)
{
    // The impostor's ID is not the hash of the name it reports, so admission
    // leaves it out of the accepted set. The plugin still answers the entry
    // point for it, so resolveEngineName() would name it; the lookup must not.
    const int64_t liveId = hipdnn_data_sdk::utilities::engineNameToId("LIVE_ENGINE");
    const int64_t droppedId = liveId + 1;

    const SingleEnginePluginHarness harness(std::vector<int64_t>{liveId, droppedId});
    harness.stubIdentity("test-plugin", "1.0");
    harness.pluginManager->setAcceptedEngineIds(*harness.plugin, {liveId});

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(liveId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("LIVE_ENGINE")));
    EXPECT_CALL(*harness.plugin, getEngineName(droppedId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("LIVE_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_TRUE(resourceManager.findEngineNameById(liveId).has_value());
        EXPECT_FALSE(resourceManager.findEngineNameById(droppedId).has_value());

        // An ID no plugin ever declared.
        EXPECT_FALSE(resourceManager.findEngineNameById(999999).has_value());
    }
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameIsUnambiguousAcrossPlugins)
{
    // A name hashes to the ID its engine was admitted under, so the index cannot
    // hold one name twice: each name resolves to its own plugin's engine.
    const int64_t alphaId = hipdnn_data_sdk::utilities::engineNameToId("ALPHA_ENGINE");
    const int64_t betaId = hipdnn_data_sdk::utilities::engineNameToId("BETA_ENGINE");

    const DualEnginePluginHarness harness(alphaId, betaId);

    EXPECT_CALL(*harness.firstPlugin, name()).WillRepeatedly(::testing::Return("plugin-alpha"));
    EXPECT_CALL(*harness.firstPlugin, version()).WillRepeatedly(::testing::Return("2.0"));
    EXPECT_CALL(*harness.firstPlugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.firstPlugin, getEngineName(alphaId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("ALPHA_ENGINE")));

    EXPECT_CALL(*harness.secondPlugin, name()).WillRepeatedly(::testing::Return("plugin-beta"));
    EXPECT_CALL(*harness.secondPlugin, version()).WillRepeatedly(::testing::Return("3.0"));
    EXPECT_CALL(*harness.secondPlugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.secondPlugin, getEngineName(betaId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("BETA_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_EQ(resourceManager.findEngineIdByName("ALPHA_ENGINE"), alphaId);
        EXPECT_EQ(resourceManager.findEngineIdByName("BETA_ENGINE"), betaId);
    }
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameIsUnambiguousWithAHexadecimalDeclaredName)
{
    // The declared name hashes to its own engine's ID, so admission keeps it, yet it
    // is also the hexadecimal name unnamed engine 100 is listed under.
    const int64_t unnamedId = 100;
    const std::string hexName = hipdnn_data_sdk::utilities::formatEngineIdHex(unnamedId);
    const int64_t declaredId = hipdnn_data_sdk::utilities::engineNameToId(hexName);

    const SingleEnginePluginHarness harness(std::vector<int64_t>{unnamedId, declaredId});
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(unnamedId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));
    EXPECT_CALL(*harness.plugin, getEngineName(declaredId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>(hexName)));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        const auto infos = resourceManager.getEngineInfos();
        ASSERT_EQ(infos.size(), 2U);
        EXPECT_NE(infos[0].engineName, infos[1].engineName);

        // The enumeration, the reverse index, the resolver and the string-to-ID
        // conversion the frontend uses agree on each engine.
        for(const auto& info : infos)
        {
            EXPECT_EQ(resourceManager.findEngineIdByName(info.engineName), info.engineId)
                << "engine name: " << info.engineName;
            EXPECT_EQ(resourceManager.resolveEngineName(info.engineId, std::nullopt),
                      info.engineName);
            EXPECT_EQ(hipdnn_data_sdk::utilities::engineNameOrIdToId(info.engineName),
                      info.engineId)
                << "engine name: " << info.engineName;
        }

        // engineNameOrIdToId() reads that string as engine 100, so that engine keeps it.
        EXPECT_EQ(resourceManager.findEngineIdByName(hexName), unnamedId);
        EXPECT_EQ(resourceManager.findEngineNameById(declaredId),
                  hipdnn_data_sdk::utilities::formatEngineIdHex(declaredId));
    }
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameReplacesADecimalDeclaredName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    // A decimal spelling reads back as engine 100 rather than as the engine
    // declaring it, even though it hashes to that engine's ID.
    const int64_t unnamedId = 100;
    const std::string decimalName = "100";
    const int64_t declaredId = hipdnn_data_sdk::utilities::engineNameToId(decimalName);
    const std::string declaredHex = hipdnn_data_sdk::utilities::formatEngineIdHex(declaredId);

    const SingleEnginePluginHarness harness(std::vector<int64_t>{unnamedId, declaredId});
    harness.stubIdentity("test-plugin", "1.0");

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(unnamedId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));
    EXPECT_CALL(*harness.plugin, getEngineName(declaredId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>(decimalName)));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_EQ(resourceManager.resolveEngineName(declaredId, std::nullopt), declaredHex);
        EXPECT_EQ(resourceManager.findEngineNameById(declaredId), declaredHex);
        EXPECT_EQ(resourceManager.findEngineIdByName(declaredHex), declaredId);
        EXPECT_FALSE(resourceManager.findEngineIdByName(decimalName).has_value());
    }

    // The plugin, the engine and the refused name are all named.
    const std::string recordedLogs = recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "hipdnnEnginePluginGetEngineName"))
        << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("mock_plugin")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining(declaredHex)) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("'100'")) << recordedLogs;
}

TEST(TestEnginePluginResourceManager, FindEngineIdByNameReturnsNulloptWhenNoEnginesAreLoaded)
{
    const std::vector<std::shared_ptr<EnginePlugin>> plugins;
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();
    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));

    const EnginePluginResourceManager resourceManager(pluginManager);

    EXPECT_TRUE(resourceManager.getEngineInfos().empty());
    EXPECT_FALSE(resourceManager.findEngineIdByName("ANY_ENGINE").has_value());
}

// ---------------------------------------------------------------------------
// The EngineDetails.name candidate, which records a name but never confers one.
// Reached by calling resolveEngineName() directly, since getEngineInfos() always
// passes nullopt.
// ---------------------------------------------------------------------------

TEST(TestEnginePluginResourceManager, ResolveEngineNameRefusesUndeclaredEngineDetailsName)
{
    const int64_t engineId = hipdnn_data_sdk::utilities::engineNameToId("DETAILS_NAMED_ENGINE");
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*harness.plugin, getEngineName(::testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        // The candidate is well formed and hashes to the engine it describes, and
        // is still refused: the plugin never declared it through the entry point,
        // the only channel load-time admission can inspect.
        EXPECT_EQ(
            resourceManager.resolveEngineName(engineId, std::string_view("DETAILS_NAMED_ENGINE")),
            hipdnn_data_sdk::utilities::formatEngineIdHex(engineId));

        // An engine ID no loaded plugin claims cannot have declared anything
        // either, so the same refusal covers it without a separate branch.
        const int64_t unclaimedId
            = hipdnn_data_sdk::utilities::engineNameToId("UNCLAIMED_DETAILS_ENGINE");
        EXPECT_EQ(resourceManager.resolveEngineName(unclaimedId,
                                                    std::string_view("UNCLAIMED_DETAILS_ENGINE")),
                  hipdnn_data_sdk::utilities::formatEngineIdHex(unclaimedId));
    }
}

TEST(TestEnginePluginResourceManager, ResolveEngineNamePrefersEntryPointOverEngineDetailsName)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));
    EXPECT_CALL(*mockPlugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*mockPlugin, getEngineName(100))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("ENTRY_POINT_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        // The entry point is authoritative and EngineDetails.name is a graph-scoped
        // echo of it, so a disagreement is reported and then ignored.
        EXPECT_EQ(resourceManager.resolveEngineName(100, std::string_view("DETAILS_ENGINE")),
                  "ENTRY_POINT_ENGINE");

        // Agreement is the ordinary case and takes the same branch without the
        // diagnostic.
        EXPECT_EQ(resourceManager.resolveEngineName(100, std::string_view("ENTRY_POINT_ENGINE")),
                  "ENTRY_POINT_ENGINE");
    }
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameTreatsEmptyEngineDetailsNameAsAbsent)
{
    const std::shared_ptr<MockEnginePlugin> mockPlugin = std::make_shared<MockEnginePlugin>();
    std::vector<std::shared_ptr<EnginePlugin>> plugins{mockPlugin};
    const std::shared_ptr<MockEnginePluginManager> pluginManager
        = std::make_shared<MockEnginePluginManager>();

    EXPECT_CALL(*pluginManager, getPlugins()).WillRepeatedly(::testing::ReturnRef(plugins));
    EXPECT_CALL(*mockPlugin, createHandle())
        .WillOnce(::testing::Return(hipdnnEnginePluginHandle_t(0xdeadbeef)));
    EXPECT_CALL(*mockPlugin, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{100}));
    EXPECT_CALL(*mockPlugin, destroyHandle(testing::Eq(hipdnnEnginePluginHandle_t(0xdeadbeef))));
    EXPECT_CALL(*mockPlugin, hasEngineName()).WillRepeatedly(::testing::Return(false));

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        // An EngineDetails record with an unset name field yields an empty string,
        // not an absent optional. Returning it would hand the caller a blank
        // display name, so it falls through exactly as std::nullopt does.
        EXPECT_EQ(resourceManager.resolveEngineName(100, std::string_view("")),
                  "0x0000000000000064");
        EXPECT_EQ(resourceManager.resolveEngineName(100, std::nullopt), "0x0000000000000064");
    }
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameLetsTheRegistryOutrankEngineDetailsName)
{
    // Registry entry, so a refused candidate is visibly overtaken by a named
    // source rather than merely reaching the hexadecimal last resort.
    const int64_t engineId = hipdnn_data_sdk::utilities::MIOPEN_ENGINE_ID;
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*harness.plugin, getEngineName(::testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        // The static registry is a name the host itself declares, so it carries the
        // guarantee the EngineDetails candidate lacks and outranks it.
        EXPECT_EQ(resourceManager.resolveEngineName(engineId, std::string_view("DETAILS_ENGINE")),
                  hipdnn_data_sdk::utilities::MIOPEN_ENGINE_NAME);
    }
}

// ---------------------------------------------------------------------------
// Full precedence: an engine ID the in-tree registry names, so the entry point,
// the EngineDetails record and the registry all offer a different string.
// ---------------------------------------------------------------------------

TEST(TestEnginePluginResourceManager, ResolveEngineNameFallsBackToStaticRegistryName)
{
    const int64_t engineId = hipdnn_data_sdk::utilities::MIOPEN_ENGINE_ID;
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*harness.plugin, getEngineName(::testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        // The registry is the only source that can answer: the plugin exports no
        // entry point and there is no EngineDetails candidate, but the ID is one of
        // the in-tree registrations, so the hexadecimal last resort is not reached.
        EXPECT_EQ(resourceManager.resolveEngineName(engineId, std::nullopt),
                  hipdnn_data_sdk::utilities::MIOPEN_ENGINE_NAME);
    }
}

TEST(TestEnginePluginResourceManager, ResolveEngineNamePrefersEntryPointOverRegistryAndDetailsName)
{
    const int64_t engineId = hipdnn_data_sdk::utilities::MIOPEN_ENGINE_ID;
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(engineId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("PACK_SUPPLIED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        const std::string resolved
            = resourceManager.resolveEngineName(engineId, std::string_view("DETAILS_ENGINE"));

        // A drop-in pack that rebinds an ID the host already knows still gets the
        // name it reports: the entry point outranks the graph-scoped record and the
        // in-tree registry alike.
        EXPECT_EQ(resolved, "PACK_SUPPLIED_ENGINE");
        EXPECT_NE(resolved, "DETAILS_ENGINE");
        EXPECT_NE(resolved, hipdnn_data_sdk::utilities::MIOPEN_ENGINE_NAME);
    }
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameReportsEntryPointAndDetailsNameDisagreement)
{
    // The recorder restores the level in force before the case; the capture nests
    // inside it and is destroyed first, so the two restorations unwind in the
    // order they were applied.
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const int64_t engineId = 100;
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(engineId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("ENTRY_POINT_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_EQ(resourceManager.resolveEngineName(engineId, std::string_view("DETAILS_ENGINE")),
                  "ENTRY_POINT_ENGINE");
    }

    // Taking tier 1 silently would hide a plugin describing one engine differently
    // through its two name channels, so the report names the plugin, the engine
    // and both strings.
    const std::string recordedLogs = recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "EngineDetails.name")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("ENTRY_POINT_ENGINE")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("DETAILS_ENGINE")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("0x0000000000000064")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("mock_plugin")) << recordedLogs;
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameStaysSilentWhenEntryPointAndDetailsNameAgree)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    // Admission only lets an engine reach this resolver when its ID is the hash of
    // the name it reports.
    const int64_t engineId = hipdnn_data_sdk::utilities::engineNameToId("HASH_MATCHED_ENGINE");
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*harness.plugin, getEngineName(engineId))
        .WillRepeatedly(::testing::Return(std::optional<std::string>("HASH_MATCHED_ENGINE")));

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_EQ(
            resourceManager.resolveEngineName(engineId, std::string_view("HASH_MATCHED_ENGINE")),
            "HASH_MATCHED_ENGINE");
    }

    EXPECT_FALSE(recorder.hasLogContaining("EngineDetails.name"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameReportsUndeclaredEngineDetailsName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const int64_t engineId = 100;
    const SingleEnginePluginHarness harness(engineId);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*harness.plugin, getEngineName(::testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_EQ(resourceManager.resolveEngineName(engineId, std::string_view("DETAILS_ENGINE")),
                  "0x0000000000000064");
    }

    // Refusing the only name on offer without a word would leave the caller staring
    // at a hexadecimal ID. The report names the plugin, the engine, the refused
    // string, and the channel that was left empty, since filling it is the fix.
    const std::string recordedLogs = recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "EngineDetails.name")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("hipdnnEnginePluginGetEngineName")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("DETAILS_ENGINE")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("0x0000000000000064")) << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining("mock_plugin")) << recordedLogs;
}

TEST(TestEnginePluginResourceManager, ResolveEngineNameStaysSilentOnAnEmptyEngineDetailsName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const SingleEnginePluginHarness harness(100);

    EXPECT_CALL(*harness.plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));
    EXPECT_CALL(*harness.plugin, getEngineName(::testing::_)).Times(0);

    {
        const EnginePluginResourceManager resourceManager(harness.pluginManager);

        EXPECT_EQ(resourceManager.resolveEngineName(100, std::string_view("")),
                  "0x0000000000000064");
    }

    // An unset EngineDetails name field is a plugin declining to record one, not
    // one declaring through the wrong channel. Warning here would fire for every
    // unnamed engine on every graph.
    EXPECT_FALSE(recorder.hasLogContaining("EngineDetails.name"))
        << recorder.getRecordedLogsAsString();
}

// ---------------------------------------------------------------------------
// Admission diagnostics. A name that does not hash to its engine ID is dropped
// either way; these cases pin down that the error says which engine the name
// actually belongs to.
// ---------------------------------------------------------------------------

namespace
{

/// Drives the real admission hook. Loading a plugin from disk is the only other
/// way to reach it, and a fixture binary cannot present the engine shapes these
/// cases need.
class AdmittingEnginePluginManager : public EnginePluginManager
{
public:
    using EnginePluginManager::actionAfterAdding;
    using EnginePluginManager::validateBeforeAdding;
};

/// A plugin that answers the name entry point from a fixed table.
std::shared_ptr<MockEnginePlugin>
    makeNamingPlugin(const std::vector<int64_t>& engineIds,
                     const std::vector<std::pair<int64_t, std::string>>& names)
{
    auto plugin = std::make_shared<MockEnginePlugin>();

    EXPECT_CALL(*plugin, getAllEngineIds()).WillRepeatedly(::testing::Return(engineIds));
    EXPECT_CALL(*plugin, hasEngineName()).WillRepeatedly(::testing::Return(true));
    EXPECT_CALL(*plugin, getEngineName(::testing::_))
        .WillRepeatedly(::testing::Return(std::optional<std::string>()));
    for(const auto& [id, name] : names)
    {
        EXPECT_CALL(*plugin, getEngineName(id))
            .WillRepeatedly(::testing::Return(std::optional<std::string>(name)));
    }

    return plugin;
}

} // namespace

// This hook throws before the loader emplaces the plugin, so the resource
// manager never sees one whose engine set cannot be read. Only observable here.
TEST(TestEnginePluginAdmission, ValidateRejectsPluginWhoseEngineIdsCannotBeRead)
{
    const auto plugin = std::make_shared<MockEnginePlugin>();

    EXPECT_CALL(*plugin, apiVersion())
        .WillRepeatedly(::testing::Return(hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE));
    EXPECT_CALL(*plugin, name()).WillRepeatedly(::testing::Return("EngineIdFailPlugin"));
    EXPECT_CALL(*plugin, getAllEngineIds())
        .WillRepeatedly(::testing::Throw(
            HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR, "Failed to get engine IDs")));

    AdmittingEnginePluginManager pluginManager;

    // Rejection is by exception: PluginCore's load path catches it and never
    // reaches the emplace_back, so the plugin contributes nothing.
    EXPECT_THROW(pluginManager.validateBeforeAdding(*plugin), HipdnnException);

    // Nothing was admitted on the way out, so no engine can route to it.
    EXPECT_TRUE(pluginManager.liveEngines().empty());
    EXPECT_TRUE(pluginManager.acceptedEngineIds(*plugin).empty());
}

TEST(TestEnginePluginAdmission, DroppedEngineErrorNamesTheSiblingEngineHoldingTheName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const int64_t ownerId = hipdnn_data_sdk::utilities::engineNameToId("SHARED_NAME_ENGINE");
    const int64_t impostorId = ownerId + 1;

    // The impostor is admitted first, so the engine that owns the name is not yet
    // in the owner index when the error is composed. Only the plugin's own
    // declared list can identify it at that point.
    const auto plugin
        = makeNamingPlugin({impostorId, ownerId},
                           {{impostorId, "SHARED_NAME_ENGINE"}, {ownerId, "SHARED_NAME_ENGINE"}});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    // Two engines cannot share a name: at most one ID can be its hash, and that
    // one is kept no matter where it falls in the declaration order.
    EXPECT_EQ(pluginManager.engineOwner(ownerId), plugin.get());
    EXPECT_EQ(pluginManager.engineOwner(impostorId), nullptr);

    const std::string recordedLogs = recorder.getRecordedLogsAsString();
    EXPECT_TRUE(
        recorder.hasLogContaining(HIPDNN_SEV_ERROR, "this plugin also declares that engine"))
        << recordedLogs;
    EXPECT_TRUE(
        recorder.hasLogContaining(hipdnn_data_sdk::utilities::formatEngineIdHex(impostorId)))
        << recordedLogs;
    EXPECT_TRUE(recorder.hasLogContaining(hipdnn_data_sdk::utilities::formatEngineIdHex(ownerId)))
        << recordedLogs;
}

TEST(TestEnginePluginAdmission, DroppedEngineErrorNamesTheOtherPluginHoldingTheName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const int64_t ownerId = hipdnn_data_sdk::utilities::engineNameToId("CROSS_PLUGIN_ENGINE");
    const int64_t impostorId = ownerId + 1;

    const auto owner = makeNamingPlugin({ownerId}, {{ownerId, "CROSS_PLUGIN_ENGINE"}});
    const auto impostor = makeNamingPlugin({impostorId}, {{impostorId, "CROSS_PLUGIN_ENGINE"}});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*owner);
    pluginManager.actionAfterAdding(*impostor);

    EXPECT_EQ(pluginManager.engineOwner(ownerId), owner.get());
    EXPECT_EQ(pluginManager.engineOwner(impostorId), nullptr);

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "provides that engine"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePluginAdmission, DroppedEngineErrorSaysSoWhenNoEngineHoldsTheName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    // Nothing declares the hash of this name, which is the hand-maintained
    // definitions table having paired a name with the wrong ID.
    const int64_t mispairedId
        = hipdnn_data_sdk::utilities::engineNameToId("UNCLAIMED_NAME_ENGINE") + 1;

    const auto plugin = makeNamingPlugin({mispairedId}, {{mispairedId, "UNCLAIMED_NAME_ENGINE"}});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    EXPECT_TRUE(pluginManager.liveEngines().empty());

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "no loaded engine claims that ID"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePluginAdmission, EngineReportingNoNameStaysSubjectToIdUniqueness)
{
    const int64_t sharedId = 0x5150;

    const auto first = makeNamingPlugin({sharedId}, {});
    const auto second = makeNamingPlugin({sharedId}, {});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*first);
    pluginManager.actionAfterAdding(*second);

    // The hash exemption covers the name check only. Standing the engine's own ID
    // in for the absent name must not also excuse it from the duplicate check.
    EXPECT_EQ(pluginManager.engineOwner(sharedId), first.get());
    EXPECT_EQ(pluginManager.liveEngines().size(), 1U);
}

TEST(TestEnginePluginAdmission, DuplicateEngineDropsItselfAndNoneOfItsSiblings)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const int64_t sharedId = hipdnn_data_sdk::utilities::engineNameToId("OVERLAPPING_ENGINE");
    const int64_t soleId = hipdnn_data_sdk::utilities::engineNameToId("SURVIVING_ENGINE");

    // Overlapping on one engine and not the other is the shape that separates
    // dropping an engine from dropping a plugin.
    const auto first = makeNamingPlugin({sharedId}, {{sharedId, "OVERLAPPING_ENGINE"}});
    const auto second = makeNamingPlugin(
        {sharedId, soleId}, {{sharedId, "OVERLAPPING_ENGINE"}, {soleId, "SURVIVING_ENGINE"}});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*first);
    pluginManager.actionAfterAdding(*second);

    // The overlap costs the second plugin that engine and nothing else.
    EXPECT_EQ(pluginManager.engineOwner(sharedId), first.get());
    EXPECT_EQ(pluginManager.engineOwner(soleId), second.get());
    EXPECT_EQ(pluginManager.acceptedEngineIds(*second), std::vector<int64_t>{soleId});
    EXPECT_EQ(pluginManager.liveEngines().size(), 2U);

    const auto survivingName = pluginManager.engineEntryPointName(soleId);
    ASSERT_TRUE(survivingName.has_value());
    EXPECT_EQ(*survivingName, "SURVIVING_ENGINE");

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "dropping the duplicate"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePluginAdmission, PluginWithoutTheNameEntryPointIsWarnedAboutOnce)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const auto plugin = std::make_shared<MockEnginePlugin>();
    EXPECT_CALL(*plugin, getAllEngineIds())
        .WillRepeatedly(::testing::Return(std::vector<int64_t>{0x5150, 0x5151}));
    EXPECT_CALL(*plugin, hasEngineName()).WillRepeatedly(::testing::Return(false));

    // The hoisted guard is what keeps EnginePlugin's own warning unreachable.
    EXPECT_CALL(*plugin, getEngineName(::testing::_)).Times(0);

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    // The warning is about how the engines are addressed, not whether they load.
    EXPECT_EQ(pluginManager.liveEngines().size(), 2U);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "identified by their IDs"))
        << recorder.getRecordedLogsAsString();

    // The two causes take different fixes, so the warning has to say which one.
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN,
                                          "does not export hipdnnEnginePluginGetEngineName"))
        << recorder.getRecordedLogsAsString();

    // Per plugin, not per engine.
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 1U) << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePluginAdmission, PluginDecliningEveryEngineNameIsWarnedAboutOnce)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    // Symbol present, every engine declined: what an SDK plugin whose container
    // defines no getEngineName looks like. A symbol check alone misses it.
    const auto plugin = makeNamingPlugin({0x5150, 0x5151}, {});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    EXPECT_EQ(pluginManager.liveEngines().size(), 2U);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "identified by their IDs"))
        << recorder.getRecordedLogsAsString();

    // Points at the container rather than the symbol, which is exported here.
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "give it a static getEngineName"))
        << recorder.getRecordedLogsAsString();

    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 1U) << recorder.getRecordedLogsAsString();
}

TEST(TestEnginePluginAdmission, PluginNamingItsEnginesIsNotWarnedAbout)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedBackendWarningCapture capture;

    const int64_t namedId = hipdnn_data_sdk::utilities::engineNameToId("FULLY_NAMED_ENGINE");
    const auto plugin = makeNamingPlugin({namedId}, {{namedId, "FULLY_NAMED_ENGINE"}});

    AdmittingEnginePluginManager pluginManager;
    pluginManager.actionAfterAdding(*plugin);

    // Pins the trigger from the other side; a count-based condition is easy to
    // leave firing always.
    EXPECT_EQ(pluginManager.liveEngines().size(), 1U);
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 0U) << recorder.getRecordedLogsAsString();
}

// ---------------------------------------------------------------------------
// The generated entry point, against the real fixture binary. See
// plugins/codegen_fixture/CodegenFixturePlugin.hpp.
// ---------------------------------------------------------------------------

namespace
{

// NOLINTBEGIN(bugprone-throwing-static-initialization) test constants
const auto CODEGEN_FIXTURE_DIR
    = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
      / plugin_constants::getTestPluginDefaultDir() / "codegen_fixture";

const auto CODEGEN_FIXTURE_PATH
    = CODEGEN_FIXTURE_DIR / hipdnn_data_sdk::utilities::getLibraryName(TEST_ENGINE_PLUGIN1_NAME);
// NOLINTEND(bugprone-throwing-static-initialization)

using GetEngineNameFn = hipdnnPluginStatus_t (*)(int64_t, const char**);

} // namespace

TEST(TestEnginePluginResourceManager, CodegenFixtureExportsGeneratedEngineNameEntryPoint)
{
    const plugin::SharedLibrary library(CODEGEN_FIXTURE_PATH);

    auto* getEngineName = library.getSymbol<GetEngineNameFn>("hipdnnEnginePluginGetEngineName");
    ASSERT_NE(getEngineName, nullptr);

    // The container supplies no getEngineName, so the generated entry point takes
    // its fallback branch: a well-formed call with nothing to report.
    const char* name = nullptr;
    EXPECT_EQ(getEngineName(codegen_fixture::K_FIXTURE_ENGINE_ID, &name),
              HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE);

    // Parameter validation still runs ahead of the container dispatch.
    EXPECT_EQ(getEngineName(codegen_fixture::K_FIXTURE_ENGINE_ID, nullptr),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

TEST(TestEnginePluginResourceManager, CodegenFixtureResolvesToHexThroughResourceManager)
{
    const auto pluginManager = std::make_shared<EnginePluginManager>();
    pluginManager->loadPlugins({CODEGEN_FIXTURE_DIR}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = pluginManager->getPlugins();
    ASSERT_EQ(plugins.size(), 1);

    const auto& fixturePlugin = plugins.front();

    // The fixture defines no HIPDNN_PLUGIN_API_VERSION, so it reports the baseline
    // like most plugins in tree. Naming must work for it anyway.
    EXPECT_EQ(fixturePlugin->apiVersion(), hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE);

    // The SDK generates the symbol unconditionally, so its presence is no promise
    // of a name.
    EXPECT_TRUE(fixturePlugin->hasEngineName());
    EXPECT_FALSE(fixturePlugin->getEngineName(codegen_fixture::K_FIXTURE_ENGINE_ID).has_value());

    {
        const EnginePluginResourceManager resourceManager(pluginManager);

        auto infos = resourceManager.getEngineInfos();

        ASSERT_EQ(infos.size(), 1);
        EXPECT_EQ(infos[0].engineId, codegen_fixture::K_FIXTURE_ENGINE_ID);
        EXPECT_EQ(infos[0].engineName, "0x000000000000C0DE");
        EXPECT_EQ(infos[0].pluginName, "codegen_fixture_plugin");
    }
}

// The backend shares one plugin handle per engine id across threads, so engine-details buffers
// are stored and removed on the fixture's handle from several threads at once. Fails (the map is
// corrupted and the test crashes under this load) if that access is not synchronized.
TEST(TestEnginePluginResourceManager, CodegenFixtureHandleSerializesEngineDetailsBuffers)
{
    constexpr int NUM_THREADS = 8;
    constexpr int NUM_PAIRS = 2000;
    // Removal trails the store by a window so the map holds entries (and rehashes) while the
    // other threads insert and erase.
    constexpr size_t WINDOW = 16;

    codegen_fixture::CodegenFixtureHandle handle;

    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for(int t = 0; t < NUM_THREADS; ++t)
    {
        threads.emplace_back([&handle]() {
            // Keyed by the buffer's own address, as the engine does.
            std::deque<const void*> pending;
            for(int i = 0; i < NUM_PAIRS; ++i)
            {
                flatbuffers::FlatBufferBuilder builder;
                builder.Finish(builder.CreateString("details"));
                auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
                const void* key = buffer->data();
                handle.storeEngineDetailsDetachedBuffer(key, std::move(buffer));
                pending.push_back(key);

                if(pending.size() > WINDOW)
                {
                    handle.removeEngineDetailsDetachedBuffer(pending.front());
                    pending.pop_front();
                }
            }
            for(const void* key : pending)
            {
                handle.removeEngineDetailsDetachedBuffer(key);
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    // After the concurrent load the map still round-trips a buffer, and removing the same key a
    // second time is a silent no-op.
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(builder.CreateString("after"));
    auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
    const void* key = buffer->data();
    EXPECT_NO_THROW(handle.storeEngineDetailsDetachedBuffer(key, std::move(buffer)));
    EXPECT_NO_THROW(handle.removeEngineDetailsDetachedBuffer(key));
    EXPECT_NO_THROW(handle.removeEngineDetailsDetachedBuffer(key));
}

namespace
{

/// Loads a real engine plugin through the production constructor, then answers
/// every later apiVersion() call with a malformed string and counts the calls.
/// The constructor still reads the library's own version, because virtual calls
/// made while EnginePlugin is being constructed do not reach this override.
class ApiVersionCountingEnginePlugin : public EnginePlugin
{
public:
    explicit ApiVersionCountingEnginePlugin(SharedLibrary&& lib)
        : EnginePlugin(std::move(lib))
    {
    }

    std::string_view apiVersion() const override
    {
        ++_apiVersionCalls;
        return "not.a.version";
    }

    size_t apiVersionCalls() const
    {
        return _apiVersionCalls;
    }

private:
    mutable size_t _apiVersionCalls = 0;
};

} // namespace

TEST(TestEnginePlugin, ParsedApiVersionIsCapturedOnceAtLoad)
{
    const ApiVersionCountingEnginePlugin plugin(SharedLibrary{CODEGEN_FIXTURE_PATH});

    const hipdnn_data_sdk::utilities::Version expected{
        hipdnn_plugin_sdk::K_ENGINE_PLUGIN_API_VERSION_BASELINE};

    // Re-reading apiVersion() here would see the malformed override and yield nullopt.
    for(int call = 0; call < 2; ++call)
    {
        const auto parsed = plugin.parsedApiVersion();
        ASSERT_TRUE(parsed.has_value()) << "call " << call;
        EXPECT_EQ(*parsed, expected) << "call " << call;
    }
    EXPECT_EQ(plugin.apiVersionCalls(), 0U);
}

namespace
{

// NOLINTBEGIN(bugprone-throwing-static-initialization) test constants
const auto MALFORMED_VERSION_PLUGIN_PATH
    = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
      / plugin_constants::getTestPluginDefaultDir() / "custom"
      / hipdnn_data_sdk::utilities::getLibraryName(TEST_MALFORMED_VERSION_PLUGIN_NAME);
// NOLINTEND(bugprone-throwing-static-initialization)

} // namespace

// A library whose version string cannot be parsed still loads; it is recorded as an empty
// parsed version, which is what the plugin manager's load-time check then rejects. The
// counting subclass proves later reads are served from that record, not re-read.
TEST(TestEnginePlugin, MalformedApiVersionLoadsAsNulloptThroughRealConstructor)
{
    ASSERT_TRUE(std::filesystem::exists(MALFORMED_VERSION_PLUGIN_PATH))
        << "Test precondition: malformed-version plugin missing at "
        << MALFORMED_VERSION_PLUGIN_PATH;

    const ApiVersionCountingEnginePlugin plugin(SharedLibrary{MALFORMED_VERSION_PLUGIN_PATH});

    EXPECT_FALSE(plugin.parsedApiVersion().has_value());
    EXPECT_FALSE(plugin.parsedApiVersion().has_value());
    EXPECT_EQ(plugin.apiVersionCalls(), 0U);
}

// ---------------------------------------------------------------------------
// Malformed plugin answers. The lying fixture supplies one malformed answer per
// engine id; see tests/test_plugins/TestLyingEngineNamePlugin.cpp.
// ---------------------------------------------------------------------------

namespace
{

// NOLINTBEGIN(bugprone-throwing-static-initialization) test constants
const auto LYING_ENGINE_NAME_PLUGIN_PATH
    = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
      / plugin_constants::getTestPluginDefaultDir() / "custom"
      / hipdnn_data_sdk::utilities::getLibraryName(TEST_LYING_ENGINE_NAME_PLUGIN_NAME);

const auto MISMATCHED_NAME_PLUGIN_PATH
    = hipdnn_backend::platform_utilities::getCurrentModuleDirectory().parent_path()
      / plugin_constants::getTestPluginDefaultDir() / "custom"
      / hipdnn_data_sdk::utilities::getLibraryName(TEST_MISMATCHED_NAME_PLUGIN_NAME);
// NOLINTEND(bugprone-throwing-static-initialization)

constexpr int64_t K_MISMATCHED_NAME_ENGINE_ID = -29;
constexpr const char* K_MISMATCHED_NAME = "TEST_MISMATCHED_NAME_ENGINE";

// Mirrors TestPluginEngineIdMap.hpp. That header is not included because
// tests/test_plugins/ carries its own TestPluginConstants.hpp, which would
// shadow the one beside this file.
constexpr int64_t K_LYING_NULL_NAME_ENGINE_ID = -26;
constexpr int64_t K_LYING_EMPTY_NAME_ENGINE_ID = -27;
constexpr int64_t K_LYING_ERROR_STATUS_ENGINE_ID = -28;
constexpr const char* K_LYING_UNUSABLE_NAME = "TEST_LYING_ENGINE_NAME_MUST_BE_IGNORED";

} // namespace

// Guards the three tests below from passing vacuously: if the fixture ever
// stopped misbehaving, they would still see "no name" and report success.
TEST(TestEnginePluginResourceManager, LyingEngineNameFixtureAnswersWithMalformedNames)
{
    ASSERT_TRUE(std::filesystem::exists(LYING_ENGINE_NAME_PLUGIN_PATH))
        << "Test precondition: lying-engine-name plugin missing at "
        << LYING_ENGINE_NAME_PLUGIN_PATH;

    const plugin::SharedLibrary library(LYING_ENGINE_NAME_PLUGIN_PATH);

    auto* getEngineName = library.getSymbol<GetEngineNameFn>("hipdnnEnginePluginGetEngineName");
    ASSERT_NE(getEngineName, nullptr);

    // Success with nothing written through the out parameter.
    const char* nullName = nullptr;
    EXPECT_EQ(getEngineName(K_LYING_NULL_NAME_ENGINE_ID, &nullName), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_EQ(nullName, nullptr);

    // Success with a name that carries no information.
    const char* emptyName = nullptr;
    EXPECT_EQ(getEngineName(K_LYING_EMPTY_NAME_ENGINE_ID, &emptyName),
              HIPDNN_PLUGIN_STATUS_SUCCESS);
    ASSERT_NE(emptyName, nullptr);
    EXPECT_STREQ(emptyName, "");

    // A usable name handed out alongside a failure status.
    const char* unusableName = nullptr;
    EXPECT_EQ(getEngineName(K_LYING_ERROR_STATUS_ENGINE_ID, &unusableName),
              HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
    ASSERT_NE(unusableName, nullptr);
    EXPECT_STREQ(unusableName, K_LYING_UNUSABLE_NAME);
}

TEST(TestEnginePluginResourceManager, EnginePluginRejectsEveryMalformedPluginEngineName)
{
    ASSERT_TRUE(std::filesystem::exists(LYING_ENGINE_NAME_PLUGIN_PATH))
        << "Test precondition: lying-engine-name plugin missing at "
        << LYING_ENGINE_NAME_PLUGIN_PATH;

    const auto pluginManager = std::make_shared<EnginePluginManager>();
    pluginManager->loadPlugins({LYING_ENGINE_NAME_PLUGIN_PATH}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = pluginManager->getPlugins();
    ASSERT_EQ(plugins.size(), 1);

    const auto& lyingPlugin = plugins.front();

    // The symbol is exported, so the host does reach the plugin for every one of
    // these; each answer is then thrown away on its own merits.
    EXPECT_TRUE(lyingPlugin->hasEngineName());

    EXPECT_FALSE(lyingPlugin->getEngineName(K_LYING_NULL_NAME_ENGINE_ID).has_value())
        << "SUCCESS with a null name must not produce a name";
    EXPECT_FALSE(lyingPlugin->getEngineName(K_LYING_EMPTY_NAME_ENGINE_ID).has_value())
        << "SUCCESS with an empty name must not produce a name";

    // Only NOT_APPLICABLE declines. A failure status is a defect, so the name
    // written alongside it is never reachable to be suppressed.
    EXPECT_THROW(std::ignore = lyingPlugin->getEngineName(K_LYING_ERROR_STATUS_ENGINE_ID),
                 HipdnnException);
}

TEST(TestEnginePluginResourceManager, LyingEngineNameResolvesToHexThroughResourceManager)
{
    ASSERT_TRUE(std::filesystem::exists(LYING_ENGINE_NAME_PLUGIN_PATH))
        << "Test precondition: lying-engine-name plugin missing at "
        << LYING_ENGINE_NAME_PLUGIN_PATH;

    const auto pluginManager = std::make_shared<EnginePluginManager>();
    pluginManager->loadPlugins({LYING_ENGINE_NAME_PLUGIN_PATH}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const EnginePluginResourceManager resourceManager(pluginManager);

    auto infos = resourceManager.getEngineInfos();

    // The two engines whose entry point declines survive admission, ascending by id.
    // Neither id is in the static registry either, so resolution has to land on the
    // hex fallback.
    ASSERT_EQ(infos.size(), 2);
    EXPECT_EQ(infos[0].engineId, K_LYING_EMPTY_NAME_ENGINE_ID);
    EXPECT_EQ(infos[0].engineName, "0xFFFFFFFFFFFFFFE5");
    EXPECT_EQ(infos[1].engineId, K_LYING_NULL_NAME_ENGINE_ID);
    EXPECT_EQ(infos[1].engineName, "0xFFFFFFFFFFFFFFE6");
}

// A status other than NOT_APPLICABLE is a defect, not a way to decline: it costs that
// engine its place while the rest of the plugin still loads.
TEST(TestEnginePluginResourceManager, EngineWhoseNameQueryFailsIsDroppedAtLoad)
{
    ASSERT_TRUE(std::filesystem::exists(LYING_ENGINE_NAME_PLUGIN_PATH))
        << "Test precondition: lying-engine-name plugin missing at "
        << LYING_ENGINE_NAME_PLUGIN_PATH;

    const auto pluginManager = std::make_shared<EnginePluginManager>();
    pluginManager->loadPlugins({LYING_ENGINE_NAME_PLUGIN_PATH}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    ASSERT_EQ(pluginManager->getPlugins().size(), 1);

    const auto declared = pluginManager->getPlugins().front()->getAllEngineIds();
    ASSERT_NE(std::find(declared.begin(), declared.end(), K_LYING_ERROR_STATUS_ENGINE_ID),
              declared.end())
        << "This test only proves anything while the fixture publishes the failing engine.";

    const auto& live = pluginManager->liveEngines();
    EXPECT_EQ(live.count(K_LYING_ERROR_STATUS_ENGINE_ID), 0)
        << "An engine whose name query fails must not reach routing or dispatch";
    EXPECT_EQ(live.count(K_LYING_NULL_NAME_ENGINE_ID), 1);
    EXPECT_EQ(live.count(K_LYING_EMPTY_NAME_ENGINE_ID), 1);

    const EnginePluginResourceManager resourceManager(pluginManager);

    EXPECT_FALSE(resourceManager.findEngineNameById(K_LYING_ERROR_STATUS_ENGINE_ID).has_value());
    EXPECT_FALSE(resourceManager.findEngineIdByName(K_LYING_UNUSABLE_NAME).has_value())
        << "The name handed out alongside the failure status must not be indexed";
}

// The load-time gate, through the real manager rather than a mock: a well-formed
// name that does not hash to its engine id costs the engine its place. The lying
// fixture above is the counterpart -- it reports no usable name, so it is exempt.
TEST(TestEnginePluginResourceManager, MismatchedEngineNameIsDroppedAtLoad)
{
    ASSERT_TRUE(std::filesystem::exists(MISMATCHED_NAME_PLUGIN_PATH))
        << "Test precondition: mismatched-name plugin missing at " << MISMATCHED_NAME_PLUGIN_PATH;

    ASSERT_NE(hipdnn_data_sdk::utilities::engineNameToId(K_MISMATCHED_NAME),
              K_MISMATCHED_NAME_ENGINE_ID)
        << "This test only proves anything while the fixture violates the hash requirement.";

    const auto pluginManager = std::make_shared<EnginePluginManager>();
    pluginManager->loadPlugins({MISMATCHED_NAME_PLUGIN_PATH}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // The plugin itself still loads; only its engine is refused.
    ASSERT_EQ(pluginManager->getPlugins().size(), 1);
    EXPECT_TRUE(pluginManager->liveEngines().empty());

    const EnginePluginResourceManager resourceManager(pluginManager);

    EXPECT_TRUE(resourceManager.getEngineInfos().empty());
    EXPECT_FALSE(resourceManager.findEngineIdByName(K_MISMATCHED_NAME).has_value());
}

// ---------------------------------------------------------------------------
// Optional enumeration and prediction entry points, against real plugin binaries. The
// codegen fixture exports both; the lying engine-name fixture exports neither.
// ---------------------------------------------------------------------------

namespace
{

// Returns the message of the HipdnnException `call` throws, after checking its status.
template <typename Call>
std::string thrownMessage(Call&& call, hipdnnStatus_t expectedStatus)
{
    try
    {
        std::forward<Call>(call)();
    }
    catch(const HipdnnException& error)
    {
        EXPECT_EQ(error.getStatus(), expectedStatus) << error.what();
        return error.what();
    }
    ADD_FAILURE() << "Expected a HipdnnException";
    return {};
}

class TestEnginePluginOptionalCapabilities : public ::testing::Test
{
protected:
    void load(const std::filesystem::path& path)
    {
        ASSERT_TRUE(std::filesystem::exists(path))
            << "Test precondition: plugin missing at " << path;
        _manager = std::make_shared<EnginePluginManager>();
        _manager->loadPlugins({path}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        ASSERT_EQ(_manager->getPlugins().size(), 1U);
        _plugin = _manager->getPlugins().front();
        _handle = _plugin->createHandle();
        ASSERT_NE(_handle, nullptr);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            _plugin->destroyHandle(_handle);
        }
    }

    hipdnnPluginConstData_t config(int64_t engineId)
    {
        hipdnn_flatbuffers_sdk::data_objects::EngineConfigT config;
        config.engine_id = engineId;
        _config.Clear();
        _config.Finish(hipdnn_flatbuffers_sdk::data_objects::EngineConfig::Pack(_config, &config));
        return {_config.GetBufferPointer(), _config.GetSize()};
    }

    hipdnnPluginConstData_t graph() const
    {
        return {_graph.GetBufferPointer(), _graph.GetSize()};
    }

    std::shared_ptr<EnginePluginManager> _manager;
    std::shared_ptr<EnginePlugin> _plugin;
    hipdnnEnginePluginHandle_t _handle = nullptr;
    flatbuffers::FlatBufferBuilder _config;
    flatbuffers::FlatBufferBuilder _graph = createValidGraph();
};

} // namespace

TEST_F(TestEnginePluginOptionalCapabilities, ApplicableEnginesKeepProviderPreference)
{
    load(LYING_ENGINE_NAME_PLUGIN_PATH);
    const auto opGraph = graph();
    EXPECT_THAT(_plugin->getApplicableEngineIds(_handle, &opGraph),
                ::testing::ElementsAre(K_LYING_NULL_NAME_ENGINE_ID, K_LYING_EMPTY_NAME_ENGINE_ID));
}

TEST(TestEnginePluginApplicableIdValidation, AcceptsDistinctKnownIdsAndRejectsDuplicatesOrUnknowns)
{
    const std::vector<int64_t> known{10, 20, 30};
    EXPECT_NO_THROW(EnginePlugin::validateApplicableEngineIds({30, 10, 20}, known));
    EXPECT_NO_THROW(EnginePlugin::validateApplicableEngineIds({}, known));

    EXPECT_THROW(
        try {
            EnginePlugin::validateApplicableEngineIds({20, 10, 20}, known);
        } catch(const HipdnnException& e) {
            EXPECT_EQ(e.getStatus(), HIPDNN_STATUS_PLUGIN_ERROR);
            EXPECT_NE(std::string(e.what()).find("Duplicate engine IDs"), std::string::npos);
            throw;
        },
        HipdnnException);

    EXPECT_THROW(
        try {
            EnginePlugin::validateApplicableEngineIds({20, 99}, known);
        } catch(const HipdnnException& e) {
            EXPECT_EQ(e.getStatus(), HIPDNN_STATUS_PLUGIN_ERROR);
            EXPECT_NE(std::string(e.what()).find("not found in the plugin's known IDs"),
                      std::string::npos);
            throw;
        },
        HipdnnException);
}

TEST_F(TestEnginePluginOptionalCapabilities, PredictionAnswerIsReturnedAndReleasedLikeEngineDetails)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    load(CODEGEN_FIXTURE_PATH);
    const auto engineConfig = config(codegen_fixture::K_FIXTURE_ENGINE_ID);
    const auto opGraph = graph();

    hipdnnPluginConstData_t prediction{nullptr, 0};
    ASSERT_TRUE(_plugin->getPrediction(
        _handle, &engineConfig, &opGraph, HIPDNN_ENGINE_PREDICTION_ENGINE, false, &prediction));
    ASSERT_NE(prediction.ptr, nullptr);
    flatbuffers::Verifier verifier(static_cast<const uint8_t*>(prediction.ptr), prediction.size);
    ASSERT_TRUE(verifier.VerifyBuffer<fb::EnginePrediction>());
    const auto* answer = fb::GetEnginePrediction(prediction.ptr);
    EXPECT_EQ(answer->engine_id(), codegen_fixture::K_FIXTURE_ENGINE_ID);
    EXPECT_EQ(answer->kind(), fb::PredictionKind::ENGINE);
    EXPECT_EQ(answer->status(), fb::PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(answer->metric()->string_view(), "tflops");

    EXPECT_NO_THROW(_plugin->destroyEngineDetails(_handle, &prediction));
}

// The decline must leave no output for the caller to free.
TEST_F(TestEnginePluginOptionalCapabilities, DeclinedPredictionIsAbsentNotAnError)
{
    load(CODEGEN_FIXTURE_PATH);
    const auto engineConfig = config(codegen_fixture::K_FIXTURE_ENGINE_ID);
    const auto opGraph = graph();

    int sentinel = 0;
    hipdnnPluginConstData_t prediction{&sentinel, 1};
    EXPECT_FALSE(_plugin->getPrediction(_handle,
                                        &engineConfig,
                                        &opGraph,
                                        HIPDNN_ENGINE_PREDICTION_CONFIGURATION,
                                        true,
                                        &prediction));
    EXPECT_EQ(prediction.ptr, nullptr);
    EXPECT_EQ(prediction.size, 0U);
}

TEST_F(TestEnginePluginOptionalCapabilities, FailedPredictionIsAPluginErrorWithThePluginMessage)
{
    load(CODEGEN_FIXTURE_PATH);
    constexpr int64_t UNKNOWN_ENGINE_ID = 0x7777;
    const auto engineConfig = config(UNKNOWN_ENGINE_ID);
    const auto opGraph = graph();

    hipdnnPluginConstData_t prediction{nullptr, 0};
    const auto message = thrownMessage(
        [&] {
            std::ignore = _plugin->getPrediction(_handle,
                                                 &engineConfig,
                                                 &opGraph,
                                                 HIPDNN_ENGINE_PREDICTION_ENGINE,
                                                 true,
                                                 &prediction);
        },
        HIPDNN_STATUS_PLUGIN_ERROR);
    EXPECT_THAT(message, HasSubstr("Engine prediction failed"));
    EXPECT_THAT(message, HasSubstr("Engine with ID " + std::to_string(UNKNOWN_ENGINE_ID)));
}

TEST_F(TestEnginePluginOptionalCapabilities, DeclinedEnumerationIsNotSupported)
{
    load(CODEGEN_FIXTURE_PATH);
    const auto engineConfig = config(codegen_fixture::K_FIXTURE_ENGINE_ID);
    const auto opGraph = graph();

    hipdnnPluginConstData_t page{nullptr, 0};
    const auto message = thrownMessage(
        [&] { _plugin->enumerateCandidates(_handle, &engineConfig, &opGraph, 0, 10, &page); },
        HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_THAT(message, HasSubstr("Engine does not support matched-catalog enumeration"));
    EXPECT_EQ(page.ptr, nullptr);
}

TEST_F(TestEnginePluginOptionalCapabilities, FailedEnumerationIsAPluginErrorWithThePluginMessage)
{
    load(CODEGEN_FIXTURE_PATH);
    const auto engineConfig = config(codegen_fixture::K_FIXTURE_ENGINE_ID);
    const auto opGraph = graph();

    hipdnnPluginConstData_t page{nullptr, 0};
    const auto message = thrownMessage(
        [&] { _plugin->enumerateCandidates(_handle, &engineConfig, &opGraph, 0, 0, &page); },
        HIPDNN_STATUS_PLUGIN_ERROR);
    EXPECT_THAT(message, HasSubstr("Candidate enumeration failed"));
    EXPECT_THAT(message, HasSubstr("Candidate page limit must be in [1, 10000]"));
}

TEST_F(TestEnginePluginOptionalCapabilities, PluginWithoutTheExportsReportsNoCapability)
{
    load(LYING_ENGINE_NAME_PLUGIN_PATH);
    const auto engineConfig = config(K_LYING_NULL_NAME_ENGINE_ID);
    const auto opGraph = graph();

    int sentinel = 0;
    hipdnnPluginConstData_t prediction{&sentinel, 1};
    EXPECT_FALSE(_plugin->getPrediction(
        _handle, &engineConfig, &opGraph, HIPDNN_ENGINE_PREDICTION_ENGINE, true, &prediction));
    EXPECT_EQ(prediction.ptr, nullptr);
    EXPECT_EQ(prediction.size, 0U);

    hipdnnPluginConstData_t page{nullptr, 0};
    const auto message = thrownMessage(
        [&] { _plugin->enumerateCandidates(_handle, &engineConfig, &opGraph, 0, 10, &page); },
        HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_THAT(message, HasSubstr("does not export"));
}

// Through the resource manager: an answer is passed on, a decline is absent, and a
// plugin failure becomes INVALID.
TEST(TestEnginePluginResourceManager, CodegenFixturePredictionsThroughResourceManager)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    const auto pluginManager = std::make_shared<EnginePluginManager>();
    pluginManager->loadPlugins({CODEGEN_FIXTURE_DIR}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    ASSERT_EQ(pluginManager->getPlugins().size(), 1);
    const EnginePluginResourceManager resourceManager(pluginManager);

    fb::EngineConfigT request;
    request.engine_id = codegen_fixture::K_FIXTURE_ENGINE_ID;
    flatbuffers::FlatBufferBuilder configBytes;
    configBytes.Finish(fb::EngineConfig::Pack(configBytes, &request));
    const hipdnnPluginConstData_t engineConfig{configBytes.GetBufferPointer(),
                                               configBytes.GetSize()};
    const auto graphBytes = createValidGraph();
    const hipdnnPluginConstData_t opGraph{graphBytes.GetBufferPointer(), graphBytes.GetSize()};

    const auto engine = resourceManager.getEnginePrediction(
        engineConfig, opGraph, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(engine.status, fb::PredictionStatus::UNAVAILABLE);
    EXPECT_EQ(engine.reason, "Engine does not provide predictions");
    EXPECT_EQ(engine.metric, "tflops");

    const auto configuration = resourceManager.getEnginePrediction(
        engineConfig, opGraph, HIPDNN_ENGINE_PREDICTION_CONFIGURATION, true);
    EXPECT_NE(configuration.status, fb::PredictionStatus::AVAILABLE);
    EXPECT_NE(configuration.status, fb::PredictionStatus::INVALID);
    EXPECT_EQ(configuration.reason, "Engine does not expose this prediction capability");

    const std::array<uint8_t, 8> notAGraph{};
    const auto failed = resourceManager.getEnginePrediction(
        engineConfig, {notAGraph.data(), notAGraph.size()}, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(failed.status, fb::PredictionStatus::INVALID);
    EXPECT_THAT(failed.reason, HasSubstr("Engine prediction failed"));
    EXPECT_THAT(failed.reason, HasSubstr("valid graph"));
}

// ---------------------------------------------------------------------------
// The SDK-generated entry points called directly through the codegen fixture's exports,
// so a test sees the plugin's own status rather than the backend's PLUGIN_ERROR.
// ---------------------------------------------------------------------------

namespace
{

using CreateHandleFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t*);
using DestroyHandleFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t);
using GetApplicableEngineIdsFn = hipdnnPluginStatus_t (*)(
    hipdnnEnginePluginHandle_t, const hipdnnPluginConstData_t*, int64_t*, uint32_t, uint32_t*);
using GetEngineDetailsFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t,
                                                    int64_t,
                                                    const hipdnnPluginConstData_t*,
                                                    hipdnnPluginConstData_t*);
using EnumerateCandidatesFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t,
                                                       const hipdnnPluginConstData_t*,
                                                       const hipdnnPluginConstData_t*,
                                                       uint64_t,
                                                       uint64_t,
                                                       hipdnnPluginConstData_t*);
using GetPredictionFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t,
                                                 const hipdnnPluginConstData_t*,
                                                 const hipdnnPluginConstData_t*,
                                                 hipdnnEnginePredictionKind_t,
                                                 int32_t,
                                                 hipdnnPluginConstData_t*);
using GetWorkspaceSizeFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t,
                                                    const hipdnnPluginConstData_t*,
                                                    const hipdnnPluginConstData_t*,
                                                    size_t*);
using CreateExecutionContextFn = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t,
                                                          const hipdnnPluginConstData_t*,
                                                          const hipdnnPluginConstData_t*,
                                                          hipdnnEnginePluginExecutionContext_t*);
using DestroyExecutionContextFn
    = hipdnnPluginStatus_t (*)(hipdnnEnginePluginHandle_t, hipdnnEnginePluginExecutionContext_t);

class TestCodegenFixtureEntryPoints : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_TRUE(std::filesystem::exists(CODEGEN_FIXTURE_PATH))
            << "Test precondition: plugin missing at " << CODEGEN_FIXTURE_PATH;
        _library = SharedLibrary(CODEGEN_FIXTURE_PATH);
        _destroyHandle = _library.getSymbol<DestroyHandleFn>("hipdnnEnginePluginDestroy");
        _getApplicableEngineIds = _library.getSymbol<GetApplicableEngineIdsFn>(
            "hipdnnEnginePluginGetApplicableEngineIds");
        _getEngineDetails
            = _library.getSymbol<GetEngineDetailsFn>("hipdnnEnginePluginGetEngineDetails");
        _enumerateCandidates
            = _library.getSymbol<EnumerateCandidatesFn>("hipdnnEnginePluginEnumerateCandidates");
        _getPrediction = _library.getSymbol<GetPredictionFn>("hipdnnEnginePluginGetPrediction");
        _getWorkspaceSize
            = _library.getSymbol<GetWorkspaceSizeFn>("hipdnnEnginePluginGetWorkspaceSize");
        _createExecutionContext = _library.getSymbol<CreateExecutionContextFn>(
            "hipdnnEnginePluginCreateExecutionContext");
        _destroyExecutionContext = _library.getSymbol<DestroyExecutionContextFn>(
            "hipdnnEnginePluginDestroyExecutionContext");

        auto* createHandle = _library.getSymbol<CreateHandleFn>("hipdnnEnginePluginCreate");
        ASSERT_EQ(createHandle(&_handle), HIPDNN_PLUGIN_STATUS_SUCCESS);
        ASSERT_NE(_handle, nullptr);

        hipdnn_flatbuffers_sdk::data_objects::EngineConfigT config;
        config.engine_id = codegen_fixture::K_FIXTURE_ENGINE_ID;
        _configBytes.Finish(
            hipdnn_flatbuffers_sdk::data_objects::EngineConfig::Pack(_configBytes, &config));
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            _destroyHandle(_handle);
        }
    }

    hipdnnPluginConstData_t validGraph() const
    {
        return {_graphBytes.GetBufferPointer(), _graphBytes.GetSize()};
    }

    hipdnnPluginConstData_t validConfig() const
    {
        return {_configBytes.GetBufferPointer(), _configBytes.GetSize()};
    }

    // A root offset of zero fails FlatBuffers verification for every root type.
    hipdnnPluginConstData_t unverifiableBuffer() const
    {
        return {_unverifiableBytes.data(), _unverifiableBytes.size()};
    }

    // Runs CreateExecutionContext and releases any context it created, so a call that
    // wrongly succeeds does not leak.
    hipdnnPluginStatus_t createExecutionContext(const hipdnnPluginConstData_t& engineConfig,
                                                const hipdnnPluginConstData_t& opGraph)
    {
        hipdnnEnginePluginExecutionContext_t context = nullptr;
        const auto status = _createExecutionContext(_handle, &engineConfig, &opGraph, &context);
        if(context != nullptr)
        {
            _destroyExecutionContext(_handle, context);
        }
        return status;
    }

    SharedLibrary _library;
    hipdnnEnginePluginHandle_t _handle = nullptr;
    DestroyHandleFn _destroyHandle = nullptr;
    GetApplicableEngineIdsFn _getApplicableEngineIds = nullptr;
    GetEngineDetailsFn _getEngineDetails = nullptr;
    EnumerateCandidatesFn _enumerateCandidates = nullptr;
    GetPredictionFn _getPrediction = nullptr;
    GetWorkspaceSizeFn _getWorkspaceSize = nullptr;
    CreateExecutionContextFn _createExecutionContext = nullptr;
    DestroyExecutionContextFn _destroyExecutionContext = nullptr;
    flatbuffers::FlatBufferBuilder _graphBytes = createValidGraph();
    flatbuffers::FlatBufferBuilder _configBytes;
    std::array<uint8_t, 8> _unverifiableBytes{};
};

} // namespace

// The caller may only release details from a successful call, so a failure must not
// leave the caller's earlier contents behind.
TEST_F(TestCodegenFixtureEntryPoints, FailedGetEngineDetailsLeavesNoDetails)
{
    constexpr int64_t UNKNOWN_ENGINE_ID = 0x7777;
    const auto opGraph = validGraph();
    int sentinel = 0;
    hipdnnPluginConstData_t details{&sentinel, 1};

    EXPECT_NE(_getEngineDetails(_handle, UNKNOWN_ENGINE_ID, &opGraph, &details),
              HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_EQ(details.ptr, nullptr);
    EXPECT_EQ(details.size, 0U);
}

// The fixture engine never reads the graph, so only the entry point's own check can
// refuse a buffer that failed verification.
TEST_F(TestCodegenFixtureEntryPoints, GetApplicableEngineIdsRejectsUnverifiableGraph)
{
    const auto opGraph = unverifiableBuffer();
    std::array<int64_t, 4> engineIds{};
    uint32_t numEngines = 0;

    EXPECT_EQ(_getApplicableEngineIds(_handle,
                                      &opGraph,
                                      engineIds.data(),
                                      static_cast<uint32_t>(engineIds.size()),
                                      &numEngines),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

TEST_F(TestCodegenFixtureEntryPoints, GetEngineDetailsRejectsUnverifiableGraph)
{
    const auto opGraph = unverifiableBuffer();
    int sentinel = 0;
    hipdnnPluginConstData_t details{&sentinel, 1};

    EXPECT_EQ(_getEngineDetails(_handle, codegen_fixture::K_FIXTURE_ENGINE_ID, &opGraph, &details),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(details.ptr, nullptr);
    EXPECT_EQ(details.size, 0U);
}

TEST_F(TestCodegenFixtureEntryPoints, GetWorkspaceSizeRejectsUnverifiableGraphOrConfig)
{
    const auto engineConfig = validConfig();
    const auto opGraph = validGraph();
    const auto unverifiable = unverifiableBuffer();
    size_t workspaceSize = 0;

    EXPECT_EQ(_getWorkspaceSize(_handle, &engineConfig, &unverifiable, &workspaceSize),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(_getWorkspaceSize(_handle, &unverifiable, &opGraph, &workspaceSize),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

TEST_F(TestCodegenFixtureEntryPoints, CreateExecutionContextRejectsUnverifiableGraphOrConfig)
{
    const auto engineConfig = validConfig();
    const auto opGraph = validGraph();
    const auto unverifiable = unverifiableBuffer();

    EXPECT_EQ(createExecutionContext(engineConfig, unverifiable), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(createExecutionContext(unverifiable, opGraph), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

// The fixture engine declines enumeration without reading the graph, and the engine
// manager reads the config's engine ID before any engine runs, so BAD_PARAM for either
// buffer comes only from the entry point's own check.
TEST_F(TestCodegenFixtureEntryPoints, EnumerateCandidatesRejectsUnverifiableGraphOrConfig)
{
    constexpr uint64_t PAGE_LIMIT = 10;
    const auto engineConfig = validConfig();
    const auto opGraph = validGraph();
    const auto unverifiable = unverifiableBuffer();
    int sentinel = 0;
    hipdnnPluginConstData_t page{&sentinel, 1};

    EXPECT_EQ(_enumerateCandidates(_handle, &engineConfig, &unverifiable, 0, PAGE_LIMIT, &page),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(page.ptr, nullptr);
    EXPECT_EQ(page.size, 0U);

    page = {&sentinel, 1};
    EXPECT_EQ(_enumerateCandidates(_handle, &unverifiable, &opGraph, 0, PAGE_LIMIT, &page),
              HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(page.ptr, nullptr);
    EXPECT_EQ(page.size, 0U);
}

// The fixture answers an ENGINE prediction without reading the graph, and an unverifiable
// config fails on its engine ID, so each buffer needs the entry point's own check.
TEST_F(TestCodegenFixtureEntryPoints, GetPredictionRejectsUnverifiableGraphOrConfig)
{
    const auto engineConfig = validConfig();
    const auto opGraph = validGraph();
    const auto unverifiable = unverifiableBuffer();
    int sentinel = 0;
    hipdnnPluginConstData_t prediction{&sentinel, 1};

    EXPECT_EQ(
        _getPrediction(
            _handle, &engineConfig, &unverifiable, HIPDNN_ENGINE_PREDICTION_ENGINE, 1, &prediction),
        HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(prediction.ptr, nullptr);
    EXPECT_EQ(prediction.size, 0U);

    prediction = {&sentinel, 1};
    EXPECT_EQ(
        _getPrediction(
            _handle, &unverifiable, &opGraph, HIPDNN_ENGINE_PREDICTION_ENGINE, 1, &prediction),
        HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_EQ(prediction.ptr, nullptr);
    EXPECT_EQ(prediction.size, 0U);
}

// A page missing a schema-required string is refused at the plugin boundary, and the
// plugin's allocation is still released.
TEST_F(TestEnginePredictionTransport, CandidatePageMissingARequiredFieldIsAPluginError)
{
    namespace fb = hipdnn_flatbuffers_sdk::data_objects;
    // Hand-built: the generated builder asserts that required fields are present.
    const auto candidatePage = [](bool withGraphId) {
        flatbuffers::FlatBufferBuilder builder;
        const auto graphId = builder.CreateString("graph");
        const auto deviceId = builder.CreateString("device");
        const auto deviceArch = builder.CreateString("gfx942");
        const auto features = builder.CreateString("{}");
        const auto start = builder.StartTable();
        if(withGraphId)
        {
            builder.AddOffset(fb::EngineCandidatePage::VT_GRAPH_ID, graphId);
        }
        builder.AddOffset(fb::EngineCandidatePage::VT_DEVICE_ID, deviceId);
        builder.AddOffset(fb::EngineCandidatePage::VT_DEVICE_ARCH, deviceArch);
        builder.AddOffset(fb::EngineCandidatePage::VT_PROBLEM_FEATURES, features);
        builder.AddOffset(fb::EngineCandidatePage::VT_DEVICE_FEATURES, features);
        const flatbuffers::Offset<fb::EngineCandidatePage> page(builder.EndTable(start));
        builder.Finish(fb::CreateEngineDetails(builder, 100, 0, 0, 0, page));
        return builder.Release();
    };
    flatbuffers::DetachedBuffer response;
    ON_CALL(*_plugin, enumerateCandidates(_handle, _, _, 0, 10, _))
        .WillByDefault([&response](hipdnnEnginePluginHandle_t,
                                   const hipdnnPluginConstData_t*,
                                   const hipdnnPluginConstData_t*,
                                   uint64_t,
                                   uint64_t,
                                   hipdnnPluginConstData_t* out) {
            *out = {response.data(), response.size()};
        });
    EXPECT_CALL(*_plugin, destroyEngineDetails(_handle, _)).Times(2);
    MockGraphDescriptor graph;
    EXPECT_CALL(graph, getSerializedGraph())
        .WillRepeatedly(Return(hipdnnPluginConstData_t{nullptr, 0}));
    const hipdnnPluginConstData_t engineConfig{nullptr, 0};

    // Control: the complete page is accepted, so the refusal below is the missing field.
    response = candidatePage(/*withGraphId=*/true);
    EXPECT_EQ(_resources->enumerateCandidates(100, engineConfig, &graph, 0, 10),
              std::vector<uint8_t>(response.data(), response.data() + response.size()));

    response = candidatePage(/*withGraphId=*/false);
    std::ignore = thrownMessage(
        [&] { std::ignore = _resources->enumerateCandidates(100, engineConfig, &graph, 0, 10); },
        HIPDNN_STATUS_PLUGIN_ERROR);
}

namespace
{

// A candidate page a plugin hands back for a request. An empty `refusal` means the page
// answers the request and is passed on; otherwise it is refused with that message.
struct CandidatePageCase
{
    const char* name;
    uint64_t requestOffset;
    uint64_t requestLimit;
    int64_t pageEngineId;
    uint64_t pageOffset;
    uint64_t totalCount;
    size_t candidateCount;
    const char* refusal;
};

class TestCandidatePageTransport : public TestEnginePredictionTransport
{
protected:
    static flatbuffers::DetachedBuffer
        candidatePage(int64_t engineId, uint64_t offset, uint64_t totalCount, size_t candidateCount)
    {
        namespace fb = hipdnn_flatbuffers_sdk::data_objects;
        fb::EngineDetailsT details;
        details.engine_id = engineId;
        details.candidate_page = std::make_unique<fb::EngineCandidatePageT>();
        auto& page = *details.candidate_page;
        page.graph_id = "graph";
        page.device_id = "device";
        page.device_arch = "gfx942";
        page.problem_features = "{}";
        page.device_features = "{}";
        page.total_count = totalCount;
        page.offset = offset;
        for(size_t index = 0; index < candidateCount; ++index)
        {
            auto candidate = std::make_unique<fb::EngineCandidateT>();
            candidate->id = "candidate-" + std::to_string(offset + index);
            candidate->kernel_features = "{}";
            page.candidates.push_back(std::move(candidate));
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(fb::EngineDetails::Pack(builder, &details));
        return builder.Release();
    }

    // Every enumeration hands out `_page`; the resource manager must release exactly
    // that allocation, once, whatever the outcome.
    void servePageAndExpectOneRelease()
    {
        ON_CALL(*_plugin, enumerateCandidates(_handle, _, _, _, _, _))
            .WillByDefault(
                [this](hipdnnEnginePluginHandle_t,
                       const hipdnnPluginConstData_t*,
                       const hipdnnPluginConstData_t*,
                       uint64_t,
                       uint64_t,
                       hipdnnPluginConstData_t* out) { *out = {_page.data(), _page.size()}; });
        expectOneReleaseOfPage();
    }

    void expectOneReleaseOfPage()
    {
        EXPECT_CALL(*_plugin, destroyEngineDetails(_, _)).Times(0);
        EXPECT_CALL(
            *_plugin,
            destroyEngineDetails(_handle,
                                 Pointee(Field(&hipdnnPluginConstData_t::ptr,
                                               Eq(static_cast<const void*>(_page.data()))))))
            .Times(1);
    }

    std::vector<uint8_t> enumerate(uint64_t offset, uint64_t limit)
    {
        EXPECT_CALL(_graph, getSerializedGraph())
            .WillRepeatedly(Return(hipdnnPluginConstData_t{nullptr, 0}));
        return _resources->enumerateCandidates(100, {nullptr, 0}, &_graph, offset, limit);
    }

    flatbuffers::DetachedBuffer _page;
    MockGraphDescriptor _graph;
};

class TestCandidatePageVerification : public TestCandidatePageTransport,
                                      public WithParamInterface<CandidatePageCase>
{
};

} // namespace

// The page must belong to the requested engine, start at the requested offset and hold
// exactly min(limit, total_count - offset) candidates: a full page before the end, the
// remainder on the final page.
TEST_P(TestCandidatePageVerification, PageIsPassedOnOnlyWhenItAnswersTheRequest)
{
    const auto& testCase = GetParam();
    _page = candidatePage(
        testCase.pageEngineId, testCase.pageOffset, testCase.totalCount, testCase.candidateCount);
    servePageAndExpectOneRelease();

    if(std::string_view(testCase.refusal).empty())
    {
        EXPECT_EQ(enumerate(testCase.requestOffset, testCase.requestLimit),
                  std::vector<uint8_t>(_page.data(), _page.data() + _page.size()));
        return;
    }
    const auto message = thrownMessage(
        [&] { std::ignore = enumerate(testCase.requestOffset, testCase.requestLimit); },
        HIPDNN_STATUS_PLUGIN_ERROR);
    EXPECT_THAT(message, HasSubstr(testCase.refusal));
}

constexpr const char* K_WRONG_ENGINE = "wrong enumeration engine";
constexpr const char* K_INCONSISTENT_PAGE = "inconsistent candidate page";

// Columns: request offset, request limit, page engine ID, page offset, total_count,
// candidates on the page, refusal.
INSTANTIATE_TEST_SUITE_P(
    CandidatePages,
    TestCandidatePageVerification,
    Values(
        CandidatePageCase{"FullPageBeforeTheEnd", 0, 10, 100, 0, 25, 10, ""},
        CandidatePageCase{"FullPageEndingExactlyAtTheEnd", 15, 10, 100, 15, 25, 10, ""},
        CandidatePageCase{"ShortFinalPage", 20, 10, 100, 20, 25, 5, ""},
        CandidatePageCase{"EmptyPageAtTheEnd", 25, 10, 100, 25, 25, 0, ""},
        CandidatePageCase{"PageForAnotherEngine", 0, 10, 101, 0, 25, 10, K_WRONG_ENGINE},
        CandidatePageCase{"PageAtAnotherOffset", 10, 10, 100, 0, 25, 10, K_INCONSISTENT_PAGE},
        CandidatePageCase{"LimitPlusOneBeforeTheEnd", 0, 10, 100, 0, 25, 11, K_INCONSISTENT_PAGE},
        CandidatePageCase{"ShortPageBeforeTheEnd", 0, 10, 100, 0, 25, 9, K_INCONSISTENT_PAGE},
        CandidatePageCase{"OneTooManyOnTheFinalPage", 20, 10, 100, 20, 25, 6, K_INCONSISTENT_PAGE},
        CandidatePageCase{"OneTooFewOnTheFinalPage", 20, 10, 100, 20, 25, 4, K_INCONSISTENT_PAGE},
        // total_count - offset would wrap to a huge remainder without the bound check.
        CandidatePageCase{"FullPagePastTheEnd", 30, 10, 100, 30, 25, 10, K_INCONSISTENT_PAGE}),
    [](const TestParamInfo<CandidatePageCase>& info) { return std::string(info.param.name); });

// A plugin that fails after writing a page: its failure reaches the caller and the page
// is still released once.
TEST_F(TestCandidatePageTransport, PageWrittenBeforeAPluginFailureIsReleasedOnce)
{
    _page = candidatePage(100, 0, 25, 10);
    ON_CALL(*_plugin, enumerateCandidates(_handle, _, _, _, _, _))
        .WillByDefault([this](hipdnnEnginePluginHandle_t,
                              const hipdnnPluginConstData_t*,
                              const hipdnnPluginConstData_t*,
                              uint64_t,
                              uint64_t,
                              hipdnnPluginConstData_t* out) {
            *out = {_page.data(), _page.size()};
            throw HipdnnException(HIPDNN_STATUS_PLUGIN_ERROR,
                                  "Candidate enumeration failed: device lost");
        });
    expectOneReleaseOfPage();

    const auto message
        = thrownMessage([&] { std::ignore = enumerate(0, 10); }, HIPDNN_STATUS_PLUGIN_ERROR);
    EXPECT_THAT(message, HasSubstr("Candidate enumeration failed: device lost"));
}
