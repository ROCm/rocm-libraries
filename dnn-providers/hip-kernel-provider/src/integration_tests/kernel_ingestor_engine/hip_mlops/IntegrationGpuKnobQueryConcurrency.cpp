// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/LayernormAttributes.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace hip_kernel_provider::knob_query_concurrency::test
{

namespace
{

// The engine serving HIP MLops layernorm forward: the kernel ingestor's per-operation engine.
constexpr const char* SERVING_ENGINE_NAME = "hipkernel:LayernormFwd";

constexpr int NUM_THREADS = 16;
constexpr int NUM_QUERIES = 3000;

// Records only the first failure so the message names where it happened.
class FailureRecorder
{
public:
    void record(const std::string& message)
    {
        if(_count.fetch_add(1) == 0)
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            _first = message;
        }
    }

    int count() const
    {
        return _count.load();
    }

    std::string first() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _first;
    }

private:
    std::atomic<int> _count{0};
    mutable std::mutex _mutex;
    std::string _first;
};

// Empty when the two knobs agree on every published field, otherwise a description of both.
std::string knobMismatch(const Knob& got, const Knob& expected)
{
    const bool sameConstraint
        = (got.constraint() == nullptr) == (expected.constraint() == nullptr)
          && (got.constraint() == nullptr
              || got.constraint()->toString() == expected.constraint()->toString());
    if(got.knobId() != expected.knobId() || got.description() != expected.description()
       || got.isDeprecated() != expected.isDeprecated() || got.valueType() != expected.valueType()
       || got.defaultValue() != expected.defaultValue() || !sameConstraint)
    {
        return got.toString() + ", expected " + expected.toString();
    }
    return {};
}

// Every thread queries the knobs of `engineId` on the same const graph NUM_QUERIES times and
// compares each result with `referenceKnobs`.
void runKnobQueryStorm(const Graph& sharedGraph,
                       int64_t engineId,
                       const std::vector<Knob>& referenceKnobs,
                       FailureRecorder& failures)
{
    std::vector<std::thread> threads;
    threads.reserve(NUM_THREADS);
    for(int t = 0; t < NUM_THREADS; ++t)
    {
        threads.emplace_back([&sharedGraph, &failures, &referenceKnobs, engineId, t]() {
            for(int iter = 0; iter < NUM_QUERIES; ++iter)
            {
                std::vector<Knob> knobs;
                const auto err = sharedGraph.get_knobs_for_engine(engineId, knobs);
                std::string at = "thread ";
                at += std::to_string(t);
                at += " query ";
                at += std::to_string(iter);
                at += ": ";
                if(err.is_bad())
                {
                    std::string message = at;
                    message += "get_knobs_for_engine: ";
                    message += err.err_msg;
                    failures.record(message);
                    return;
                }
                if(knobs.size() != referenceKnobs.size())
                {
                    std::string message = at;
                    message += "got ";
                    message += std::to_string(knobs.size());
                    message += " knobs, expected ";
                    message += std::to_string(referenceKnobs.size());
                    failures.record(message);
                    return;
                }
                for(size_t i = 0; i < knobs.size(); ++i)
                {
                    const auto mismatch = knobMismatch(knobs[i], referenceKnobs[i]);
                    if(!mismatch.empty())
                    {
                        std::string message = at;
                        message += "knob ";
                        message += std::to_string(i);
                        message += " is ";
                        message += mismatch;
                        failures.record(message);
                        return;
                    }
                }
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }
}

class IntegrationGpuKnobQueryConcurrency : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();

        ASSERT_EQ(hipInit(0), hipSuccess);

        // Only the hip-kernel-provider plugin is loaded, so the ranking contains only its engines.
        const auto pluginPath = std::filesystem::weakly_canonical(
            hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / PLUGIN_PATH);
        const std::string pluginPathStr = pluginPath.string();
        const std::array<const char*, 1> paths = {pluginPathStr.c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);

        ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamCreate(&_stream), hipSuccess);
        ASSERT_EQ(hipdnnSetStream(_handle, _stream), HIPDNN_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            EXPECT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
        }
        if(_stream != nullptr)
        {
            EXPECT_EQ(hipStreamDestroy(_stream), hipSuccess);
        }
    }

    hipdnnHandle_t _handle = nullptr;
    hipStream_t _stream = nullptr;
};

} // namespace

// Port of the exploratory test Issue_T5_08_knob_queries_on_finalized_graph.
// Concurrent get_knobs_for_engine() calls on one finalized layernorm forward graph. The call
// takes no handle, so every thread goes through the graph's own hip-kernel-provider plugin
// handle, whose engine-details buffers each call stores and removes. Fails (crash in the plugin
// handle's map) if that bookkeeping is not synchronized, or if a call returns a different knob
// list than the single-threaded reference.
//
// hipkernel:LayernormFwd must rank first: a decline, or another engine ranking first, fails the
// test instead of skipping it. The HIP MLops layernorm forward pack has no workaround guard and
// no architecture restriction, and the suite is compiled only into builds whose product root
// offers the engine, so the only skip is the device check.
TEST_F(IntegrationGpuKnobQueryConcurrency, ConcurrentKnobQueriesOnLayernormGraph)
{
    Graph graph;
    graph.set_name("LayernormKnobQueryConcurrency");
    graph.set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const std::vector<int64_t> xDims = {8, 4, 1, 1};
    const std::vector<int64_t> xStrides = {4, 1, 1, 1};
    const std::vector<int64_t> affineDims = {1, 4, 1, 1};
    const auto affineStrides = hipdnn_data_sdk::utilities::generateStrides(affineDims);
    const auto x = std::make_shared<TensorAttributes>(
        makeTensorAttributes("x", DataType::FLOAT, xDims, xStrides));
    const auto scale = std::make_shared<TensorAttributes>(
        makeTensorAttributes("scale", DataType::FLOAT, affineDims, affineStrides));
    const auto bias = std::make_shared<TensorAttributes>(
        makeTensorAttributes("bias", DataType::FLOAT, affineDims, affineStrides));

    const auto epsilon = std::make_shared<TensorAttributes>();
    epsilon->set_name("epsilon").set_dim({1}).set_stride({1}).set_data_type(DataType::FLOAT);
    epsilon->set_compile_time_constant(1e-5f);

    LayernormAttributes layernormAttrs;
    layernormAttrs.set_epsilon(epsilon);
    layernormAttrs.set_forward_phase(NormFwdPhase::INFERENCE);

    const auto outputs = graph.layernorm(x, scale, bias, layernormAttrs);
    const auto& y = outputs[0];
    y->set_output(true).set_data_type(DataType::FLOAT);

    auto result = graph.validate();
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    result = graph.build_operation_graph(_handle);
    ASSERT_TRUE(result.is_good()) << result.err_msg;

    const int64_t engineId = hipdnn_data_sdk::utilities::engineNameToId(SERVING_ENGINE_NAME);
    std::vector<int64_t> rankedEngineIds;
    result = graph.get_ranked_engine_ids(rankedEngineIds);
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    ASSERT_FALSE(rankedEngineIds.empty());
    ASSERT_EQ(rankedEngineIds.front(), engineId)
        << SERVING_ENGINE_NAME << " does not rank first for the layernorm forward graph";

    std::vector<Knob> referenceKnobs;
    result = graph.get_knobs_for_engine(engineId, referenceKnobs);
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    ASSERT_FALSE(referenceKnobs.empty())
        << SERVING_ENGINE_NAME
        << " publishes a local_size knob for layernorm forward; with no "
           "knobs the per-knob comparison compares nothing";

    const Graph& sharedGraph = graph;
    FailureRecorder failures;
    runKnobQueryStorm(sharedGraph, engineId, referenceKnobs, failures);

    EXPECT_EQ(failures.count(), 0) << "first failure: " << failures.first();
}

} // namespace hip_kernel_provider::knob_query_concurrency::test
