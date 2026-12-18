// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "TestDescriptorRoot.hpp"
#include "core/Container.hpp"
#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"

/**
 * @file TestGpuJitkcConvRankingCost.cpp
 * @brief The host cost of the provider's applicability query (what hipDNN's
 *        get_ranked_engine_ids asks every plugin) on convolution graphs: one query per distinct
 *        graph, forward, backward data and backward weights, after one warm-up graph, as the
 *        jitkc conv engines walk their catalogs. Each graph is asked twice: the first query
 *        also pays what an engine does once per process (descriptors read, bounds resolved), the
 *        second is the steady cost. Reports both times and the engines that took the graph, so
 *        two builds can be compared graph for graph; checks nothing but that the query answers.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::ConvDirection;

struct Case
{
    const char* name;
    ConvDirection direction;
    ConvShape shape;
};

ConvShape shapeOf(int64_t n,
                  int64_t c,
                  int64_t k,
                  int64_t hw,
                  int64_t rs,
                  int64_t stride,
                  int64_t groups,
                  hipdnn_flatbuffers_sdk::data_objects::DataType type,
                  bool channelsLast)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = k;
    shape.groups = groups;
    shape.input = {hw, hw};
    shape.filter = {rs, rs};
    shape.prePadding = {rs / 2, rs / 2};
    shape.postPadding = {rs / 2, rs / 2};
    shape.stride = {stride, stride};
    shape.dilation = {1, 1};
    shape.dataType = type;
    shape.channelsLast = channelsLast;
    return shape;
}

TEST(TestGpuJitkcConvRankingCost, ApplicabilityQueryTimePerConvGraph)
{
    SKIP_IF_NO_DEVICES();
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto f16 = DataType::HALF;
    const auto f32 = DataType::FLOAT;
    const std::vector<Case> cases = {
        {"warm-up", ConvDirection::FORWARD, shapeOf(2, 16, 16, 16, 3, 1, 1, f16, true)},
        {"fwd 3x3 c64 nhwc f16",
         ConvDirection::FORWARD,
         shapeOf(8, 64, 64, 56, 3, 1, 1, f16, true)},
        {"fwd 1x1 c256k64 nhwc f16",
         ConvDirection::FORWARD,
         shapeOf(8, 256, 64, 56, 1, 1, 1, f16, true)},
        {"fwd 7x7s2 c3 nchw f32",
         ConvDirection::FORWARD,
         shapeOf(16, 3, 64, 224, 7, 2, 1, f32, false)},
        {"fwd 3x3 g32 c256 nhwc f16",
         ConvDirection::FORWARD,
         shapeOf(8, 256, 256, 28, 3, 1, 32, f16, true)},
        {"fwd 3x3 c128 nchw f32",
         ConvDirection::FORWARD,
         shapeOf(4, 128, 128, 28, 3, 1, 1, f32, false)},
        {"bwd 3x3 c64 nhwc f16",
         ConvDirection::BACKWARD_DATA,
         shapeOf(8, 64, 64, 56, 3, 1, 1, f16, true)},
        {"bwd 7x7s2 c3 nchw f32",
         ConvDirection::BACKWARD_DATA,
         shapeOf(16, 3, 64, 224, 7, 2, 1, f32, false)},
        {"bwd 1x1 c128k32 nchw f16",
         ConvDirection::BACKWARD_DATA,
         shapeOf(4, 128, 32, 28, 1, 1, 1, f16, false)},
        {"wrw 3x3 c64 nhwc f16",
         ConvDirection::BACKWARD_WEIGHTS,
         shapeOf(8, 64, 64, 56, 3, 1, 1, f16, true)},
        {"wrw 3x3 g4 c128 nchw f32",
         ConvDirection::BACKWARD_WEIGHTS,
         shapeOf(4, 128, 128, 28, 3, 1, 4, f32, false)},
        {"wrw 1x1 c256k64 nhwc f16",
         ConvDirection::BACKWARD_WEIGHTS,
         shapeOf(8, 256, 64, 28, 1, 1, 1, f16, true)},
    };

    std::map<int64_t, std::string> jitkcNames;
    for(const auto& entry : hip_kernel_provider::kernel_ingestor_engine::jitkc_conv::engines())
    {
        jitkcNames.emplace(hipdnn_data_sdk::utilities::engineNameToId(entry.engine),
                           std::string(entry.engine));
    }

#ifdef HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR
    // The jitkc conv engines ship in the production descriptor tree, which this binary's unit
    // root does not reach: add it (HIPDNN_DESCRIPTOR_RUNTIME_DIR adds a root, the unit sets stay).
    const auto product = hip_kernel_provider::testing::descriptorSetRoot(
        HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR);
    if(!std::filesystem::is_directory(product))
    {
        GTEST_SKIP() << "no production descriptor tree at " << product.string();
    }
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter productRoot(
        "HIPDNN_DESCRIPTOR_RUNTIME_DIR", product.string());
#else
    GTEST_SKIP() << "built without the production descriptor tree";
#endif
    core::Container container;
    auto& manager = container.getEngineManager();
    Handle handle;
    std::vector<double> times;
    std::vector<double> firstTimes;
    size_t jitkcTaken = 0;
    for(const auto& c : cases)
    {
        const auto builder = buildGraph(specFor(c.shape, c.direction));
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        const auto query = [&] {
            const auto start = std::chrono::steady_clock::now();
            auto found = manager.getApplicableEngineIds(handle, graph);
            const auto stop = std::chrono::steady_clock::now();
            return std::make_pair(std::move(found),
                                  std::chrono::duration<double, std::milli>(stop - start).count());
        };
        const auto [firstIds, first] = query();
        const auto [ids, ms] = query();
        EXPECT_EQ(firstIds, ids) << c.name;
        std::vector<std::string> names;
        for(const auto id : ids)
        {
            const auto name = jitkcNames.find(id);
            if(name != jitkcNames.end())
            {
                names.push_back(name->second);
            }
        }
        std::sort(names.begin(), names.end());
        jitkcTaken += names.size();
        std::cout << "[ranking cost] " << c.name << ": " << ms << " ms (first " << first << " ms), "
                  << ids.size() << " engine(s); jitkc:";
        for(const auto& name : names)
        {
            std::cout << " " << name;
        }
        std::cout << "\n";
        if(std::string(c.name) != "warm-up")
        {
            times.push_back(ms);
            firstTimes.push_back(first);
        }
    }
    // A query that no jitkc conv engine answers measures nothing: the tree did not load.
    EXPECT_GT(jitkcTaken, 0U) << "no jitkc conv engine took any graph";
    std::sort(times.begin(), times.end());
    std::sort(firstTimes.begin(), firstTimes.end());
    const double median = times[times.size() / 2];
    const double firstMedian = firstTimes[firstTimes.size() / 2];
    std::cout << "[ranking cost] median " << median << " ms (first " << firstMedian << " ms), max "
              << times.back() << " ms (first " << firstTimes.back() << " ms) over " << times.size()
              << " graphs\n";
    RecordProperty("median_ms", std::to_string(median));
    RecordProperty("first_median_ms", std::to_string(firstMedian));
    EXPECT_FALSE(times.empty());
}

} // namespace

#endif
