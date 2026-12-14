// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "harness/bundle/FrontendGraphEngineRunner.hpp"

#include <cstdint>
#include <string>
#include <vector>

#include <hipdnn_frontend/Graph.hpp>

#include "harness/GraphBenchmark.hpp"
#include "harness/GraphCapture.hpp"
#include "harness/SharedHandle.hpp"
#include "harness/bundle/EnginePlanSteps.hpp"
#include "harness/bundle/IntegrationTestBundle.hpp"

namespace hipdnn_integration_tests::bundle
{

GraphSession
    FrontendGraphEngineRunner::openGraph(const IntegrationTestBundle& bundle,
                                         const std::optional<LoadedEngine>& engineUnderTest)
{
    GraphSession session;

    auto handle = getSharedHandle();
    session.graph = std::make_unique<hipdnn_frontend::graph::Graph>();

    const std::vector<uint8_t> graphBytes(bundle.graphBuffer.data(),
                                          bundle.graphBuffer.data() + bundle.graphBuffer.size());

    if(const auto err = session.graph->from_binary(handle, graphBytes); !err.is_good())
    {
        session.buildFailed = true;
        session.buildError = err.get_message();
        return session;
    }

    // The only heuristic query this test makes. It is a pure read on the graph; plans
    // are created on this same object afterwards, by buildPlans().
    std::vector<int64_t> ids;
    session.engines.status = session.graph->get_ranked_engine_ids(ids);
    session.engines.rankedIds = std::move(ids);
    session.engines.accepted = enginesAccept(
        session.engines.status.get_code(), session.engines.rankedIds, engineUnderTest);

    return session;
}

EngineOpResult
    FrontendGraphEngineRunner::buildPlans(GraphSession& session,
                                          const std::optional<LoadedEngine>& engineUnderTest)
{
    if(session.graph == nullptr)
    {
        return EngineOpResult::failed("openGraph() produced no graph to compile");
    }
    // Applicability was settled once, in openGraph(); the callers have already
    // turned a decline into a skip, so reaching here means the engine takes it.
    return buildEnginePlans(*session.graph, engineUnderTest);
}

EngineOpResult
    FrontendGraphEngineRunner::execute(GraphSession& session,
                                       const std::optional<LoadedEngine>& engineUnderTest,
                                       VariantPack& variantPack)
{
    if(auto built = buildPlans(session, engineUnderTest); !built.ok)
    {
        return built;
    }
    return executeBuilt(session, variantPack);
}

EngineOpResult FrontendGraphEngineRunner::executeBuilt(GraphSession& session,
                                                       VariantPack& variantPack)
{
    if(session.graph == nullptr)
    {
        return EngineOpResult::failed("openGraph() produced no graph to execute");
    }
    return executeBuiltPlan(*session.graph, getSharedHandle(), variantPack);
}

hipdnn_frontend::AutotuneResult FrontendGraphEngineRunner::benchmark(
    GraphSession& session, VariantPack& variantPack, const BenchmarkSettings& settings)
{
    if(session.graph == nullptr)
    {
        hipdnn_frontend::AutotuneResult failed;
        failed.errorMessage = "openGraph() produced no graph to benchmark";
        return failed;
    }
    return benchmarkGraph(*session.graph, getSharedHandle(), variantPack, settings);
}

CaptureResult FrontendGraphEngineRunner::captureReplay(GraphSession& session,
                                                       VariantPack& variantPack,
                                                       const CaptureSettings& settings,
                                                       const ReplayHooks& hooks)
{
    if(session.graph == nullptr)
    {
        return CaptureResult::failed("openGraph() produced no graph to capture");
    }
    return captureGraph(*session.graph, getSharedHandle(), variantPack, settings, hooks);
}

} // namespace hipdnn_integration_tests::bundle
