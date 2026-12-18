// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/autotune/AutotuneTypes.hpp>

#include "harness/Benchmark.hpp"
#include "harness/Capture.hpp"
#include "harness/VariantPack.hpp"
#include "harness/bundle/GraphSession.hpp"
#include "harness/bundle/LoadedEngine.hpp"

namespace hipdnn_integration_tests::bundle
{

struct IntegrationTestBundle;

/// What one frontend operation did.
///
/// Returned rather than asserted so nothing below the harness owns a GTest
/// disposition: only the operation itself can tell an engine failure apart from any
/// other fatal failure in the same test, and only it knows how far the engine got.
struct EngineOpResult
{
    bool ok = false;
    /// The engine refused the graph. Distinct from `!ok`: a decline is the engine
    /// answering "not mine", which skips, while a failure is the engine breaking.
    bool declined = false;
    /// Plan compilation had already succeeded when this result was produced, so the
    /// engine reached BUILDABLE whatever happened next. Without it every engine
    /// error reads as "the engine never took the graph", and a bundle that only has
    /// to compile is denied the depth it actually reached.
    bool plansBuilt = false;
    std::string message;
    /// The frontend error code of the failed call; OK when the failure did not come
    /// from a frontend call.
    hipdnn_frontend::ErrorCode code = hipdnn_frontend::ErrorCode::OK;

    static EngineOpResult succeeded()
    {
        return {true, false, true, {}};
    }

    static EngineOpResult failed(std::string message,
                                 hipdnn_frontend::ErrorCode code = hipdnn_frontend::ErrorCode::OK)
    {
        return {false, false, false, std::move(message), code};
    }

    static EngineOpResult declinedBy(std::string message)
    {
        return {false, true, false, std::move(message)};
    }
};

/// Everything the harness does with a hipdnn_frontend::graph::Graph.
///
/// One seam, not three, because the three things the harness needs — load the
/// graph, compile plans for it, run it — all need the same shared handle and the
/// same device. Behind this interface a unit test needs neither, which is what
/// makes enforceAtLevel() and the whole verification body testable without an
/// engine plugin loaded.
///
/// Implementations MUST return a decline rather than throw
/// EngineNotApplicableError: "this engine will not take the graph" is an answer,
/// not an error.
class IGraphEngineRunner
{
public:
    IGraphEngineRunner() = default;
    virtual ~IGraphEngineRunner() = default;

    IGraphEngineRunner(const IGraphEngineRunner&) = delete;
    IGraphEngineRunner& operator=(const IGraphEngineRunner&) = delete;
    IGraphEngineRunner(IGraphEngineRunner&&) = delete;
    IGraphEngineRunner& operator=(IGraphEngineRunner&&) = delete;

    /// from_binary, plus the single get_ranked_engine_ids() query this test makes.
    /// A build failure comes back as GraphSession::buildFailed, not as a throw.
    virtual GraphSession openGraph(const IntegrationTestBundle& bundle,
                                   const std::optional<LoadedEngine>& engineUnderTest)
        = 0;

    /// Creates, checks and builds the plans. With `engineUnderTest` named, only that
    /// engine's plan is created, so its failure is never hidden by another engine's
    /// plan.
    virtual EngineOpResult buildPlans(GraphSession& session,
                                      const std::optional<LoadedEngine>& engineUnderTest)
        = 0;

    /// buildPlans(), then executeBuilt().
    /// Non-const because hipdnn_frontend::graph::Graph::execute() takes it that way.
    virtual EngineOpResult execute(GraphSession& session,
                                   const std::optional<LoadedEngine>& engineUnderTest,
                                   VariantPack& variantPack)
        = 0;

    /// Allocates the workspace and executes the plan a successful buildPlans() built
    /// into `variantPack`, without building again, so every failure it reports
    /// happened at execute.
    virtual EngineOpResult executeBuilt(GraphSession& session, VariantPack& variantPack) = 0;

    /// Times the engine of the plan execute() built, on `variantPack`, with
    /// Graph::autotune(). Called only after the outputs of execute() were verified.
    virtual hipdnn_frontend::AutotuneResult benchmark(GraphSession& session,
                                                      VariantPack& variantPack,
                                                      const BenchmarkSettings& settings)
        = 0;

    /// Captures the plan in `session` into a HIP graph on the handle's stream and
    /// replays it settings.replays times, running `hooks` around every replay. A
    /// decline means the engine does not report SUPPORTS_GRAPH_CAPTURE; a failure
    /// names the step that broke. Neither leaves the stream capturing.
    ///
    /// Under --graph-capture the plan is the one execute() built and verified, so it
    /// has already executed once. Under --graph-capture-first-execute the plan is
    /// freshly built and its captured execute() is its first: the Global-mode capture
    /// is the verified run, its replay supplies the outputs the test is graded on
    /// (`hooks` accept them, the caller compares), and the ThreadLocal and Relaxed
    /// captures follow on fresh plans after that verification.
    ///
    /// Only the first-execute lane measures free device memory: a change across the
    /// captured execute() is reported as an allocation. The check reads the whole
    /// device, so another process on the same GPU can trigger it. The three captures
    /// run in one process, so the check is meaningful for the first capture that loads
    /// each kernel code object in the process; the ThreadLocal and Relaxed captures
    /// verify capturability and replay.
    virtual CaptureResult captureReplay(GraphSession& session,
                                        VariantPack& variantPack,
                                        const CaptureSettings& settings,
                                        const ReplayHooks& hooks)
        = 0;
};

} // namespace hipdnn_integration_tests::bundle
