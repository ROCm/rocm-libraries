// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/conv/solver_finders.hpp>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <exception>
#include <numeric>
#include <span>
#include <thread>

#include <miopen/conv_algo_name.hpp>
#include <miopen/handle.hpp>
#include <miopen/hipoc_kernel.hpp>

#include <hip/hip_runtime.h>
#include <miopen/config.h>
#include <miopen/env.hpp>
#include <miopen/kernel_tuning_mode.hpp>
#include <miopen/mlo_internal.hpp>
#include <miopen/perf_field.hpp>
#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/conv/problem_description.hpp>
#include <miopen/conv/wrw_invoke_params.hpp>
#include <miopen/solution.hpp>
#include <miopen/solver/problem_description_interpreter.hpp>
#include <miopen/utility/modified_z.hpp>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_GEMM)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_DIRECT)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_WINOGRAD)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_FFT)
MIOPEN_DECLARE_ENV_VAR_STR(MIOPEN_DEVICE_ARCH)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_COMPILE_ONLY)

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_FIND_CONV_INSUFFICIENT_WORKSPACE_ALLOW_FINDDB_UPDATE)

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_NAIVE_TIMEOUT, true)
MIOPEN_DECLARE_ENV_VAR_UINT64(MIOPEN_NAIVE_TIMEOUT_FACTOR, 300)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_NAIVE_BOUND_SKIP, true)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_SEARCH_CUTOFF, false)
MIOPEN_DECLARE_ENV_VAR_UINT64(MIOPEN_FIND_SKIP_PCT, 130)
MIOPEN_DECLARE_ENV_VAR_UINT64(MIOPEN_CONV_DIRECT_MAX_SIZE, 0)

namespace miopen {

namespace conv {
namespace {

class DirectSolverFinder : public SolversFinderMixin<ProblemDescription, ConvFindParameters>
{
protected:
    AlgorithmName GetAlgorithmName(const ProblemDescription& problem) const override
    {
        return AlgorithmName{ConvolutionAlgoToDirectionalString(miopenConvolutionAlgoDirect,
                                                                problem.GetDirection())};
    }

    bool IsEnabled(const ExecutionContext& /*ctx*/,
                   const ProblemDescription& problem,
                   const ConvFindParameters& parameters) const override
    {
        return (!parameters.use_winograd_only &&
                !IsAlgorithmDisabled(miopenConvolutionAlgoDirect, problem));
    }

    std::vector<solver::ConvSolution> FindImpl(const ExecutionContext& ctx,
                                               const ProblemDescription& problem,
                                               const AnyInvokeParams& invoke_ctx,
                                               const ConvFindParameters&,
                                               const std::optional<FindOptions>&) const override
    {
        /// \todo: actually use FindOptions
        return problem.GetDirection() != conv::Direction::BackwardWeights
                   ? FindAllDirectSolutions(ctx, problem, invoke_ctx)
                   : FindAllBwdWrW2DSolutions(ctx, problem, invoke_ctx);
    }
};

class ImplicitGemmSolverFinder : public SolversFinderMixin<ProblemDescription, ConvFindParameters>
{
protected:
    AlgorithmName GetAlgorithmName(const ProblemDescription& problem) const override
    {
        return AlgorithmName{ConvolutionAlgoToDirectionalString(miopenConvolutionAlgoImplicitGEMM,
                                                                problem.GetDirection())};
    }

    bool IsEnabled(const ExecutionContext& /*ctx*/,
                   const ProblemDescription& /*problem*/,
                   const ConvFindParameters& parameters) const override
    {
        return !parameters.use_winograd_only && !env::disabled(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM);
    }

    std::vector<solver::ConvSolution> FindImpl(const ExecutionContext& ctx,
                                               const ProblemDescription& problem,
                                               const AnyInvokeParams& invoke_ctx,
                                               const ConvFindParameters&,
                                               const std::optional<FindOptions>&) const override
    {
        /// \todo: actually use FindOptions
        return problem.GetDirection() != conv::Direction::BackwardWeights
                   ? FindAllImplicitGemmSolutions(ctx, problem, invoke_ctx)
                   : FindImplicitGemmWrWAllSolutions(ctx, problem, invoke_ctx);
    }
};

class FftSolverFinder : public SolversFinderMixin<ProblemDescription, ConvFindParameters>
{
protected:
    AlgorithmName GetAlgorithmName(const ProblemDescription& problem) const override
    {
        return AlgorithmName{
            ConvolutionAlgoToDirectionalString(miopenConvolutionAlgoFFT, problem.GetDirection())};
    }

    bool IsEnabled(const ExecutionContext& /*ctx*/,
                   const ProblemDescription& problem,
                   const ConvFindParameters& parameters) const override
    {
        return !parameters.use_winograd_only &&
               problem.GetDirection() != conv::Direction::BackwardWeights &&
               !env::disabled(MIOPEN_DEBUG_CONV_FFT);
    }

    std::vector<solver::ConvSolution> FindImpl(const ExecutionContext& ctx,
                                               const ProblemDescription& problem,
                                               const AnyInvokeParams& invoke_ctx,
                                               const ConvFindParameters&,
                                               const std::optional<FindOptions>&) const override
    {
        /// \todo: actually use FindOptions
        return FindAllFFTSolutions(ctx, problem, invoke_ctx);
    }
};

class GemmSolverFinder : public SolversFinderMixin<ProblemDescription, ConvFindParameters>
{
protected:
    AlgorithmName GetAlgorithmName(const ProblemDescription& problem) const override
    {
        return AlgorithmName{
            ConvolutionAlgoToDirectionalString(miopenConvolutionAlgoGEMM, problem.GetDirection())};
    }

    bool IsEnabled(const ExecutionContext& /*ctx*/,
                   const ProblemDescription& /*problem*/,
                   const ConvFindParameters& parameters) const override
    {
        return !parameters.use_winograd_only && !env::disabled(MIOPEN_DEBUG_CONV_GEMM);
    }

    std::vector<solver::ConvSolution> FindImpl(const ExecutionContext& ctx,
                                               const ProblemDescription& problem,
                                               const AnyInvokeParams& invoke_ctx,
                                               const ConvFindParameters&,
                                               const std::optional<FindOptions>&) const override
    {
        /// \todo: actually use FindOptions
        return FindAllGemmSolutions(ctx, problem, invoke_ctx);
    }
};

class WinogradSolverFinder : public SolversFinderMixin<ProblemDescription, ConvFindParameters>
{
protected:
    AlgorithmName GetAlgorithmName(const ProblemDescription& problem) const override
    {
        return AlgorithmName{ConvolutionAlgoToDirectionalString(miopenConvolutionAlgoWinograd,
                                                                problem.GetDirection())};
    }

    bool IsEnabled(const ExecutionContext& /*ctx*/,
                   const ProblemDescription& /*problem*/,
                   const ConvFindParameters& /*parameters*/) const override
    {
        return !env::disabled(MIOPEN_DEBUG_CONV_WINOGRAD);
    }

    std::vector<solver::ConvSolution> FindImpl(const ExecutionContext& ctx,
                                               const ProblemDescription& problem,
                                               const AnyInvokeParams& invoke_ctx,
                                               const ConvFindParameters& parameters,
                                               const std::optional<FindOptions>&) const override
    {
        /// \todo: actually use FindOptions
        auto ctx_copy = ctx;
        if(parameters.use_winograd_only)
            ctx_copy.use_dynamic_solutions_only = true;
        return problem.GetDirection() != conv::Direction::BackwardWeights
                   ? FindAllWinogradSolutions(ctx_copy, problem, invoke_ctx)
                   : FindWinogradWrWAllSolutions(ctx_copy, problem, invoke_ctx);
    }
};

} // namespace

const std::vector<std::unique_ptr<ISolversFinder>>& GetConvSolverFinders()
{
    static const auto finders = []() {
        auto tmp = std::vector<std::unique_ptr<ISolversFinder>>{};
        tmp.emplace_back(std::make_unique<ImplicitGemmSolverFinder>());
        tmp.emplace_back(std::make_unique<GemmSolverFinder>());
        tmp.emplace_back(std::make_unique<WinogradSolverFinder>());
        tmp.emplace_back(std::make_unique<FftSolverFinder>());
        tmp.emplace_back(std::make_unique<DirectSolverFinder>());
        return tmp;
    }();

    return finders;
}

} // namespace conv

namespace {

struct NaiveWarmup
{
    enum class Status
    {
        Completed,
        TimedOut,
        ScratchUnavailable,
        UnsupportedInvokeParams,
    };

    Status status;
    float elapsed;
};

/// Redirects the handle onto a tracker-owned stream with profiling off, restoring
/// both on scope exit so no early return can strand the handle off the root stream.
struct AutoExclusiveStream
{
    AutoExclusiveStream(const Handle& h, hipStream_t stream)
        : handle(h), prev_profiling(h.IsProfilingEnabled())
    {
        handle.SetExclusiveStream(stream);
        handle.EnableProfiling(false);
    }

    ~AutoExclusiveStream()
    {
        handle.SetExclusiveStream(nullptr);
        handle.EnableProfiling(prev_profiling);
    }

    AutoExclusiveStream(const AutoExclusiveStream&)            = delete;
    AutoExclusiveStream& operator=(const AutoExclusiveStream&) = delete;

private:
    const Handle& handle;
    bool prev_profiling;
};

std::string NaiveSkipReason(NaiveWarmup::Status status, float best_time)
{
    switch(status)
    {
    case NaiveWarmup::Status::TimedOut:
        return "exceeded " + std::to_string(env::value(MIOPEN_NAIVE_TIMEOUT_FACTOR)) +
               "% of best non-naive time (" + std::to_string(best_time) + " ms)";
    case NaiveWarmup::Status::ScratchUnavailable:
        return "output tensor exceeds the scratch buffer cap";
    case NaiveWarmup::Status::UnsupportedInvokeParams:
        return "invoke params type does not support scratch redirection";
    case NaiveWarmup::Status::Completed: break;
    }
    return "completed";
}

/// Time, in ms, a naive solver may take before TryNaiveWithTimeout() gives up on it.
float NaiveBudgetMs(float best_time)
{
    return best_time * static_cast<float>(env::value(MIOPEN_NAIVE_TIMEOUT_FACTOR)) / 100.0f;
}

bool IsNaiveSolution(const solver::ConvSolution& s)
{
    return s.solver_id.find("Naive") != std::string::npos;
}

} // namespace

static NaiveWarmup TryNaiveWithTimeout(const Handle& handle,
                                       const Invoker& invoker,
                                       const AnyInvokeParams& invoke_ctx,
                                       float best_time)
{
    std::shared_ptr<ScratchAllocation> scratch;
    AnyInvokeParams scratch_ctx;

    if(invoke_ctx.IsOfType<conv::DataInvokeParams>())
    {
        auto params = invoke_ctx.CastTo<conv::DataInvokeParams>();
        scratch     = handle.GetScratchBuffer(params.tensors.outDesc.GetNumBytes());
        if(!scratch)
            return {NaiveWarmup::Status::ScratchUnavailable, 0.0f};
        params.tensors.out = scratch->buffer.get();
        scratch_ctx        = AnyInvokeParams{params};
    }
    else if(invoke_ctx.IsOfType<conv::WrWInvokeParams>())
    {
        auto params = invoke_ctx.CastTo<conv::WrWInvokeParams>();
        scratch     = handle.GetScratchBuffer(params.tensors.dwDesc.GetNumBytes());
        if(!scratch)
            return {NaiveWarmup::Status::ScratchUnavailable, 0.0f};
        params.tensors.dw = scratch->buffer.get();
        scratch_ctx       = AnyInvokeParams{params};
    }
    else
        return {NaiveWarmup::Status::UnsupportedInvokeParams, 0.0f};

    auto& tracker = handle.GetStreamTracker();
    auto slot     = tracker.acquire(handle);
    slot.scratch  = scratch;

    AutoExclusiveStream stream_guard{handle, slot.stream};

    HipEventPtr ev_start = make_hip_event();
    HipEventPtr ev_stop  = make_hip_event();

    try
    {
        auto ev_status = hipEventRecord(ev_start.get(), slot.stream);
        if(ev_status != hipSuccess)
            MIOPEN_THROW_HIP_STATUS(ev_status, "Failed to record naive start event");
        invoker(handle, scratch_ctx);
        ev_status = hipEventRecord(ev_stop.get(), slot.stream);
        if(ev_status != hipSuccess)
            MIOPEN_THROW_HIP_STATUS(ev_status, "Failed to record naive stop event");
    }
    catch(...)
    {
        // Kernels launched before the throw may still be running. Mark the end of
        // whatever reached the stream, so the slot stays reclaimable without its
        // callback. An event that was never recorded reads as complete, so hand
        // it over only if this record succeeded.
        if(hipEventRecord(ev_stop.get(), slot.stream) == hipSuccess)
            slot.done = StreamTracker::EventPtr{std::move(ev_stop)};
        tracker.abandon(slot);
        throw;
    }

    const float naive_budget = NaiveBudgetMs(best_time);
    const auto deadline      = std::chrono::steady_clock::now() +
                          std::chrono::microseconds(static_cast<long long>(naive_budget * 1000));
    bool finished = false;
    while(std::chrono::steady_clock::now() < deadline)
    {
        if(hipEventQuery(ev_stop.get()) == hipSuccess)
        {
            finished = true;
            break;
        }
        std::this_thread::yield();
    }

    if(finished)
    {
        tracker.release(slot);
        float warmup_elapsed = 0.0f;
        (void)hipEventElapsedTime(&warmup_elapsed, ev_start.get(), ev_stop.get());
        return {NaiveWarmup::Status::Completed, warmup_elapsed};
    }

    // Hand the stop event over rather than destroying it: it is already recorded
    // after this evaluation's last kernel, so it is exactly the point at which the
    // stream becomes reusable, and testing it beats polling the stream.
    slot.done = StreamTracker::EventPtr{std::move(ev_stop)};
    tracker.abandon(slot);
    return {NaiveWarmup::Status::TimedOut, 0.0f};
}

namespace {

struct InvokerTiming
{
    Invoker invoker;
    std::vector<float> samples;
    std::vector<KernelExecutionData> kernels;
    const solver::ConvSolution* solution = nullptr;
    bool failed                          = false;
    bool fits                            = true;
};

using conv::detail::FindRuns;

// Spread the samples across the same time window. A transient load can bias an
// entire block of consecutive samples, surviving the per-solver outlier filter.
std::vector<InvokerTiming> InterleaveForward(const Handle& handle,
                                             const auto& groups,
                                             const AnyInvokeParams& invoke_ctx,
                                             std::size_t total)
{
    std::vector<InvokerTiming> timings(total);
    std::size_t index    = 0;
    std::size_t eligible = 0;
    for(const auto& group : groups)
    {
        for(const auto& sol : group.second)
        {
            auto& timing = timings[index++];
            if(IsNaiveSolution(sol))
                continue;
            timing.fits = conv::IsEnoughWorkspace(
                "EvaluateInvokers", solver::Id{sol.solver_id}, sol.workspace_sz, &invoke_ctx);
            if(!timing.fits)
                continue;
            timing.solution = &sol;
            ++eligible;
        }
    }
    // Preserve the normal evaluation path (including scoring) when there
    // is no comparison to make. Non-fitting entries still protect the DB.
    if(eligible < 2)
        return timings;

    const bool logging = IsLoggingKernel();
    conv::detail::InterleaveSamples(timings, [&](InvokerTiming& timing, int run) {
        if(!timing.solution || timing.failed)
            return;
        if(run == 0)
        {
            const auto& sol = *timing.solution;
            if(!sol.invoker_factory)
                MIOPEN_THROW("Invoker is not provided by solver " + sol.solver_id);
            MIOPEN_LOG_I("Evaluating Solver: " << sol.solver_id << " (interleaved)");
            timing.invoker = handle.PrepareInvoker(*sol.invoker_factory, sol.construction_params);
        }
        try
        {
            // Save each solver's kernel log until its samples are scored below.
            if(logging)
            {
                auto& active = GetJsonAccumulator().current_config.kernels;
                struct Restore
                {
                    std::vector<KernelExecutionData>& active;
                    std::vector<KernelExecutionData>& saved;
                    ~Restore() { active.swap(saved); }
                } restore{active, timing.kernels};
                active.swap(timing.kernels);
                timing.invoker(handle, invoke_ctx);
            }
            else
                timing.invoker(handle, invoke_ctx);
            if(run != 0)
                timing.samples.push_back(handle.GetKernelTime());
        }
        catch(const miopen::Exception& ex)
        {
            MIOPEN_LOG_E(timing.solution->solver_id << ": " << ex.what());
            timing.failed = true;
        }
    });
    return timings;
}

/// Register invoker only for the best solution within algorithm.
std::vector<Solution> EvaluateInvokers(const Handle& handle,
                                       const std::vector<solver::ConvSolution>& solutions,
                                       const AlgorithmName& algorithm_name,
                                       const NetworkConfig& network_config,
                                       const AnyInvokeParams& invoke_ctx,
                                       FindCoreResult& core_result,
                                       bool force_attach_binary,
                                       bool& non_naive_succeeded,
                                       std::span<InvokerTiming> timings)
{
    std::vector<Solution> ret;

    assert(timings.empty() || timings.size() == solutions.size());
    const auto arch = env::value(MIOPEN_DEVICE_ARCH);
    if(!arch.empty())
        return ret;

    const auto is_naive_solver = IsNaiveSolution;

    bool naive_timeout       = env::value(MIOPEN_NAIVE_TIMEOUT);
    bool using_search_cutoff = env::value(MIOPEN_SEARCH_CUTOFF);
    // Defer Naive only when a non-Naive alternative exists across all algorithms or this one.
    const bool defer_naive =
        naive_timeout &&
        (non_naive_succeeded || std::any_of(solutions.begin(), solutions.end(), [&](const auto& s) {
             return !is_naive_solver(s);
         }));
    auto selected     = miopen::solver::ConvSolution{miopenStatusUnknownError};
    auto best         = std::numeric_limits<float>::max();
    auto best_invoker = Invoker{};
    std::vector<float> samples;

    // Iterate non-Naive solutions first, Naive last
    std::vector<std::size_t> order(solutions.size());
    std::iota(order.begin(), order.end(), 0);
    if(defer_naive)
    {
        std::stable_partition(order.begin(), order.end(), [&](std::size_t i) {
            return !is_naive_solver(solutions[i]);
        });
    }

    for(std::size_t idx : order)
    {
        const auto& sol = solutions[idx];

        const bool is_naive     = is_naive_solver(sol);
        const bool cutoff_naive = defer_naive && is_naive && non_naive_succeeded;

        auto* timing = timings.empty() ? nullptr : &timings[idx];
        if(timing != nullptr && timing->failed)
            continue;
        if(timing != nullptr && !is_naive
               ? !timing->fits
               : !conv::IsEnoughWorkspace(
                     "EvaluateInvokers", solver::Id{sol.solver_id}, sol.workspace_sz, &invoke_ctx))
        {
            // Providing smaller workspace may result in the selection of a slow convolution
            // algorithm, and therefore affect library performance. Moreover, sub-optimal data may
            // be cached in the user's find-db. This means that the performance drop will become
            // persistent, i.e. even providing sufficient workspace won't restore the performance.
            // To get rid of this problem, the user will need to either remove the user's find-db,
            // or repeat miopenFindConvolution*() with affected convolution configs in Normal Find
            // Mode (the latter will overwrite sub-optimal user's find-db records).
            //
            // That is why we do not write sub-optimal results into persistent find-db (on disk)
            // unless this is explicitly enabled via environment setting.
            if(!env::enabled(MIOPEN_FIND_CONV_INSUFFICIENT_WORKSPACE_ALLOW_FINDDB_UPDATE))
                core_result.is_optimal = false;
            continue;
        }

        // A naive solver that cannot finish inside its timeout budget is abandoned after it has
        // been built and launched, and the kernel it leaves behind keeps running on the device.
        // When its run time cannot be below the budget, skip it before building and launching it.
        // The outcome is the one TryNaiveWithTimeout() would reach, without the abandoned kernel.
        if(cutoff_naive && env::value(MIOPEN_NAIVE_BOUND_SKIP) &&
           core_result.naive_floor_ms > 0.0f &&
           core_result.naive_floor_ms > NaiveBudgetMs(core_result.find_search_best_time))
        {
            MIOPEN_LOG_I("Skipped naive solver "
                         << algorithm_name.ToString() << ":" << sol.solver_id
                         << ": run time lower bound " << core_result.naive_floor_ms
                         << " ms exceeds " << std::dec << env::value(MIOPEN_NAIVE_TIMEOUT_FACTOR)
                         << "% of best non-naive time (" << core_result.find_search_best_time
                         << " ms)");
            continue;
        }

        if(!sol.invoker_factory)
            MIOPEN_THROW("Invoker is not provided by solver " + sol.solver_id);

        float skip_time = core_result.find_search_best_time;
        if(skip_time < std::numeric_limits<float>::max())
        {
            skip_time *= env::value(MIOPEN_FIND_SKIP_PCT) / 100.0f;
        }
        if(timing == nullptr || !timing->invoker)
            MIOPEN_LOG_I("Evaluating Solver: " << algorithm_name.ToString() << ":"
                                               << sol.solver_id);

        std::vector<Program> programs;
        const auto invoker = timing != nullptr && timing->invoker
                                 ? std::move(timing->invoker)
                                 : handle.PrepareInvoker(*sol.invoker_factory,
                                                         sol.construction_params,
                                                         force_attach_binary ? &programs : nullptr);

        try
        {
            // Log solution name for grouped kernel logging
            const auto solver_id_obj = solver::Id{sol.solver_id};

            if(IsLoggingKernel())
            {
                LogSolutionName(sol.solver_id, solver_id_obj.Value(), sol.workspace_sz);

                // Extract kernel name from first kernel in solution (if available)
                std::string kernel_name;
                if(!sol.construction_params.empty() &&
                   !sol.construction_params[0].kernel_name.empty())
                {
                    kernel_name = sol.construction_params[0].kernel_name;
                }
                else
                {
                    kernel_name = sol.solver_id; // Fallback to solver name
                }

                // Interleaved samples are emitted as one record per solver here.
                AddPerformanceConfig(kernel_name, "");
            }
            // Run invoker max 8 times, with ~5 sec time limit.
            using elapsed_t                 = decltype(handle.GetKernelTime());
            constexpr elapsed_t TIME_MS_MAX = 5000.0;
            auto elapsed                    = static_cast<elapsed_t>(0);
            auto first_elapsed              = static_cast<elapsed_t>(0);
            int i                           = 0;
            samples.clear();

            const bool interleaved = timing != nullptr && !timing->samples.empty();
            if(interleaved)
            {
                samples = std::move(timing->samples);
                if(IsLoggingKernel())
                    GetJsonAccumulator().current_config.kernels = std::move(timing->kernels);
                i = FindRuns;
            }
            else if(cutoff_naive)
            {
                const auto warmup = TryNaiveWithTimeout(
                    handle, invoker, invoke_ctx, core_result.find_search_best_time);
                if(warmup.status != NaiveWarmup::Status::Completed)
                {
                    MIOPEN_LOG_I(
                        "Skipped naive solver "
                        << algorithm_name.ToString() << ":" << sol.solver_id << ": "
                        << NaiveSkipReason(warmup.status, core_result.find_search_best_time));
                    continue;
                }
                first_elapsed = warmup.elapsed;
                i             = 1;
            }

            while(i < FindRuns && elapsed < TIME_MS_MAX)
            {
                invoker(handle, invoke_ctx);

                // don't include warm-up run in our samples.
                if(i > 0)
                {
                    samples.push_back(handle.GetKernelTime());
                    if(i == 1 && using_search_cutoff && samples.front() > 1.0f &&
                       samples.front() > skip_time)
                    {
                        MIOPEN_LOG_I("Skipping (Slow) Solver: "
                                     << algorithm_name.ToString() << ":" << sol.solver_id << " "
                                     << samples.front() << " > " << skip_time);
                        break;
                    }
                }
                else
                {
                    // Keep first run just in case we go over the limit, and have no samples.
                    first_elapsed = handle.GetKernelTime();
                }
                ++i;
            }

            if(samples.size() > 0)
            {
                if(IsLoggingKernel())
                {
                    // Update the performance config with the collected samples
                    AddInvokerTimes(samples);
                    // Emit this solver's record now. Relying on the *next* LogSolutionName() to
                    // flush loses the record of the last solver evaluated in a Find -- which is
                    // always a Direct-algorithm solver, i.e. ConvDirectNaiveConv*, because the
                    // Direct finder runs last. Flushing here makes every evaluated solver
                    // observable in the performance logs.
                    FlushJsonAccumulator();
                }
                // A short burst can affect a minority of interleaved samples even
                // when their median absolute deviation is zero. In that case the
                // modified z-score filter would keep every delayed measurement.
                elapsed = interleaved ? miopen::median(samples)
                                      : miopen::removeHighOutliersAndGetMean(samples, 2.0f);
            }
            else
            {
                elapsed = first_elapsed;
            }

            MIOPEN_THROW_IF(elapsed <= 0, "Invalid elapsed time detected in EvaluateInvokers");

            MIOPEN_LOG_I("solution(current vs best):" << sol << ": " << elapsed
                                                      << (elapsed < best ? " < " : " >= ") << best);
            if(elapsed < best)
            {
                best         = elapsed;
                selected     = sol;
                best_invoker = invoker;
                if(best < core_result.find_search_best_time)
                    core_result.find_search_best_time = best;
            }

            auto solution = Solution{solver::Id{sol.solver_id}, elapsed, sol.workspace_sz};
            if(force_attach_binary)
                solution.SetInvoker(invoker, programs, sol.construction_params);
            else
                solution.SetInvoker(invoker, {}, {});
            ret.emplace_back(std::move(solution));
            if(!is_naive)
                non_naive_succeeded = true;
        }
        catch(const miopen::Exception& ex)
        {
            MIOPEN_LOG_E(ex.what());
        }
    }

    if(!selected.Succeeded())
    {
        ret.clear();
        return ret;
    }

    handle.RegisterInvoker(best_invoker, network_config, selected.solver_id, algorithm_name);
    MIOPEN_LOG_I("Selected: " << selected << ": " << best
                              << ", workspace_sz = " << selected.workspace_sz);

    return ret;
}

} // namespace

std::vector<Solution> EvaluateInvokers(const Handle& handle,
                                       const std::vector<solver::ConvSolution>& solutions,
                                       const AlgorithmName& algorithm_name,
                                       const NetworkConfig& network_config,
                                       const AnyInvokeParams& invoke_ctx,
                                       FindCoreResult& core_result,
                                       bool force_attach_binary,
                                       bool& non_naive_succeeded)
{
    return EvaluateInvokers(handle,
                            solutions,
                            algorithm_name,
                            network_config,
                            invoke_ctx,
                            core_result,
                            force_attach_binary,
                            non_naive_succeeded,
                            {});
}

FindCoreResult FindCore(const AnyInvokeParams& invoke_ctx,
                        const ExecutionContext& ctx,
                        const ProblemDescriptionBase& problem,
                        const PrimitiveFindParameters& parameters,
                        const std::vector<std::unique_ptr<ISolversFinder>>& finders,
                        const std::optional<FindOptions>& options,
                        bool force_attach_binary)
{
    auto& handle = ctx.GetStream();

    // Find
    auto solutions = std::vector<std::pair<AlgorithmName, std::vector<solver::ConvSolution>>>{};
    std::transform(
        finders.begin(), finders.end(), std::inserter(solutions, solutions.end()), [&](auto&& f) {
            return std::make_pair(f->GetAlgorithmName(problem),
                                  f->Find(ctx, problem, invoke_ctx, parameters, options));
        });

    std::size_t total = 0;

    for(auto it = solutions.begin(); it != solutions.end();)
    {
        if(it->second.empty())
        {
            it = solutions.erase(it);
            continue;
        }

        total += it->second.size();
        ++it;
    }

    const bool naive_timeout = env::value(MIOPEN_NAIVE_TIMEOUT);
    const bool bound_skip    = naive_timeout && env::value(MIOPEN_NAIVE_BOUND_SKIP);
    bool has_naive           = false;
    bool has_non_naive       = false;
    for(const auto& ss : solutions)
        for(const auto& s : ss.second)
        {
            has_naive |= IsNaiveSolution(s);
            has_non_naive |= !IsNaiveSolution(s);
        }

    float naive_floor_ms = 0.0f;
    if(bound_skip && has_naive && has_non_naive)
    {
        if(const auto* conv_problem = dynamic_cast<const conv::ProblemDescription*>(&problem))
            naive_floor_ms = conv::NaiveTimeFloorMs(handle, *conv_problem);
    }

    // With the run-time bound on, naive solvers are left out of the precompile list when another
    // solver is available. A naive solver that EvaluateInvokers() decides to run is built then, by
    // PrepareInvoker(). The ones it skips are never built. The bound skips only with a positive
    // floor, so naive stays in the list when naive_floor_ms is 0 (no tap reads inside the input,
    // the device clock is unavailable, or the problem is not a convolution). Runs that build every
    // kernel and do not evaluate them (MIOPEN_DEBUG_COMPILE_ONLY, MIOPEN_DEVICE_ARCH) keep naive in
    // the list. MIOPEN_NAIVE_BOUND_SKIP=0 precompiles everything, as before the bound existed.
    const bool precompile_naive = !bound_skip || !has_non_naive || naive_floor_ms <= 0.0f ||
                                  env::enabled(MIOPEN_DEBUG_COMPILE_ONLY) ||
                                  !env::value(MIOPEN_DEVICE_ARCH).empty();

    // Precompile
    {
        auto all = std::vector<const miopen::solver::ConvSolution*>{};
        all.reserve(total);
        for(const auto& ss : solutions)
            for(const auto& s : ss.second)
                if(precompile_naive || !IsNaiveSolution(s))
                    all.push_back(&s);
        PrecompileSolutions(handle, all, force_attach_binary);
    }

    if(env::enabled((MIOPEN_DEBUG_COMPILE_ONLY)))
        MIOPEN_THROW(
            miopenStatusGpuOperationsSkipped,
            "MIOPEN_DEBUG_COMPILE_ONLY is enabled, escaping forward convolution. Search skipped.");

    // Evaluate Invokers
    // Solver selection benchmarking. Without an explicit phase the thread-local default
    // (KernelPhase::Unknown) is used, so every solver timed here is logged as
    // "phase":"unknown". EvaluateConvSolutions() already scopes its identical call to
    // EvaluateInvokers() with SolverTuning; match it so Find timings are attributable.
    ScopedKernelPhase phase_scope(KernelPhase::SolverTuning);
    AutoEnableProfiling enableProfiling{handle};
    const auto network_config = problem.MakeNetworkConfig();
    auto ret                  = FindCoreResult();
    ret.is_optimal            = true;
    ret.naive_floor_ms        = naive_floor_ms;

    ret.solutions.reserve(total);

    // Cutoff decisions need earlier scores. Leave those, binary capture and
    // timed naive warmups on their existing paths.
    std::vector<InvokerTiming> timings;
    if(const auto* p = dynamic_cast<const conv::ProblemDescription*>(&problem);
       p != nullptr && p->IsDirectionForward() && total > 1 && !force_attach_binary &&
       !env::value(MIOPEN_SEARCH_CUTOFF) && env::value(MIOPEN_DEVICE_ARCH).empty())
        timings = InterleaveForward(handle, solutions, invoke_ctx, total);

    auto remaining           = std::span{timings};
    bool non_naive_succeeded = false;
    for(const auto& ss : solutions)
    {
        auto evaluated =
            EvaluateInvokers(handle,
                             ss.second,
                             ss.first,
                             network_config,
                             invoke_ctx,
                             ret,
                             force_attach_binary,
                             non_naive_succeeded,
                             remaining.empty() ? remaining : remaining.first(ss.second.size()));
        if(!remaining.empty())
            remaining = remaining.subspan(ss.second.size());

        ret.solutions.insert(ret.solutions.end(),
                             std::make_move_iterator(evaluated.begin()),
                             std::make_move_iterator(evaluated.end()));
    }

    return ret;
}

namespace conv {

namespace detail {
/// Determine if problem size exceeds threshold for Direct solver.
///
/// The result tensor is used to estimate problem size.
/// The maximum size is determined by MIOPEN_CONV_DIRECT_MAX_SIZE environment variable.
///
/// @param problem The convolution problem description.
bool IsDirectProblemTooLarge(const ProblemDescription& problem)
{
    const unsigned long long max_size = env::value(MIOPEN_CONV_DIRECT_MAX_SIZE);
    // 0 means no limit
    if(max_size == 0)
        return false;

    // For FWD/BWD: 'out' is the result (swapped in BWD)
    // For WRW: 'weights' is the result (out is dy, not dw)
    const size_t problem_size = problem.IsDirectionBackwardWrW()
                                    ? problem.GetWeights().GetElementSize()
                                    : problem.GetOut().GetElementSize();

    // Problem size is within limit
    if(problem_size <= max_size)
        return false;

    MIOPEN_LOG_I2("DirectSolverFinder disabled for problem size "
                  << problem_size << " > " << max_size << " (MIOPEN_CONV_DIRECT_MAX_SIZE)");
    return true;
}
} // namespace detail

bool IsAlgorithmDisabled(miopenConvAlgorithm_t algo, const ProblemDescription& problem)
{
    switch(algo)
    { // clang-format off
    case miopenConvolutionAlgoGEMM:
#if MIOPEN_USE_GEMM
        return env::disabled(MIOPEN_DEBUG_CONV_GEMM);
#else
        return true;
#endif
    case miopenConvolutionAlgoDirect:
        return env::disabled(MIOPEN_DEBUG_CONV_DIRECT) || detail::IsDirectProblemTooLarge(problem);
    case miopenConvolutionAlgoFFT:
        return env::disabled(MIOPEN_DEBUG_CONV_FFT);
    case miopenConvolutionAlgoWinograd:
        return env::disabled(MIOPEN_DEBUG_CONV_WINOGRAD);
    case miopenConvolutionAlgoImplicitGEMM:
        return env::disabled(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM);
    } // clang-format on

    // Disable future algos by default to enforce explicit handling
    return true;
}

namespace {

constexpr std::int64_t FloorDiv(std::int64_t a, std::int64_t b)
{
    return a / b - ((a % b != 0 && a < 0) ? 1 : 0);
}

/// Number of (output position, filter tap) pairs along one spatial dimension for which the tap
/// reads inside the input, that is 0 <= stride * o - pad + dil * t < in. The naive kernels skip
/// the other taps (see fwd_filter_range and bwd_filter_range in naive_conv.hpp), so these pairs
/// are the only ones that cost anything.
std::int64_t CountValidTaps(int out, int filter, int in, int pad, int stride, int dil)
{
    if(out <= 0 || filter <= 0 || in <= 0 || stride <= 0 || dil <= 0)
        return 0;
    std::int64_t pairs = 0;
    for(int t = 0; t < filter; ++t)
    {
        // stride * o must lie in [lo, hi].
        const std::int64_t lo = static_cast<std::int64_t>(pad) - static_cast<std::int64_t>(dil) * t;
        const std::int64_t hi = lo + in - 1;
        const std::int64_t o_lo = std::max<std::int64_t>(0, -FloorDiv(-lo, stride));
        const std::int64_t o_hi = std::min<std::int64_t>(out - 1, FloorDiv(hi, stride));
        if(o_hi >= o_lo)
            pairs += o_hi - o_lo + 1;
    }
    return pairs;
}

} // namespace

float NaiveTimeFloorMs(const Handle& handle, const ProblemDescription& problem)
{
    if(!env::value(MIOPEN_NAIVE_TIMEOUT))
        return 0.0f;
    using Interp = solver::ProblemInterpreter;
    // The naive kernels run one scalar thread per output element and never use matrix
    // instructions. This 10 percent ceiling is a measured heuristic, not a hardware guarantee; if
    // naive exceeds it, the estimate can be too high and skip a solver that would have completed.
    constexpr double NaiveMaxPeakFractionPct = 10.0;
    // fp32 FMA lanes per hardware CU per clock, counting RDNA dual issue.
    constexpr double FmaLanesPerCu = 128.0;

    // The naive kernels do one multiply-accumulate per valid (output position, tap) pair and
    // nothing for taps that read padding. The pairs along z, y and x are independent, so the
    // number of valid multiply-accumulates per (n, k, c in group) is the product of the three
    // per-dimension counts. It is the same for forward, backward data and backward weights.
    const double valid_taps =
        static_cast<double>(CountValidTaps(Interp::GetOutputDepthDo(problem),
                                           Interp::GetFilterDepthZ(problem),
                                           Interp::GetInputDepthDi(problem),
                                           Interp::GetInputLeftPadD(problem),
                                           Interp::GetAdjustedConvolutionStrideD(problem),
                                           Interp::GetAdjustedConvolutionDilationD(problem))) *
        static_cast<double>(CountValidTaps(Interp::GetOutputHeightHo(problem),
                                           Interp::GetFilterHeightY(problem),
                                           Interp::GetInputHeightHi(problem),
                                           Interp::GetInputLeftPadH(problem),
                                           Interp::GetAdjustedConvolutionStrideH(problem),
                                           Interp::GetAdjustedConvolutionDilationH(problem))) *
        static_cast<double>(CountValidTaps(Interp::GetOutputWidthWo(problem),
                                           Interp::GetFilterWidthX(problem),
                                           Interp::GetInputWidthWi(problem),
                                           Interp::GetInputLeftPadW(problem),
                                           Interp::GetAdjustedConvolutionStrideW(problem),
                                           Interp::GetAdjustedConvolutionDilationW(problem)));
    const double flops = 2.0 * static_cast<double>(Interp::GetBatchN(problem)) *
                         Interp::GetOutputChannelK(problem) * Interp::GetInputChannelC(problem) /
                         Interp::GetGroupCountG(problem) * valid_taps;

    double peak_flops = 0.0;
    try
    {
        peak_flops = static_cast<double>(handle.GetMaxHardwareComputeUnits()) * FmaLanesPerCu *
                     2.0 * static_cast<double>(handle.GetClockRateKhz()) * 1e3;
    }
    catch(const std::exception&)
    {
        return 0.0f;
    }
    if(!(flops > 0.0) || !(peak_flops > 0.0))
        return 0.0f;
    return static_cast<float>(flops / (peak_flops * NaiveMaxPeakFractionPct / 100.0) * 1e3);
}

bool IsEnoughWorkspace(std::string_view where,
                       const miopen::solver::Id& solver_id,
                       const std::size_t required_size,
                       const miopen::AnyInvokeParams* const invokeParams,
                       bool log_as_warning)
{
    if(invokeParams != nullptr && required_size > 0)
    {
        const auto provided_size = invokeParams->GetWorkspaceSize();
        const auto provided_ptr  = invokeParams->GetWorkspace();
        if(provided_ptr == nullptr || provided_size < required_size)
        {
            std::stringstream log;
            log << "[" << where << "] Solver <" << solver_id.ToString() << ">"
                << ", workspace required: " << required_size << ", provided ptr: " << provided_ptr
                << " size: " << provided_size;
            if(log_as_warning)
                MIOPEN_LOG_W(log.str());
            else
                MIOPEN_LOG_I2(log.str());
            return false;
        }
    }
    return true;
}

} // namespace conv
} // namespace miopen
