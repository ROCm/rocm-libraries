// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/convolution.hpp>

#include <miopen/conv_algo_name.hpp>
#include <miopen/conv/solver_finders.hpp>
#include <miopen/check_numerics.hpp>
#include <miopen/config.h>
#include <miopen/db.hpp>
#include <miopen/db_record.hpp>
#include <miopen/env.hpp>
#include <miopen/find_db.hpp>
#include <miopen/find_controls.hpp>
#include <miopen/float_equal.hpp>
#include <miopen/generic_search_controls.hpp>
#include <miopen/invoker.hpp>
#include <miopen/kernel.hpp>
#include <miopen/kernel_tuning_mode.hpp>
#include <miopen/solution.hpp>
#include <miopen/tensor.hpp>
#include <miopen/visit_float.hpp>
#include <miopen/datatype.hpp>
#include <miopen/any_solver.hpp>
#include <miopen/conv/tensors.hpp>
#include <miopen/problem.hpp>
#include <miopen/conv/compiled_in_parameters.hpp>
#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/conv/wrw_invoke_params.hpp>
#include <miopen/conv/heuristics/ai_heuristics.hpp>
#include <miopen/utility/transposing_solver.hpp>

#include <cassert>
#include <functional>
#include <optional>
#include <type_traits>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_IMMED_FALLBACK)
MIOPEN_DECLARE_ENV_VAR_STR(MIOPEN_DUMP_TENSOR_PATH)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK)
MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK)

namespace miopen {

struct SolutionTimeComparator
{
    bool operator()(const miopenConvSolution_t& lhs, const miopenConvSolution_t& rhs) const
    {
        // Negative values are very coarse estimations.
        // The more modulus, the "worse" (slower) is solution.
        if(lhs.time < 0 && rhs.time < 0)
            return !(lhs.time < rhs.time);
        // Positive values are always "better" than negative (coarse) estimations.
        if(lhs.time > 0 && rhs.time < 0)
            return true;
        if(lhs.time < 0 && rhs.time > 0)
            return false;
        // Both values are positive. The less is the better.
        return (lhs.time < rhs.time);
    }
};

namespace {

/// The solution a run uses: the perf-db configuration, else the default one; no tuning.
/// PrepareInvoker() builds the invoker from it and GetSolutions() sizes the workspace by it, so
/// both must resolve the configuration the same way.
solver::ConvSolution FindRunSolution(ExecutionContext ctx,
                                     const conv::ProblemDescription& problem,
                                     const solver::AnySolver& solver)
{
    ctx.do_search              = false;
    ctx.disable_search_enforce = true;
    auto db                    = MakeConvDbGetter(ctx);
    return solver.FindSolution(ctx, problem, db, {});
}

/// Whether the workspace a run needs must come from its resolved configuration: only a tunable
/// solver whose workspace depends on the configuration, and only with perf-db access (GWSS turns
/// it off and takes GetWorkspaceSize()). Every other solver needs exactly GetWorkspaceSize().
bool ResolvesRunConfig(const ExecutionContext& ctx, const solver::AnySolver& solver)
{
    return solver.MayNeedWorkspace() && solver.IsTunable() && solver.WorkspaceDependsOnConfig() &&
           !ctx.disable_perfdb_access;
}

template <class TDb>
std::vector<miopenConvSolution_t> GetSolutions(const ExecutionContext& ctx,
                                               const conv::ProblemDescription& problem,
                                               const size_t maxSolutionCount,
                                               const AnyInvokeParams* const invokeParams)
{
    auto algo_resolver = std::function<int(const std::string&)>{};

    switch(problem.GetDirection())
    {
    case conv::Direction::Forward: algo_resolver = &StringToConvolutionFwdAlgo; break;
    case conv::Direction::BackwardData: algo_resolver = &StringToConvolutionBwdDataAlgo; break;
    case conv::Direction::BackwardWeights:
        algo_resolver = &StringToConvolutionBwdWeightsAlgo;
        break;
    }

    FindDbRecord_t<TDb> fdb_record{ctx.GetStream(), problem};

    if(fdb_record.empty())
        return {};

    auto interim = std::vector<miopenConvSolution_t>{};
    interim.reserve(20); // Heuristic for speed.

    for(const auto& pair : fdb_record)
    {
        const auto algo = static_cast<miopenConvAlgorithm_t>(algo_resolver(pair.second.algorithm));
        if(conv::IsAlgorithmDisabled(algo, problem))
            continue;

        const auto solver_id = solver::Id{pair.first};

        // Wrong IDs can't be used to call IsApplicable(), so let's
        // ignore obsolete or invalid IDs read from find-db first.
        if(!solver_id.IsValid())
        {
            // Do not disturb users with warnings unless detailed log is enabled.
            MIOPEN_LOG_I("[Warning] incorrect solver_id: " << pair.first);
            continue;
        }

        interim.emplace_back(
            miopenConvSolution_t{pair.second.time, pair.second.workspace, solver_id.Value(), algo});
    }

    /// Non-zero InvokeParams means that this function is used in Find to optimize host-side
    /// performance (see Hybrid Find modes). Note that maxSolutionCount is usually 1 in this case.
    ///
    /// The size of the provided workspace in Hybrid Find modes is often smaller than necessary for
    /// Normal Find, because GWSS in these modes return size suitable only for the "best" solver
    /// \ref ffind_gwss_why_not_0. If we check IsEnoughWorkspace() for all solvers, then many false
    /// warnings may be produced. That is why we have to check IsEnoughWorkspace for the
    /// maxSolutionCount "best" solvers only.
    ///
    /// It is also highly desirable to avoid IsApplicable() checks for solutions that go beyond
    /// maxSolutionCount, i.e. those that are not needed anyway. This optimization is important, for
    /// example, to avoid applicability checks for MLIR solvers, since these may involve running the
    /// MIIR compiler, which is very slow.
    ///
    /// The workspace size recorded in find-db is not trusted: shipped find-dbs have been found
    /// with wrong values, and the record may come from another library version. The solver's own
    /// requirement is used instead:
    /// - IsEnoughWorkspace() checks the workspace of the configuration that would run. For a
    ///   tunable solver whose workspace depends on the configuration (WorkspaceDependsOnConfig()),
    ///   that is the perf-db (or default) configuration, resolved the same way as in
    ///   CompileSolution(). Checking the maximum over configurations instead would drop a solver
    ///   whose tuned configuration fits the buffer. Every other solver's GetWorkspaceSize() is
    ///   what its configuration needs, so no configuration is resolved for it.
    /// - The reported size is the same, except in Find (non-zero InvokeParams), which reports
    ///   the solver's GetWorkspaceSize(), i.e. the maximum over its configurations, like GWSS.
    /// - With perf-db access disabled (GWSS), the configuration is not resolved and
    ///   GetWorkspaceSize() is both checked and reported; GWSS returns that value.
    ///
    /// The loop below does all the above at once.
    std::sort(begin(interim), end(interim), SolutionTimeComparator{});
    auto out = std::vector<miopenConvSolution_t>{};
    out.reserve(maxSolutionCount);
    auto n_copied            = 0;
    const auto run_workspace = [&](const solver::AnySolver& solver) -> std::size_t {
        if(!solver.MayNeedWorkspace())
            return 0;
        if(ResolvesRunConfig(ctx, solver))
        {
            const auto solution = FindRunSolution(ctx, problem, solver);
            if(solution.Succeeded())
                return solution.workspace_sz;
        }
        return solver.GetWorkspaceSize(ctx, problem);
    };
    for(auto s : interim)
    {
        const auto solver_id = solver::Id{s.solution_id};
        const auto& solver   = solver_id.GetSolver();
        if(!solver.IsApplicable(ctx, problem))
            continue;
        const auto required = run_workspace(solver);
        if(!conv::IsEnoughWorkspace("GetSolutions", solver_id, required, invokeParams))
            continue;
        const auto reported = (invokeParams != nullptr && ResolvesRunConfig(ctx, solver))
                                  ? solver.GetWorkspaceSize(ctx, problem)
                                  : required;
        if(required != s.workspace_size)
            MIOPEN_LOG_I2(solver_id.ToString() << ": find-db workspace " << s.workspace_size
                                               << " differs from required " << required);
        s.workspace_size = reported;
        out.push_back(s);
        if(++n_copied >= maxSolutionCount)
            break;
    }

    for(const auto& s : out)
        MIOPEN_LOG_I2(solver::Id{s.solution_id}.ToString());

    return out;
}

std::vector<miopenConvSolution_t> GetSolutions(const ExecutionContext& ctx,
                                               const conv::ProblemDescription& problem,
                                               const size_t maxSolutionCount,
                                               const AnyInvokeParams* const invokeParams)
{
    return GetSolutions<FindDb>(ctx, problem, maxSolutionCount, invokeParams);
}

} // namespace

static inline void ValidateWorkspace(Data_t workSpace, const size_t workSpaceSize)
{

    [[maybe_unused]] bool x = (workSpace != nullptr);
    [[maybe_unused]] bool y = (workSpaceSize != 0);

    assert(((x && y) || (!x && !y)) && "workspace pointer and size don't match. Either both should "
                                       "be zero or both should be non-zero");

    /// \todo could add a check here that workSpace points to GPU memory
}

static Invoker PrepareInvoker(ExecutionContext ctx,
                              const conv::ProblemDescription& problem,
                              const NetworkConfig& config,
                              solver::Id solver_id)
{
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);

    const auto solver = solver_id.GetSolver();
    auto solution     = FindRunSolution(ctx, problem, solver);
    auto& handle      = ctx.GetStream();
    // NOLINTBEGIN (bugprone-unchecked-optional-access)
    auto invoker =
        handle.PrepareInvoker(solution.invoker_factory.value(), solution.construction_params);
    // NOLINTEND (bugprone-unchecked-optional-access)
    const auto algo = AlgorithmName{solver_id.GetAlgo(problem.GetDirection())};

    handle.RegisterInvoker(invoker, config, solver_id.ToString(), algo);
    return invoker;
}

Invoker LoadOrPrepareInvoker(const ExecutionContext& ctx,
                             const conv::ProblemDescription& problem,
                             solver::Id solver_id)
{
    const auto& handle = ctx.GetStream();
    const auto config  = problem.MakeNetworkConfig();
    auto invoker       = handle.GetInvoker(config, solver_id);
    if(invoker)
        return *invoker;
    return PrepareInvoker(ctx, problem, config, solver_id);
}

static Invoker
CompileSolution(solver::Id solver_id, ExecutionContext ctx, const conv::ProblemDescription& problem)
{
    if(!solver_id.IsValid())
        MIOPEN_THROW(miopenStatusBadParm, "solver_id = " + solver_id.ToString());

    ctx.disable_search_enforce = true;
    return LoadOrPrepareInvoker(ctx, problem, solver_id);
}

/// Keep only the best within algorithm, remove all others.
static void ShrinkToFind10Results(std::vector<Solution>& found)
{
    std::sort(std::begin(found), std::end(found), [](auto&& l, auto&& r) {
        return l.GetTime() < r.GetTime();
    });

    std::vector<Solution> out;
    for(const auto& f : found)
    {
        // If an algo already resides in out, then skip solver.
        auto algo_eq = [&](auto&& o) { return o.GetSolver().GetAlgo() == f.GetSolver().GetAlgo(); };
        if(std::find_if(std::begin(out), std::end(out), algo_eq) != std::end(out))
            continue;
        out.emplace_back(f);
    }
    found = std::move(out);
}

/// Restores invokers for find-db solutions loaded in a fresh process/handle.
/// Only the best solution of every algorithm is prepared and registered as the
/// find 1.0 result, mirroring what FindConvolution() returns after
/// ShrinkToFind10Results(). Kernels are taken from the kernel cache and tuning
/// parameters from perf-db, so no benchmarking happens here. Returns false if
/// any of the solutions cannot be restored, so the caller can fall back to a
/// regular search.
static bool RebuildInvokersFromFindDb(ExecutionContext ctx,
                                      const conv::ProblemDescription& problem,
                                      std::vector<Solution> cached)
{
    problem.SetupFloats(ctx);
    problem.SetupComputeType(ctx);
    ShrinkToFind10Results(cached);

    const auto config = problem.MakeNetworkConfig();
    auto& handle      = ctx.GetStream();

    try
    {
        for(const auto& sol : cached)
        {
            const auto& id = sol.GetSolver();
            if(!id.IsValid())
            {
                MIOPEN_LOG_I2("Find-db: invalid solver id in cached record");
                return false;
            }

            const auto algo = AlgorithmName{id.GetAlgo(problem.GetDirection())};

            if(const auto invoker = handle.GetInvoker(config, id))
            {
                handle.RegisterInvoker(*invoker, config, id.ToString(), algo);
                continue;
            }

            if(!id.GetSolver().IsApplicable(ctx, problem))
            {
                MIOPEN_LOG_I2("Find-db: cached solver " << id.ToString()
                                                        << " is not applicable anymore");
                return false;
            }

            PrepareInvoker(ctx, problem, config, id);
        }
    }
    catch(const std::exception& ex)
    {
        MIOPEN_LOG_W("Find-db: failed to rebuild invokers from cached record: " << ex.what());
        return false;
    }

    return true;
}

MIOPEN_INTERNALS_EXPORT
std::vector<solver::ConvSolution>
GetConvSolutions(const ExecutionContext& ctx,
                 const conv::ProblemDescription& problem,
                 const std::vector<miopenConvSolution_t> solutions)
{
    std::vector<solver::ConvSolution> conv_sols;

    auto db = MakeConvDbGetter(ctx);
    for(const auto& sol : solutions)
    {
        const auto id      = solver::Id{sol.solution_id};
        const auto& solver = id.GetSolver();

        solver::ConvSolution conv_sol =
            solver.FindSolution(ctx, problem, db, {}); // auto tune is not expected here

        conv_sols.emplace_back(std::move(conv_sol));
    }
    return conv_sols;
}

MIOPEN_INTERNALS_EXPORT
std::vector<Solution> EvaluateConvSolutions(const ExecutionContext& ctx,
                                            const conv::ProblemDescription& problem,
                                            const AnyInvokeParams& invoke_ctx,
                                            const std::vector<solver::ConvSolution> solutions,
                                            bool model_result = false)
{
    // Set verification phase for kernel logging
    ScopedKernelPhase phase_scope(KernelPhase::SolverTuning);

    std::vector<Solution> eval_sols;

    // test timing of solver reported by system db
    const auto& handle = ctx.GetStream();
    AutoEnableProfiling enableProfiling{handle};
    FindCoreResult core_result;
    core_result.is_optimal = true;

    // reverse solutions so that EvaluateInvokers registers the fastest solution last
    auto sol_itr = solutions.rbegin();
    auto sol_end = solutions.rend();
    if(!model_result)
        sol_itr = solutions.rend() - 1;

    for(auto conv_sol = sol_itr; conv_sol != sol_end; ++conv_sol)
    {
        const auto id      = solver::Id{conv_sol->solver_id};
        const auto& solver = id.GetSolver();

        // Log the solver being benchmarked during tuning/Find phase
        CompileSolution(id, ctx, problem);

        if(IsLoggingKernel())
        {
            std::string solution_name = id.ToString();
            LogSolutionName(solution_name, id.Value(), conv_sol->workspace_sz);
        }

        std::vector<solver::ConvSolution> conv_sols;
        conv_sols.emplace_back(*conv_sol);

        AlgorithmName algo{
            ConvolutionAlgoToDirectionalString(id.GetAlgo(), problem.GetDirection())};
        bool ocl_non_naive_succeeded   = false;
        std::vector<Solution> eval_sol = EvaluateInvokers(handle,
                                                          conv_sols,
                                                          algo,
                                                          problem.MakeNetworkConfig(),
                                                          invoke_ctx,
                                                          core_result,
                                                          false,
                                                          ocl_non_naive_succeeded);

        if(!eval_sol.empty())
            eval_sols.emplace_back(eval_sol.front());
    }
    if(model_result)
        std::reverse(eval_sols.begin(), eval_sols.end());

    auto eval_slv_check_1 = solver::Id{solutions[0].solver_id};
    assert(eval_sols[0].GetSolver() == eval_slv_check_1);

    return eval_sols;
}

MIOPEN_INTERNALS_EXPORT
bool HasGoodSolution(const std::vector<miopenConvSolution_t> solutions,
                     const std::vector<Solution> eval_sols,
                     const bool model_result)
{
    bool good_entry         = false;
    const float eval_time_1 = eval_sols[0].GetTime();
    if(model_result)
    {
        // heuristic model was used (no timing data), check vs 2nd place
        assert(eval_sols.size() >= 2);
        const float eval_time_2 = eval_sols[1].GetTime();
        good_entry              = eval_time_1 < eval_time_2;
        MIOPEN_LOG_I2("TrustVerify: from model "
                      << eval_sols[0].GetSolver().ToString() << "(" << eval_time_1 << ") < "
                      << eval_sols[1].GetSolver().ToString() << "(" << eval_time_2 << ")  ?");
    }
    else
    {
        // test evaluated vs recorded time
        float VERIFY_TOLERANCE = 1.0 + env::value(MIOPEN_VERIFY_TOLERANCE_PCT) / 100.0f;
        const float rel_perf   = eval_time_1 / solutions[0].time;
        good_entry             = rel_perf < VERIFY_TOLERANCE;
        MIOPEN_LOG_I2("TrustVerify: evaluated(" << eval_time_1 << ") / recorded("
                                                << solutions[0].time << ") = " << rel_perf << " < "
                                                << VERIFY_TOLERANCE << " ?");
    }

    return good_entry;
}

std::vector<Solution> VerifiedFDBSolution(const ExecutionContext& ctx,
                                          const conv::ProblemDescription& problem,
                                          const AnyInvokeParams& invoke_ctx,
                                          bool force_attach_binary,
                                          const std::vector<miopenConvSolution_t> solutions,
                                          const bool model_result)
{
    const auto& conv     = problem.GetConv();
    const auto& findMode = conv.findMode;
    auto results         = UserFindDbRecord::TryLoad(
        ctx.GetStream(),
        problem,
        [&]() {
            auto ctx_copy                       = ctx;
            ctx_copy.use_dynamic_solutions_only = findMode.IsDynamicHybrid(ctx);
            const auto params =
                conv::ConvFindParameters{conv.IsWinograd3x3SupportedAndFast(ctx_copy, problem)};

            auto conv_sols = GetConvSolutions(ctx, problem, solutions);
            auto eval_sols =
                EvaluateConvSolutions(ctx, problem, invoke_ctx, conv_sols, model_result);
            bool good_entry = HasGoodSolution(solutions, eval_sols, model_result);

            if(good_entry)
            {
                // system db result is good
                // add to user fdb so this check is skipped next time
                MIOPEN_LOG_I2("TrustVerify: Add system db entry to user db");
                auto fallback          = FallbackPath();
                auto core_result       = FindCoreResult();
                core_result.is_optimal = true;
                auto copy_sols         = conv.GetSolutions(ctx, problem, 4, &fallback, &invoke_ctx);
                for(const auto& s : copy_sols)
                {
                    // Find reports the maximum workspace over configurations; the user find-db
                    // stores the workspace of the configuration that runs, as Normal Find does.
                    const auto id       = solver::Id{s.solution_id};
                    const auto& solver  = id.GetSolver();
                    auto workspace_size = s.workspace_size;
                    if(ResolvesRunConfig(ctx, solver))
                    {
                        const auto run = FindRunSolution(ctx, problem, solver);
                        if(run.Succeeded())
                            workspace_size = run.workspace_sz;
                    }
                    core_result.solutions.emplace_back(Solution{id, s.time, workspace_size});
                }
                return core_result;
            }
            else
            {
                // entry considered bad, trigger tuning
                MIOPEN_LOG_I2("TrustVerify: Regenerate entry for user db");
                ctx_copy.do_search = true;
                ctx_copy.db_update = true;

                auto record = DbRecord(DbKinds::FindDb, problem);
                if(env::enabled(MIOPEN_WARN_SEARCH))
                    MIOPEN_LOG_W("Find Start: " << record.GetKey() << ", findMode: " << findMode);
                else
                    MIOPEN_LOG_I("Find Start: " << record.GetKey() << ", findMode: " << findMode);

                auto ret = FindCore(invoke_ctx,
                                    ctx_copy,
                                    problem,
                                    params,
                                    conv::GetConvSolverFinders(),
                                    std::nullopt,
                                    force_attach_binary);

                if(env::enabled(MIOPEN_WARN_SEARCH))
                    MIOPEN_LOG_W("Find Ended: " << record.GetKey());
                else
                    MIOPEN_LOG_I("Find Ended: " << record.GetKey());

                ctx.generic_search_worst_time = ctx_copy.generic_search_worst_time;
                ctx.generic_search_best_time  = ctx_copy.generic_search_best_time;

                return ret;
            }
        },
        /*path_suffix=*/"",
        &invoke_ctx);

    return results;
}

std::vector<Solution> FindConvolution(const ExecutionContext& ctx,
                                      const conv::ProblemDescription& problem,
                                      const AnyInvokeParams& invoke_ctx,
                                      int requestAlgoCount,
                                      bool force_attach_binary)
{
    auto results         = std::vector<Solution>{};
    auto sol             = std::optional<miopenConvSolution_t>{};
    const auto& conv     = problem.GetConv();
    const auto& findMode = conv.findMode;
    auto fallback        = FallbackPath();
    std::vector<miopenConvSolution_t> sols;
    std::vector<miopenConvSolution_t> ufdb_sols;

    if(findMode.IsFast(ctx) || findMode.IsHybrid(ctx))
    {
        if(findMode.IsTrustVerify(ctx))
        {
            ufdb_sols = miopen::GetSolutions<UserFindDb>(ctx, problem, 1, &invoke_ctx);
            if(!ufdb_sols.empty())
                sols = ufdb_sols;
            else
                sols = conv.GetSolutions(ctx, problem, 2, &fallback, &invoke_ctx);
        }
        else
            sols = conv.GetSolutions(ctx, problem, 1, &fallback, &invoke_ctx);

        // override the normal find with immed mode with env var
        if(!sols.empty() && (!(findMode.IsHybrid(ctx) && fallback != FallbackPath::None) ||
                             (findMode.IsTrustVerify(ctx) && fallback == FallbackPath::AI) ||
                             env::enabled(MIOPEN_DEBUG_FORCE_IMMED_MODE_FALLBACK)))
            sol = sols.front();
        // In Hybrid Find mode, we use Normal Find instead of Immediate fallback kernels.
    }

    if(sol.has_value())
    {
        if(findMode.IsTrustVerify(ctx))
        {
            if(ufdb_sols.empty())
            {
                // solution is from system db, verify on current machine
                MIOPEN_LOG_I2("TrustVerify: No user db entry");
                results = VerifiedFDBSolution(ctx,
                                              problem,
                                              invoke_ctx,
                                              force_attach_binary,
                                              sols,
                                              fallback == FallbackPath::AI);
            }
            else
            {
                MIOPEN_LOG_I2("TrustVerify: Found user db entry");
            }
        }

        if(results.empty())
        {
            /// It is possible to measure actual execution time and return it to the caller.
            /// \todo Consider if we need (and want to spend time) for this.
            const auto id = solver::Id{sol->solution_id};
            CompileSolution(id, ctx, problem);
            // GetSolutions() and the fallback already report GetWorkspaceSize() in Find.
            results.push_back({id, sol->time, sol->workspace_size});
        }
    }
    else
    {
        results = UserFindDbRecord::TryLoad(
            ctx.GetStream(),
            problem,
            [&]() {
                auto ctx_copy                       = ctx;
                ctx_copy.use_dynamic_solutions_only = findMode.IsDynamicHybrid(ctx);
                const auto params =
                    conv::ConvFindParameters{conv.IsWinograd3x3SupportedAndFast(ctx_copy, problem)};

                if(findMode.IsTrustVerify(ctx))
                {
                    MIOPEN_LOG_I2("TrustVerify: Generate entry for user db");
                    ctx_copy.do_search = true;
                    ctx_copy.db_update = true;
                }

                auto record = DbRecord(DbKinds::FindDb, problem);
                if(env::enabled(MIOPEN_WARN_SEARCH))
                    MIOPEN_LOG_W("Find Start: " << record.GetKey() << ", findMode: " << findMode);
                else
                    MIOPEN_LOG_I("Find Start: " << record.GetKey() << ", findMode: " << findMode);

                auto ret = FindCore(invoke_ctx,
                                    ctx_copy,
                                    problem,
                                    params,
                                    conv::GetConvSolverFinders(),
                                    std::nullopt,
                                    force_attach_binary);

                if(env::enabled(MIOPEN_WARN_SEARCH))
                    MIOPEN_LOG_W("Find Ended: " << record.GetKey());
                else
                    MIOPEN_LOG_I("Find Ended: " << record.GetKey());

                ctx.generic_search_worst_time = ctx_copy.generic_search_worst_time;
                ctx.generic_search_best_time  = ctx_copy.generic_search_best_time;

                return ret;
            },
            /*path_suffix=*/"",
            &invoke_ctx,
            [&](const std::vector<Solution>& cached) {
                return RebuildInvokersFromFindDb(ctx, problem, cached);
            });
    }

    if(env::enabled(MIOPEN_DEBUG_COMPILE_ONLY))
    {
        MIOPEN_THROW(
            miopenStatusGpuOperationsSkipped,
            "MIOPEN_DEBUG_COMPILE_ONLY is enabled, escaping forward convolution. Search skipped.");
    }

    ShrinkToFind10Results(results);
    results.resize(std::min<std::size_t>(results.size(), requestAlgoCount));

    for(const auto& entry : results)
        MIOPEN_LOG_I(entry.GetSolver().GetAlgo(problem.GetDirection())
                     << "\t" << entry.GetTime() << "\t" << entry.GetWorkspaceSize());

    return results;
}

template <class FieldType>
static inline void FillFindReturnParameters(const std::vector<Solution>& results,
                                            FieldType miopenConvAlgoPerf_t::*field,
                                            const char* log_start,
                                            int* const returned_algo_count,
                                            miopenConvAlgoPerf_t* perf_results)
{
    *returned_algo_count = static_cast<int>(results.size());

    for(int i = 0; i < *returned_algo_count; i++)
    {
        perf_results[i].*field = static_cast<FieldType>(results[i].GetSolver().GetAlgo());
        perf_results[i].time   = results[i].GetTime();
        perf_results[i].memory = results[i].GetWorkspaceSize();
    }

    MIOPEN_LOG_I(log_start << " Chosen Algorithm: " << results[0].GetSolver().ToString() << " , "
                           << results[0].GetWorkspaceSize() << ", " << results[0].GetTime());
}

void ConvolutionDescriptor::FindConvFwdAlgorithm(const Handle& handle,
                                                 const TensorDescriptor& xDesc,
                                                 ConstData_t x,
                                                 const TensorDescriptor& wDesc,
                                                 ConstData_t w,
                                                 const TensorDescriptor& yDesc,
                                                 Data_t y,
                                                 const int requestAlgoCount,
                                                 int* const returnedAlgoCount,
                                                 miopenConvAlgoPerf_t* perfResults,
                                                 Data_t workSpace,
                                                 size_t workSpaceSize,
                                                 bool exhaustiveSearch) const
{
    MIOPEN_LOG_I("requestAlgoCount = " << requestAlgoCount << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    if(x == nullptr || w == nullptr || y == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "Buffers cannot be NULL");
    if(returnedAlgoCount == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "returnedAlgoCount cannot be nullptr");
    if(perfResults == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "perfResults cannot be nullptr");
    if(requestAlgoCount < 1)
        MIOPEN_THROW(miopenStatusBadParm, "requestAlgoCount cannot be < 1");

    *returnedAlgoCount = 0;

    const auto problem =
        conv::ProblemDescription(xDesc, wDesc, yDesc, *this, conv::Direction::Forward);
    const auto ctx = [&] {
        auto tmp = ExecutionContext{&handle};
        problem.SetupFloats(tmp);
        problem.SetupComputeType(tmp);
        tmp.do_search = exhaustiveSearch;
        return tmp;
    }();

    const auto invoke_ctx = conv::DataInvokeParams{
        {xDesc, x, wDesc, w, yDesc, y}, workSpace, workSpaceSize, attribute.gfx90aFp16alt.GetFwd()};

    const auto results = FindConvolution(ctx, problem, invoke_ctx, requestAlgoCount, false);

    if(results.empty())
    {
        // Changes to this message lead to failures in test_conv_for_implicit_gemm
        // To fix them check the test
        // Two similar messages are in other convolution find methods
        MIOPEN_THROW("No suitable algorithm was found to execute the required convolution");
    }

    FillFindReturnParameters(
        results, &miopenConvAlgoPerf_t::fwd_algo, "FW", returnedAlgoCount, perfResults);
}

namespace {

// Currently 2D case only support default (alpha = 1.0 and beta = 0.0)
void ValidateAlphaBeta(const conv::ProblemDescription& problem)
{
    if(problem.Is2d() && problem.GetAlphaBetaCase() != DEFAULT)
    {
        MIOPEN_THROW(miopenStatusNotImplemented,
                     "Only alpha=1 and beta=0 is supported for 2D cases.");
    }
}

} // namespace

void DumpTensorToFileFromDevice(const miopen::Handle& handle,
                                const miopen::TensorDescriptor& tDesc,
                                ConstData_t dData,
                                const fs::path& filename)
{
    if(dData == nullptr)
    {
        MIOPEN_LOG_E("Dereferencing nullptr when trying to dump tensor from gpu");
        return;
    }

    fs::path path = filename.has_parent_path() ? filename : fs::current_path() / filename;

    if(!fs::is_directory(path.parent_path()))
    {
        MIOPEN_LOG_E("Directory does not exists : " << path);
        return;
    }

    std::ofstream file_stream{path, std::ios::binary};

    if(!file_stream.is_open())
    {
        MIOPEN_LOG_E("Cannot write to file : " << path);
        return;
    }

    // read tensor data from gpu
    size_t num_bytes = tDesc.GetNumBytes();
    MIOPEN_LOG_I2("Start bringing tensor from device to host");
    std::vector<char> hdata(num_bytes);
    handle.ReadTo(hdata.data(), dData, num_bytes);
    MIOPEN_LOG_I2("Done bringing tensor from device to host");
    // write tensor data to file
    file_stream.write(hdata.data(), num_bytes);
    file_stream.close();
    MIOPEN_LOG_I("Dumping tensor to file : " << path);
}

static void ConvForwardCheckNumerics(const Handle& handle,
                                     const ConvFwdTensors& tensors,
                                     std::function<void()>&& worker)
{
    if(!miopen::CheckNumericsEnabled())
    {
        worker();
        return;
    }

    bool flag = false;

    flag |= miopen::checkNumericsInput(handle, tensors.xDesc, tensors.x);
    flag |= miopen::checkNumericsInput(handle, tensors.wDesc, tensors.w);

    worker();

    flag |= miopen::checkNumericsOutput(handle, tensors.yDesc, tensors.y);

    const auto& file_name = env::value(MIOPEN_DUMP_TENSOR_PATH);
    if(flag && !file_name.empty())
    {
        DumpTensorToFileFromDevice(handle, tensors.xDesc, tensors.x, file_name + "_x.bin");
        DumpTensorToFileFromDevice(handle, tensors.wDesc, tensors.w, file_name + "_w.bin");
        DumpTensorToFileFromDevice(handle, tensors.yDesc, tensors.y, file_name + "_y.bin");
    }
}

void ConvolutionDescriptor::ValidateTensors(const ConvTensors& tensors) const
{

    // Group stride in current TensorDescriptor is implicit. When invoking kernels,
    // we need to add the group dimension G and compute its stride. We want the stride
    // left of C to be a multiple of group count G. e.g. for NCHW, the stride for N
    // should be a multiple of G so that we can compute the strides for NGCHW
    auto bad_group_stride = [this](const TensorDescriptor& td) {
        auto l             = td.GetLayoutEnum();
        int g_stride_index = -1;
        if(l == miopenTensorNCHW || l == miopenTensorNCDHW)
        {
            g_stride_index = 0; // stride index for N;
        }
        else if(l == miopenTensorNHWC || l == miopenTensorNDHWC)
        {
            // stride index for W. Normally this would be 2nd-last stride but we store
            // strides in NCHW order for some weird reason.
            g_stride_index = td.GetStrides().size() - 1;
        }
        else
        {
            MIOPEN_THROW(miopenStatusInternalError, "Layout not supported for grouped convolution");
        }

        if(g_stride_index != -1)
        {
            return (td.GetStrides()[g_stride_index] % this->group_count) != 0;
        }

        return false;
    };

    // invalid_buffers
    if(tensors.x == nullptr || tensors.w == nullptr || tensors.y == nullptr)
    {
        MIOPEN_THROW(miopenStatusBadParm, "One of the convolution tensors is null");
    }

    // x_tensor_invalid =
    if(tensors.xDesc.GetNumDims() < 3)
    {
        MIOPEN_THROW(miopenStatusBadParm, "input tensor's number of dimensions is wrong");
    }

    // tensor_sizes_not_matched =
    if(tensors.xDesc.GetNumDims() != tensors.yDesc.GetNumDims() ||
       tensors.xDesc.GetNumDims() != tensors.wDesc.GetNumDims())
    {
        MIOPEN_THROW(miopenStatusBadParm,
                     "number of dimensions mismatch between input, output and weights tensors");
    }

    // trivial_tensor_types_not_matched =
    if(tensors.xDesc.GetType() != tensors.yDesc.GetType() && tensors.xDesc.GetType() != miopenInt8)
    {
        MIOPEN_THROW(miopenStatusBadParm, "input/output tensor data types do not match");
    }

    // check for bad_group_stride. This applies for input and output only. There
    // is no check for weight tensor currently.
    // no need to check for group_count == 1

    if((this->group_count > 1) && bad_group_stride(tensors.xDesc))
    {
        MIOPEN_THROW(
            miopenStatusBadParm,
            "Invalid input tensor strides. Channel stride must be a multiple of group count");
    }
    if((this->group_count > 1) && bad_group_stride(tensors.yDesc))
    {
        MIOPEN_THROW(
            miopenStatusBadParm,
            "Invalid output tensor strides. Channel stride must be a multiple of group count");
    }

    // if(xDesc.GetLengths()[1] != wDesc.GetLengths()[1]) {
    //    MIOPEN_THROW(miopenStatusBadParm);
    //}
}

miopenDataType_t GetScalarDataType(const TensorDescriptor& xDesc)
{
    if(xDesc.GetType() == miopenDataType_t::miopenDouble)
    {
        return miopenDataType_t::miopenDouble;
    }
    else
    {
        return miopenDataType_t::miopenFloat;
    }
}

void ConvolutionDescriptor::ConvolutionForward(const Handle& handle,
                                               const void* alpha,
                                               const TensorDescriptor& xDesc,
                                               ConstData_t x,
                                               const TensorDescriptor& wDesc,
                                               ConstData_t w,
                                               miopenConvFwdAlgorithm_t algo,
                                               const void* beta,
                                               const TensorDescriptor& yDesc,
                                               Data_t y,
                                               Data_t workSpace,
                                               size_t workSpaceSize) const
{
    MIOPEN_LOG_I("algo = " << algo << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);

    const auto tensors = ConvFwdTensors{xDesc, x, wDesc, w, yDesc, y};
    ValidateTensors(tensors);
    Scalar alpha_val(alpha, GetScalarDataType(yDesc));
    Scalar beta_val(beta, GetScalarDataType(yDesc));
    const auto problem = conv::ProblemDescription{
        xDesc, wDesc, yDesc, *this, conv::Direction::Forward, 0, alpha_val, beta_val};
    ValidateAlphaBeta(problem);
    auto ctx = ExecutionContext{&handle};
    problem.SetupComputeType(ctx);

    ConvForwardCheckNumerics(handle, tensors, [&]() {
        Problem::ValidateGroupCount(xDesc, wDesc, *this);

        const auto algorithm_name = AlgorithmName{ConvolutionAlgoToDirectionalString(
            static_cast<miopenConvAlgorithm_t>(algo), conv::Direction::Forward)};
        const auto network_config = problem.MakeNetworkConfig();
        const auto& invoker       = handle.GetInvoker(network_config, {}, algorithm_name);

        if(invoker)
        {
            const auto& invoke_ctx = conv::DataInvokeParams{tensors,
                                                            workSpace,
                                                            workSpaceSize,
                                                            this->attribute.gfx90aFp16alt.GetFwd(),
                                                            alpha_val,
                                                            beta_val};
            (*invoker)(handle, invoke_ctx);
            return;
        }

        MIOPEN_THROW("No invoker was registered for convolution forward. Was find executed?");
    });
}

static std::size_t GetSolutionCount(const Handle& handle, const conv::ProblemDescription& problem)
{
    const FindDbRecord fdb_record{handle, problem};
    if(fdb_record.empty())
        return 0;
    return std::distance(fdb_record.begin(), fdb_record.end());
}

static const char immFallbackFailed[] =
    "Requested convolution is not supported or Immediate mode Fallback unsuccessful.";

std::size_t
ConvolutionDescriptor::GetSolutionCountFallback(const ExecutionContext& ctx,
                                                const conv::ProblemDescription& problem) const
{
    const auto maxSolutionCount = solver::GetSolversByPrimitive(solver::Primitive::Convolution)
                                      .size(); // Simple and guarantees to provide enough space.
    const auto n = GetSolutionsFallback(ctx, problem, maxSolutionCount).size();
    if(n > 0)
        return n;
    MIOPEN_LOG_I(immFallbackFailed);
    /// When count=0 the reason could be:
    /// * (1) Convolution is not implemented in the library at all, so Find() would fail as
    ///   well. This is case when rc = miopenStatusNotImplemented is correct.
    /// * (2) Variant of the above: Convolution is implemented, but implementation is disabled,
    ///   for example, rocBLAS is not installed or some convolutions are disabled by the
    ///   environment setting.
    /// * (3) There is none relevant record in the find-db and fallback path was unable to
    ///   choose suitable solution.
    ///
    /// We can't distinguish these three cases.
    /// Let's do like Find() does:
    MIOPEN_THROW(miopenStatusNotImplemented, immFallbackFailed);
}

std::size_t ConvolutionDescriptor::GetSolutionCount(const ExecutionContext& ctx,
                                                    const conv::ProblemDescription& problem) const
{
    MIOPEN_LOG_I("");
    const auto n = miopen::GetSolutionCount(ctx.GetStream(), problem);
    if(n > 0)
        return n;
    return GetSolutionCountFallback(ctx, problem);
}

namespace {

std::ostream& operator<<(std::ostream& os, const miopenConvSolution_t& s)
{
    return os << "id: " << s.solution_id                              //
              << ", algo: " << s.algorithm                            //
              << ", time: " << s.time << ", ws: " << s.workspace_size //
              << ", name: " << miopen::solver::Id(s.solution_id).ToString();
}

} // namespace

std::vector<miopenConvSolution_t>
ConvolutionDescriptor::GetSolutionsFallback(const ExecutionContext& ctx,
                                            const conv::ProblemDescription& problem,
                                            const size_t maxSolutionCount,
                                            FallbackPath* fallbackPathTaken,
                                            const AnyInvokeParams* const invokeParams) const
{
    if(env::disabled(MIOPEN_DEBUG_CONV_IMMED_FALLBACK))
    {
        MIOPEN_LOG_I("Disabled via environment");
        return {};
    }

    const auto& xDesc =
        (problem.GetDirection() == conv::Direction::Forward) ? problem.GetIn() : problem.GetOut();
    const auto& weightsDesc = problem.GetWeights();
    // This check is needed on fallback path only.
    // On regular path (find-db hit) this was checked during Find().
    Problem::ValidateGroupCount(xDesc, weightsDesc, *this);

    auto interim = std::vector<miopenConvSolution_t>{};
    interim.reserve(maxSolutionCount); // For speed. In most cases we have less entries than asked.

    // TunaNet Fallback
#if MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK
    if(!env::disabled(MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK))
    {
        if(fallbackPathTaken != nullptr)
            *fallbackPathTaken = FallbackPath::AI;
        // NOTE: `arch` is a function-local static, initialized ONCE on the first
        // call and reused for the process lifetime. On a multi-GPU / multi-arch
        // host this can feed a stale arch to the predictor (e.g. the first conv
        // ran on gfx1100, so a later gfx1201 conv is still predicted as gfx1100).
        // Log both so a divergence between the cached arch and the live device is
        // visible; a mismatch here is a prime suspect for per-SKU inconsistency.
        const static std::string arch = ctx.GetStream().GetDeviceName();
        const std::string live_arch   = ctx.GetStream().GetDeviceName();
        if(arch != live_arch)
            MIOPEN_LOG_I2("AI fallback: STALE cached arch \"" << arch << "\" != live device \""
                                                              << live_arch
                                                              << "\" (static-init aliasing)");
        else
            MIOPEN_LOG_I2("AI fallback: predicting for arch \"" << arch << "\"");
        std::vector<uint64_t> solvers;
        try
        {
            solvers = ai::immed_mode::PredictSolver(problem, ctx, arch);
        }
        catch(const miopen::Exception& ex)
        {
            MIOPEN_LOG_I2("[Warning] Caught exception: (" << ex.what()
                                                          << "), passing empty solver vector");
        }

        if(!solvers.empty())
        {
            MIOPEN_LOG_I2("Using AI Fallback (" << solvers.size() << " ranked candidates)");
            const auto ai_time = [](const int& idx) {
                return 10.0f * static_cast<float>(idx); // Assume idx == 1 (best solver) is 10 ms.
            };
            int idx                  = 1;
            std::size_t inapplicable = 0;
            for(const auto kinder : solvers)
            {
                const auto solver_id = solver::Id{kinder};
                const auto sol       = solver_id.GetSolver();
                const auto algo      = solver_id.GetAlgo();
                if(conv::IsAlgorithmDisabled(algo, problem))
                    continue;
                if(!sol.IsDynamic())
                    continue; // branch should never be taken
                if(!sol.IsApplicable(ctx, problem))
                {
                    ++inapplicable;
                    continue;
                }
                const auto ws = sol.GetWorkspaceSize(ctx, problem);
                interim.emplace_back(
                    miopenConvSolution_t{ai_time(idx), ws, solver_id.Value(), algo});
                ++idx;
            }
            // If every ranked candidate was inapplicable, interim stays empty and
            // the code below drops to WTI -- i.e. the AI picker "fired" but had no
            // usable pick for this shape. Surfacing the count distinguishes that
            // from the picker never running.
            MIOPEN_LOG_I2("AI Fallback: " << (idx - 1) << " applicable, " << inapplicable
                                          << " inapplicable of " << solvers.size() << " ranked");
        }
        else
        {
            MIOPEN_LOG_I2("AI Fallback produced no solvers; dropping to WTI");
        }
    }
    else
    {
        MIOPEN_LOG_I2("AI immediate-mode fallback disabled via "
                      "MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK; using WTI");
    }
#endif // MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK

    // WTI Fallback
    // if TunaNet is not enabled or produces no applicable solvers then fallback to WTI
    if(interim.empty())
    {
        if(fallbackPathTaken != nullptr)
            *fallbackPathTaken = FallbackPath::WTI;

        MIOPEN_LOG_I2("Using WTI Fallback");
        const auto wti2time = [](const float& wti) {
            assert(wti != 0.0f);
            if(wti <= 0.0f) // Return negative values as is, avoid DIV/0.
                return wti;
            return 10.0f / wti; // Assume WTI == 1.0 (100%) is 10 ms.
        };

        for(const auto& solver_id : solver::GetSolversByPrimitive(solver::Primitive::Convolution))
        {
            // solver_id is always valid here, because taken from registry.
            // Validity check is not required.
            const auto algo = solver_id.GetAlgo();
            if(conv::IsAlgorithmDisabled(algo, problem)) // Algos can be disabled globally.
                continue;
            const auto& s = solver_id.GetSolver();
            // Let's allow non-dynamic later, if necessary.
            if(s.IsEmpty() || !s.IsDynamic() || !s.IsApplicable(ctx, problem))
                continue;
            const auto ws = s.GetWorkspaceSize(ctx, problem);

            const auto wti = s.GetWti(ctx, problem);
            MIOPEN_LOG_I2(solver_id.ToString() << " Estimated WTI = " << wti);
            if(wti < 0.0f) // Skip unknown WTIs.
                continue;
            interim.emplace_back(miopenConvSolution_t{wti2time(wti), ws, solver_id.Value(), algo});
        }
    }
    MIOPEN_LOG_I2("maxSolutionCount = " << maxSolutionCount << ", available = " << interim.size());
    for(const auto& s : interim)
        MIOPEN_LOG_I2(s);

    /// Similar to GetSolutions() above: when InvokeParams is provided (immediate mode),
    /// the workspace size is often limited to what the "best" solver needs. To avoid
    /// false warnings, we check IsEnoughWorkspace only for the top maxSolutionCount
    /// solutions after sorting by estimated performance. Unlike GetSolutions(), this path checks
    /// and reports GetWorkspaceSize(), the maximum over configurations, which is never too small
    /// for the configuration that runs.
    std::sort(begin(interim), end(interim), SolutionTimeComparator{});

    auto out = std::vector<miopenConvSolution_t>{};
    out.reserve(maxSolutionCount);
    auto n_copied = 0;
    for(const auto& s : interim)
    {
        const auto solver_id = solver::Id{s.solution_id};
        if(!conv::IsEnoughWorkspace(
               "GetSolutionsFallback", solver_id, s.workspace_size, invokeParams, false))
            continue;
        out.push_back(s);
        if(++n_copied >= maxSolutionCount)
            break;
    }

    return out;
}

/// \todo Extend miopenConvSolution_t with an attribute indicating
/// how the solution was obtained (benchmarked on the current system,
/// taken from the System find-db, heuristically estimated, produced by
/// MLP classifier...) and then remove the fallbackPathTaken out param.
std::vector<miopenConvSolution_t>
ConvolutionDescriptor::GetSolutions(const ExecutionContext& ctx,
                                    const conv::ProblemDescription& problem,
                                    size_t maxSolutionCount,
                                    FallbackPath* fallbackPathTaken,
                                    const AnyInvokeParams* const invokeParams) const
{
    MIOPEN_LOG_I("");
    auto solutions = miopen::GetSolutions(ctx, problem, maxSolutionCount, invokeParams);

    if(!solutions.empty())
    {
        if(fallbackPathTaken != nullptr)
            *fallbackPathTaken = FallbackPath::None;
    }
    else
    {
        solutions =
            GetSolutionsFallback(ctx, problem, maxSolutionCount, fallbackPathTaken, invokeParams);
    }

    return solutions;
}

std::size_t ConvolutionDescriptor::GetForwardSolutionWorkspaceSize(const Handle& handle,
                                                                   const TensorDescriptor& wDesc,
                                                                   const TensorDescriptor& xDesc,
                                                                   const TensorDescriptor& yDesc,
                                                                   solver::Id solver_id) const
{
    MIOPEN_LOG_I("solver_id = " << solver_id.ToString());
    if(!solver_id.IsValid())
        MIOPEN_THROW(miopenStatusBadParm, "invalid solution id = " + solver_id.ToString());
    auto sol = solver_id.GetSolver();
    if(!sol.MayNeedWorkspace())
        return 0;
    const auto problem =
        conv::ProblemDescription{xDesc, wDesc, yDesc, *this, conv::Direction::Forward};
    auto ctx = ExecutionContext{};
    ctx.SetStream(&handle);
    problem.SetupComputeType(ctx);
    if(sol.IsApplicable(ctx, problem))
        return sol.GetWorkspaceSize(ctx, problem);
    MIOPEN_THROW(miopenStatusBadParm,
                 "The supplied solution id: " + solver_id.ToString() +
                     " is not applicable to the current problem");
}

void ConvolutionDescriptor::CompileSolution(const ExecutionContext& ctx,
                                            const conv::ProblemDescription& problem,
                                            solver::Id solver_id) const
{
    MIOPEN_LOG_I("solver_id = " << solver_id.ToString());
    const auto invoker = miopen::CompileSolution(solver_id, ctx, problem);
    using TransposingInvoker =
        solver::TransposingInvoker<conv::ProblemDescription, conv::TransposeConvInvokeParams>;
    // Strides are not part of the invoker cache key. Prepare the fallback on the cached
    // invoker itself, so the first padded launch needs no compilation or cache lookup.
    if(const auto* transposing = invoker.target<TransposingInvoker>())
        transposing->Prepare(ctx.GetStream(), problem);
}

void ConvolutionDescriptor::ConvolutionForwardImmediate(const Handle& handle,
                                                        const TensorDescriptor& wDesc,
                                                        ConstData_t w,
                                                        const TensorDescriptor& xDesc,
                                                        ConstData_t x,
                                                        const TensorDescriptor& yDesc,
                                                        Data_t y,
                                                        Data_t workSpace,
                                                        const std::size_t workSpaceSize,
                                                        const solver::Id solver_id) const
{
    MIOPEN_LOG_I("solver_id = " << solver_id.ToString() << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    const auto tensors = ConvFwdTensors{xDesc, x, wDesc, w, yDesc, y};

    ValidateTensors(tensors);
    if(!solver_id.IsValid())
        MIOPEN_THROW(miopenStatusBadParm);

    ConvForwardCheckNumerics(handle, tensors, [&]() {
        const auto problem =
            conv::ProblemDescription{xDesc, wDesc, yDesc, *this, conv::Direction::Forward};
        const auto ctx = ExecutionContext{&handle};
        problem.SetupComputeType(ctx);
        const auto invoker    = LoadOrPrepareInvoker(ctx, problem, solver_id);
        const auto invoke_ctx = conv::DataInvokeParams{
            tensors, workSpace, workSpaceSize, this->attribute.gfx90aFp16alt.GetFwd()};
        if(IsLoggingKernel())
        {
            // Log the selected solver for execution phase kernel tracking
            std::string solution_name =
                (solver_id.Value() != 0) ? solver_id.ToString() : std::string("UNKNOWN");
            LogSolutionName(solution_name, solver_id.Value(), workSpaceSize);
        }
        invoker(handle, invoke_ctx);
    });
}

// FindBackwardDataAlgorithm()
//
void ConvolutionDescriptor::FindConvBwdDataAlgorithm(const Handle& handle,
                                                     const TensorDescriptor& dyDesc,
                                                     ConstData_t dy,
                                                     const TensorDescriptor& wDesc,
                                                     ConstData_t w,
                                                     const TensorDescriptor& dxDesc,
                                                     Data_t dx,
                                                     const int requestAlgoCount,
                                                     int* const returnedAlgoCount,
                                                     miopenConvAlgoPerf_t* perfResults,
                                                     Data_t workSpace,
                                                     size_t workSpaceSize,
                                                     bool exhaustiveSearch) const
{
    MIOPEN_LOG_I("requestAlgoCount = " << requestAlgoCount << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    if(dx == nullptr || w == nullptr || dy == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "Buffers cannot be NULL");
    if(returnedAlgoCount == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "returnedAlgoCount cannot be nullptr");
    if(perfResults == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "perfResults cannot be nullptr");
    if(requestAlgoCount < 1)
        MIOPEN_THROW(miopenStatusBadParm, "requestAlgoCount cannot be < 1");

    *returnedAlgoCount = 0;

    Problem::ValidateGroupCount(dxDesc, wDesc, *this);

    const auto problem =
        conv::ProblemDescription{dyDesc, wDesc, dxDesc, *this, conv::Direction::BackwardData};

    const auto ctx = [&] {
        auto tmp = ExecutionContext{&handle};
        problem.SetupFloats(tmp);
        problem.SetupComputeType(tmp);
        tmp.do_search = exhaustiveSearch;
        return tmp;
    }();

    const auto invoke_ctx = conv::DataInvokeParams{{dyDesc, dy, wDesc, w, dxDesc, dx},
                                                   workSpace,
                                                   workSpaceSize,
                                                   this->attribute.gfx90aFp16alt.GetBwd()};

    const auto results = FindConvolution(ctx, problem, invoke_ctx, requestAlgoCount, false);

    if(results.empty())
    {
        // Changes to this message lead to failures in test_conv_for_implicit_gemm
        // To fix them check the test
        // Two similar messages are in other convolution find methods
        MIOPEN_THROW("No suitable algorithm was found to execute the required convolution");
    }

    FillFindReturnParameters(
        results, &miopenConvAlgoPerf_t::bwd_data_algo, "BWD", returnedAlgoCount, perfResults);
}

static void ConvBwdCheckNumerics(const Handle& handle,
                                 const ConvBwdTensors& tensors,
                                 const void* beta,
                                 std::function<void()>&& worker)
{
    if(!miopen::CheckNumericsEnabled())
    {
        worker();
        return;
    }

    bool flag = false;

    flag |= miopen::checkNumericsInput(handle, tensors.dyDesc, tensors.dy);
    flag |= miopen::checkNumericsInput(handle, tensors.wDesc, tensors.w);
    if(!float_equal(*(static_cast<const float*>(beta)), 0))
        flag |= miopen::checkNumericsInput(handle, tensors.dxDesc, tensors.dx);

    worker();

    flag |= miopen::checkNumericsOutput(handle, tensors.dxDesc, tensors.dx);

    const auto& file_name = env::value(MIOPEN_DUMP_TENSOR_PATH);
    if(flag && !file_name.empty())
    {
        DumpTensorToFileFromDevice(handle, tensors.dyDesc, tensors.dy, file_name + "_dy.bin");
        DumpTensorToFileFromDevice(handle, tensors.wDesc, tensors.w, file_name + "_w.bin");
        DumpTensorToFileFromDevice(handle, tensors.dxDesc, tensors.dx, file_name + "_dx.bin");
    }
}

// BackwardDataAlgorithm()
void ConvolutionDescriptor::ConvolutionBackwardData(const Handle& handle,
                                                    const void* alpha,
                                                    const TensorDescriptor& dyDesc,
                                                    ConstData_t dy,
                                                    const TensorDescriptor& wDesc,
                                                    ConstData_t w,
                                                    miopenConvBwdDataAlgorithm_t algo,
                                                    const void* beta,
                                                    const TensorDescriptor& dxDesc,
                                                    Data_t dx,
                                                    Data_t workSpace,
                                                    size_t workSpaceSize) const
{
    MIOPEN_LOG_I("algo = " << algo << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);

    auto tensors = ConvBwdTensors{dyDesc, dy, wDesc, w, dxDesc, dx};

    ValidateTensors(tensors);
    Scalar alpha_val(alpha, GetScalarDataType(dxDesc));
    Scalar beta_val(beta, GetScalarDataType(dxDesc));
    const auto problem = conv::ProblemDescription{
        dyDesc, wDesc, dxDesc, *this, conv::Direction::BackwardData, 0, alpha_val, beta_val};
    ValidateAlphaBeta(problem);
    ExecutionContext ctx{&handle};
    problem.SetupComputeType(ctx);

    ConvBwdCheckNumerics(handle, tensors, beta, [&]() {
        if(dyDesc.GetLengths()[1] != wDesc.GetLengths()[0])
        {
            MIOPEN_THROW(miopenStatusBadParm);
        }
        Problem::ValidateGroupCount(dxDesc, wDesc, *this);

        const auto algorithm_name = AlgorithmName{ConvolutionAlgoToDirectionalString(
            static_cast<miopenConvAlgorithm_t>(algo), conv::Direction::BackwardData)};

        const auto network_config = problem.MakeNetworkConfig();
        const auto& invoker       = handle.GetInvoker(network_config, {}, algorithm_name);

        if(!invoker)
            MIOPEN_THROW("No invoker was registered for convolution backward. Was find executed?");

        const auto& invoke_ctx = conv::DataInvokeParams{tensors,
                                                        workSpace,
                                                        workSpaceSize,
                                                        this->attribute.gfx90aFp16alt.GetBwd(),
                                                        alpha_val,
                                                        beta_val};
        (*invoker)(handle, invoke_ctx);
    });
}

std::size_t ConvolutionDescriptor::GetBackwardSolutionWorkspaceSize(const Handle& handle,
                                                                    const TensorDescriptor& dyDesc,
                                                                    const TensorDescriptor& wDesc,
                                                                    const TensorDescriptor& dxDesc,
                                                                    solver::Id solver_id) const
{
    MIOPEN_LOG_I2("solver_id = " << solver_id.ToString());
    if(!solver_id.IsValid())
        MIOPEN_THROW(miopenStatusBadParm, "invalid solution id = " + solver_id.ToString());

    auto sol = solver_id.GetSolver();
    if(!sol.MayNeedWorkspace())
        return 0;
    const auto problem =
        conv::ProblemDescription{dyDesc, wDesc, dxDesc, *this, conv::Direction::BackwardData};
    auto ctx = ExecutionContext{};
    ctx.SetStream(&handle);
    problem.SetupComputeType(ctx);
    if(sol.IsApplicable(ctx, problem))
    {
        return sol.GetWorkspaceSize(ctx, problem);
    }
    else
    {
        MIOPEN_THROW(miopenStatusBadParm,
                     "The supplied solution id: " + solver_id.ToString() +
                         " is not applicable to the current problem");
    }
}

void ConvolutionDescriptor::ConvolutionBackwardImmediate(const Handle& handle,
                                                         const TensorDescriptor& dyDesc,
                                                         ConstData_t dy,
                                                         const TensorDescriptor& wDesc,
                                                         ConstData_t w,
                                                         const TensorDescriptor& dxDesc,
                                                         Data_t dx,
                                                         Data_t workSpace,
                                                         std::size_t workSpaceSize,
                                                         solver::Id solver_id) const
{
    MIOPEN_LOG_I("solver_id = " << solver_id.ToString() << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    auto tensors = ConvBwdTensors{dyDesc, dy, wDesc, w, dxDesc, dx};

    ValidateTensors(tensors);

    static const float beta = 0.0f;
    ConvBwdCheckNumerics(handle, tensors, &beta, [&]() {
        if(dyDesc.GetLengths()[1] != wDesc.GetLengths()[0])
        {
            MIOPEN_THROW(miopenStatusBadParm);
        }
        Problem::ValidateGroupCount(dxDesc, wDesc, *this);

        const auto problem =
            conv::ProblemDescription{dyDesc, wDesc, dxDesc, *this, conv::Direction::BackwardData};
        const auto ctx = ExecutionContext{&handle};
        problem.SetupComputeType(ctx);
        const auto invoker    = LoadOrPrepareInvoker(ctx, problem, solver_id);
        const auto invoke_ctx = conv::DataInvokeParams{
            tensors, workSpace, workSpaceSize, this->attribute.gfx90aFp16alt.GetBwd()};
        if(IsLoggingKernel())
        {
            // Log the selected solver for execution phase kernel tracking
            std::string solution_name =
                (solver_id.Value() != 0) ? solver_id.ToString() : std::string("UNKNOWN");
            LogSolutionName(solution_name, solver_id.Value(), workSpaceSize);
        }
        invoker(handle, invoke_ctx);
    });
}

// ConvolutionBackwardWeightsGetWorkSpaceSize
// FindBackwardWeightsAlgorithm()
//
void ConvolutionDescriptor::FindConvBwdWeightsAlgorithm(const Handle& handle,
                                                        const TensorDescriptor& dyDesc,
                                                        ConstData_t dy,
                                                        const TensorDescriptor& xDesc,
                                                        ConstData_t x,
                                                        const TensorDescriptor& dwDesc,
                                                        Data_t dw,
                                                        const int requestAlgoCount,
                                                        int* const returnedAlgoCount,
                                                        miopenConvAlgoPerf_t* perfResults,
                                                        Data_t workSpace,
                                                        size_t workSpaceSize,
                                                        bool exhaustiveSearch) const
{
    MIOPEN_LOG_I("requestAlgoCount = " << requestAlgoCount << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    if(x == nullptr || dw == nullptr || dy == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "Buffers cannot be NULL");
    if(returnedAlgoCount == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "returnedAlgoCount cannot be nullptr");
    if(perfResults == nullptr)
        MIOPEN_THROW(miopenStatusBadParm, "perfResults cannot be nullptr");
    if(requestAlgoCount < 1)
        MIOPEN_THROW(miopenStatusBadParm, "requestAlgoCount cannot be < 1");
    if(xDesc.GetType() == miopenInt8)
        MIOPEN_THROW(miopenStatusBadParm);

    *returnedAlgoCount = 0;

    const auto problem =
        conv::ProblemDescription{dyDesc, dwDesc, xDesc, *this, conv::Direction::BackwardWeights};
    const auto ctx = [&] {
        auto tmp = ExecutionContext{&handle};
        problem.SetupFloats(tmp);
        problem.SetupComputeType(tmp);
        tmp.do_search = exhaustiveSearch;
        return tmp;
    }();

    const auto invoke_ctx = conv::WrWInvokeParams{{dyDesc, dy, xDesc, x, dwDesc, dw},
                                                  workSpace,
                                                  workSpaceSize,
                                                  attribute.gfx90aFp16alt.GetWrW()};

    const auto results = FindConvolution(ctx, problem, invoke_ctx, requestAlgoCount, false);

    if(results.empty())
    {
        // Changes to this message lead to failures in test_conv_for_implicit_gemm
        // To fix them check the test
        // Two similar messages are in other convolution find methods
        MIOPEN_THROW("No suitable algorithm was found to execute the required convolution");
    }

    FillFindReturnParameters(
        results, &miopenConvAlgoPerf_t::bwd_data_algo, "BWrW", returnedAlgoCount, perfResults);
}

static void ConvWrwCheckNumerics(const Handle& handle,
                                 const ConvWrwTensors& tensors,
                                 const void* beta,
                                 std::function<void()>&& worker)
{
    if(!miopen::CheckNumericsEnabled())
    {
        worker();
        return;
    }

    bool flag = false;

    flag |= miopen::checkNumericsInput(handle, tensors.dyDesc, tensors.dy);
    flag |= miopen::checkNumericsInput(handle, tensors.xDesc, tensors.x);
    if(!float_equal(*(static_cast<const float*>(beta)), 0))
        flag |= miopen::checkNumericsInput(handle, tensors.dwDesc, tensors.dw);

    worker();

    flag |= miopen::checkNumericsOutput(handle, tensors.dwDesc, tensors.dw);

    const auto& file_name = env::value(MIOPEN_DUMP_TENSOR_PATH);
    if(flag && !file_name.empty())
    {
        DumpTensorToFileFromDevice(handle, tensors.dyDesc, tensors.dy, file_name + "_dy.bin");
        DumpTensorToFileFromDevice(handle, tensors.xDesc, tensors.x, file_name + "_x.bin");
        DumpTensorToFileFromDevice(handle, tensors.dwDesc, tensors.dw, file_name + "_dw.bin");
    }
}

// BackwardWeightsAlgorithm()
void ConvolutionDescriptor::ConvolutionBackwardWeights(const Handle& handle,
                                                       const void* alpha,
                                                       const TensorDescriptor& dyDesc,
                                                       ConstData_t dy,
                                                       const TensorDescriptor& xDesc,
                                                       ConstData_t x,
                                                       miopenConvBwdWeightsAlgorithm_t algo,
                                                       const void* beta,
                                                       const TensorDescriptor& dwDesc,
                                                       Data_t dw,
                                                       Data_t workSpace,
                                                       size_t workSpaceSize) const
{
    MIOPEN_LOG_I("algo = " << algo << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    decltype(auto) tensors = ConvWrwTensors{dyDesc, dy, xDesc, x, dwDesc, dw};
    ValidateTensors(tensors);
    decltype(auto) direction = conv::Direction::BackwardWeights;
    Scalar alpha_val(alpha, GetScalarDataType(dwDesc));
    Scalar beta_val(beta, GetScalarDataType(dwDesc));
    decltype(auto) problem =
        conv::ProblemDescription{dyDesc, dwDesc, xDesc, *this, direction, 0, alpha_val, beta_val};
    ValidateAlphaBeta(problem);
    ExecutionContext ctx{&handle};
    problem.SetupComputeType(ctx);

    if(xDesc.GetType() == miopenInt8)
        MIOPEN_THROW(miopenStatusBadParm);

    ConvWrwCheckNumerics(handle, tensors, beta, [&]() {
        Problem::ValidateGroupCount(xDesc, dwDesc, *this);

        decltype(auto) algorithm_name = AlgorithmName{ConvolutionAlgoToDirectionalString(
            static_cast<miopenConvAlgorithm_t>(algo), direction)};
        decltype(auto) network_config = problem.MakeNetworkConfig();
        decltype(auto) invoker = handle.GetInvoker(network_config, std::nullopt, algorithm_name);

        if(!invoker)
            MIOPEN_THROW("No invoker was registered for convolution weights. Was find executed?");

        const auto invoke_ctx = conv::WrWInvokeParams{tensors,
                                                      workSpace,
                                                      workSpaceSize,
                                                      this->attribute.gfx90aFp16alt.GetWrW(),
                                                      alpha_val,
                                                      beta_val};
        (*invoker)(handle, invoke_ctx);
    });
}

std::size_t ConvolutionDescriptor::GetWrwSolutionWorkspaceSize(const Handle& handle,
                                                               const TensorDescriptor& dyDesc,
                                                               const TensorDescriptor& xDesc,
                                                               const TensorDescriptor& dwDesc,
                                                               solver::Id solver_id) const
{
    MIOPEN_LOG_I2("solver_id = " << solver_id.ToString());
    if(!solver_id.IsValid())
        MIOPEN_THROW(miopenStatusBadParm, "invalid solution id = " + solver_id.ToString());

    auto sol = solver_id.GetSolver();
    if(!sol.MayNeedWorkspace())
        return 0;
    const auto problem =
        conv::ProblemDescription{dyDesc, dwDesc, xDesc, *this, conv::Direction::BackwardWeights};
    auto ctx = ExecutionContext{};
    ctx.SetStream(&handle);
    problem.SetupComputeType(ctx);
    if(sol.IsApplicable(ctx, problem))
    {
        return sol.GetWorkspaceSize(ctx, problem);
    }
    else
    {
        MIOPEN_THROW(miopenStatusBadParm,
                     "The supplied solution id: " + solver_id.ToString() +
                         " is not applicable to the current problem");
    }
}

void ConvolutionDescriptor::ConvolutionWrwImmediate(const Handle& handle,
                                                    const TensorDescriptor& dyDesc,
                                                    ConstData_t dy,
                                                    const TensorDescriptor& xDesc,
                                                    ConstData_t x,
                                                    const TensorDescriptor& dwDesc,
                                                    Data_t dw,
                                                    Data_t workSpace,
                                                    std::size_t workSpaceSize,
                                                    solver::Id solver_id) const
{
    MIOPEN_LOG_I("solver_id = " << solver_id.ToString() << ", workspace = " << workSpaceSize);
    ValidateWorkspace(workSpace, workSpaceSize);
    auto tensors = ConvWrwTensors{dyDesc, dy, xDesc, x, dwDesc, dw};
    ValidateTensors(tensors);

    if(xDesc.GetType() == miopenInt8)
        MIOPEN_THROW(miopenStatusBadParm);

    float beta = 0;
    ConvWrwCheckNumerics(handle, tensors, &beta, [&]() {
        Problem::ValidateGroupCount(xDesc, dwDesc, *this);

        const auto problem = conv::ProblemDescription{
            dyDesc, dwDesc, xDesc, *this, conv::Direction::BackwardWeights};
        const auto ctx = ExecutionContext{&handle};
        problem.SetupComputeType(ctx);
        const auto invoker    = LoadOrPrepareInvoker(ctx, problem, solver_id);
        const auto invoke_ctx = conv::WrWInvokeParams{
            tensors, workSpace, workSpaceSize, this->attribute.gfx90aFp16alt.GetWrW()};
        if(IsLoggingKernel())
        {
            LogSolutionName(solver_id.ToString(), solver_id.Value(), workSpaceSize);
        }
        invoker(handle, invoke_ctx);
    });
}

miopenMathType_t ConvolutionDescriptor::GetMathType() const
{
    return static_cast<miopenMathType_t>(this->attribute.Get(MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE));
}

bool EnvEnableTF32()
{
    // disable TF32 by default temporarily until we fully complete this feature.
    // so either one is set to true, we enable TF32
    // TODO:(LYM) change back to default enabled
    bool bool_miopen = miopen::env::enabled(MIOPEN_TF32_OVERRIDE);
    bool bool_nvidia = miopen::env::enabled(NVIDIA_TF32_OVERRIDE);
    if(bool_miopen != bool_nvidia)
        MIOPEN_LOG_I2("TF32_OVERRIDE is set to different values for MIOPEN_TF32_OVERRIDE ("
                      << bool_miopen << ") and NVIDIA_TF32_OVERRIDE (" << bool_nvidia
                      << "). TF32 is currently treated as enabled (temporary; may be changed to "
                         "disabled in future).");
    return bool_miopen || bool_nvidia;
}

} // namespace miopen
