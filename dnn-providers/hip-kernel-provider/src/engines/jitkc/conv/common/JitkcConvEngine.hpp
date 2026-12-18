// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvEngine.hpp
 * @brief The native half of a jitkc convolution engine, written once for every engine: graph
 *        match, kernel match, score and dispatch, generated from a small engine spec.
 *
 * A spec is a type with static members:
 *   - `ENGINE` (std::string_view): the engine name, for logs ("jitkc:conv_naive_fwd");
 *   - `SYMBOL_PREFIX` (std::string_view): the descriptor's symbols are `<prefix>.graph_match`,
 *     `.kernel_match`, `.score` and `.dispatch` ("jitkc.conv_naive_fwd");
 *   - `DIRECTION` (ConvDirection);
 *   - `std::string admits(const ConvProblem&, const MatchContext&)`: empty when the engine serves
 *     the problem, else why not (its layouts, data types, workload limits);
 *   - `double score(const ConvProblem&, const MatchContext&, const KernelDefinition&)`;
 *   - `ORDER_AFTER`: a constexpr array of the engine names outside the jitkc conv registry this
 *     engine ranks after (JitkcConvRegistry.hpp has the provider's other conv engines per
 *     direction: OTHER_FORWARD_CONV_ENGINES and its siblings);
 *   - optional `COVERAGE_FLOOR` (bool, default false): the engine ranks after every other
 *     registered engine of its direction (the naive engines);
 *   - optional `I32_SIZES` (bool, default true): the kernel takes sizes as i32 params, so a
 *     problem whose sizes do not fit (sizesFitInt32) is declined. An engine indexing with 32-bit
 *     offsets also checks offsetsFitInt32 in its admits();
 *   - optional `FUSION` (bool, default false): forward engines whose kernel has an epilogue hook
 *     take a fused pointwise chain (JitkcConvEpilogue.hpp); the plan's epilogue launches
 *     (ConvPlan::epilogueLaunches, else ConvPlan::epilogueLaunch, else its last launch) apply it;
 *   - optional `EPILOGUE_HOOK` (EpilogueHook, default hook "y" on (n, k, z, p, q) in i64): the
 *     kernel's hook, when FUSION; an epilogue launch whose kernel hooks elsewhere names its own
 *     (EpilogueLaunch::hook);
 *   - optional `ConvPlan plan(const ConvProblem&, const MatchContext&, const KernelDefinition&)`
 *     (JitkcConvPlan.hpp): the launches, in order, and the workspace regions they share.
 *     Without it the plan is the UKD's own kernel, once, with no workspace.
 *
 * A per-engine file `src/engines/jitkc/conv/<family>/JitkcConv<Stem>.cpp` lists its specs for the registry
 * (JitkcConvRegistry.hpp):
 *   std::vector<EngineEntry> enginesOf<Stem>() { return {engineEntry<SpecA>(), ...}; }
 *
 * What every engine shares: the graph is parsed and gated by parseConvProblem; a UKD matches
 * when its `dtype` metadata is the graph's, its plan is runnable within the workspace cap
 * (checkPlan) and every launch's jitkc descriptor (constraints, facts, applicability) accepts the
 * problem's runtime values (bindConvArgs, plus the launch's own integers) without compiling. The
 * workspace query is the plan's carved size. Prepare compiles every launch for the plan's device
 * (JIT, or the shipped object for the UKD's own kernel), fixes each launch's geometry and packs
 * its kernel arguments (JitkcKernargTemplate); nothing runs on the device. Launch runs the
 * launches in order on the plan's stream, each a copy of its packed arguments with its pointers
 * written: the graph's tensors (forward roles) or its workspace regions. With FUSION, the
 * epilogue launch is compiled with the epilogue's fusion request; its operand pointers and
 * runtime values are written per launch, the rest is packed.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// Tokens the graph match binds: the operand uids in forward roles, and the problem's flops.
inline constexpr std::string_view X_TOKEN = "jitkc_conv.x.uid";
inline constexpr std::string_view W_TOKEN = "jitkc_conv.w.uid";
inline constexpr std::string_view Y_TOKEN = "jitkc_conv.y.uid";
inline constexpr std::string_view FLOPS_TOKEN = "jitkc_conv.flops";

template <typename Spec, typename = void>
struct DeclaresFusion : std::false_type
{
};

template <typename Spec>
struct DeclaresFusion<Spec, std::void_t<decltype(Spec::FUSION)>> : std::true_type
{
};

/// True when the Spec engine takes a fused epilogue (FUSION).
template <typename Spec>
constexpr bool takesEpilogue()
{
    if constexpr(DeclaresFusion<Spec>::value)
    {
        return Spec::FUSION;
    }
    else
    {
        return false;
    }
}

template <typename Spec, typename = void>
struct DeclaresEpilogueHook : std::false_type
{
};

template <typename Spec>
struct DeclaresEpilogueHook<Spec, std::void_t<decltype(Spec::EPILOGUE_HOOK)>> : std::true_type
{
};

/// The Spec kernel's epilogue hook (EPILOGUE_HOOK, else the default EpilogueHook).
template <typename Spec>
EpilogueHook epilogueHook()
{
    if constexpr(DeclaresEpilogueHook<Spec>::value)
    {
        return Spec::EPILOGUE_HOOK;
    }
    else
    {
        return EpilogueHook{};
    }
}

template <typename Spec, typename = void>
struct DeclaresI32Sizes : std::false_type
{
};

template <typename Spec>
struct DeclaresI32Sizes<Spec, std::void_t<decltype(Spec::I32_SIZES)>> : std::true_type
{
};

/// True when the Spec kernel takes sizes as i32 (I32_SIZES, default true).
template <typename Spec>
constexpr bool takesI32Sizes()
{
    if constexpr(DeclaresI32Sizes<Spec>::value)
    {
        return Spec::I32_SIZES;
    }
    else
    {
        return true;
    }
}

/// The problem @p context describes when the Spec engine serves it; logs why not when @p log.
template <typename Spec>
std::optional<ConvProblem> engineProblem(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                         bool log)
{
    std::string why;
    auto problem = parseConvProblem(context, Spec::DIRECTION, &why, takesEpilogue<Spec>());
    if(problem.has_value() && takesI32Sizes<Spec>() && !sizesFitInt32(*problem))
    {
        why = "a size does not fit the kernel's i32 params";
    }
    else if(problem.has_value())
    {
        why = Spec::admits(*problem, context);
    }
    if(!problem.has_value() || !why.empty())
    {
        if(log)
        {
            HIPDNN_PLUGIN_LOG_INFO(Spec::ENGINE << " declined the graph: " << why);
        }
        return std::nullopt;
    }
    return problem;
}

/// The problem's runtime values under the jitkc convolution parameter names.
inline JitkcArgs problemArgs(const ConvProblem& problem)
{
    auto args = makeJitkcArgs();
    bindConvArgs(problem, *args);
    return args;
}

template <typename Spec>
std::optional<hipdnn_plugin_sdk::ingestor::BoundTokens>
    graphMatches(const hipdnn_plugin_sdk::ingestor::MatchContext& context)
{
    const auto problem = engineProblem<Spec>(context, true);
    if(!problem.has_value())
    {
        return std::nullopt;
    }
    hipdnn_plugin_sdk::ingestor::BoundTokens bound;
    bound[std::string(X_TOKEN)] = problem->operands.x;
    bound[std::string(W_TOKEN)] = problem->operands.w;
    bound[std::string(Y_TOKEN)] = problem->operands.y;
    if(const auto flops = pack_features::checkedMultiply(2, problem->multiplyAccumulates))
    {
        bound[std::string(FLOPS_TOKEN)] = *flops;
    }
    return bound;
}

template <typename Spec, typename = void>
struct DeclaresPlan : std::false_type
{
};

template <typename Spec>
struct DeclaresPlan<Spec,
                    std::void_t<decltype(Spec::plan(
                        std::declval<const ConvProblem&>(),
                        std::declval<const hipdnn_plugin_sdk::ingestor::MatchContext&>(),
                        std::declval<const hipdnn_plugin_sdk::ingestor::KernelDefinition&>()))>>
    : std::true_type
{
};

/// The Spec engine's plan for @p problem and the UKD @p kernel (singleLaunchPlan when the spec
/// states none).
template <typename Spec>
ConvPlan enginePlan(const ConvProblem& problem,
                    const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    if constexpr(DeclaresPlan<Spec>::value)
    {
        return Spec::plan(problem, context, kernel);
    }
    else
    {
        return singleLaunchPlan();
    }
}

/// The runtime values of one launch: the problem's, then the launch's own integers and floats.
inline JitkcArgs launchArgs(const ConvProblem& problem, const ConvLaunch& launch)
{
    auto args = problemArgs(problem);
    for(const auto& [name, value] : launch.ints)
    {
        jitkcArgsSetInt(args.get(), name.c_str(), value);
    }
    for(const auto& [name, value] : launch.floats)
    {
        jitkcArgsSetFloat(args.get(), name.c_str(), value);
    }
    return args;
}

/// Empty when every launch of @p plan matches the problem without compiling, else why not. A
/// launch whose descriptor cannot be read is a refusal here, not an error. Every launch's
/// bounds (checkJitkcBounds, a few compares) run before any launch's full check, so a plan
/// whose main kernel a bound rules out costs no full check of an auxiliary launched before it.
inline std::string checkPlanLaunches(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                     const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                     const ConvProblem& problem,
                                     const ConvPlan& plan)
{
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> definitions;
    definitions.reserve(plan.launches.size());
    for(const auto& launch : plan.launches)
    {
        // The value launchArgs() binds last: the launch's own integer (its last of a name),
        // else the problem's.
        const JitkcParamLookup values = [&](std::string_view name) -> std::optional<int64_t> {
            for(auto it = launch.ints.rbegin(); it != launch.ints.rend(); ++it)
            {
                if(it->first == name)
                {
                    return it->second;
                }
            }
            return convArgValue(problem, name);
        };
        try
        {
            definitions.push_back(launchDefinition(kernel, launch));
            const auto why = checkJitkcBounds(context, definitions.back(), values);
            if(!why.empty())
            {
                return "launch '" + launch.label + "': " + why;
            }
        }
        catch(const std::exception& error)
        {
            return "launch '" + launch.label + "': " + error.what();
        }
    }
    for(size_t i = 0; i < plan.launches.size(); ++i)
    {
        const auto& launch = plan.launches[i];
        try
        {
            const auto args = launchArgs(problem, launch);
            const auto why = checkJitkcMatch(context, definitions[i], *args);
            if(!why.empty())
            {
                return "launch '" + launch.label + "': " + why;
            }
        }
        catch(const std::exception& error)
        {
            return "launch '" + launch.label + "': " + error.what();
        }
    }
    return {};
}

template <typename Spec>
bool kernelMatches(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                   const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                   const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto problem = engineProblem<Spec>(context, false);
    if(!problem.has_value()
       || kernel.getStringMetadata("dtype") != jitkcDataTypeName(problem->dataType))
    {
        return false;
    }
    const auto plan = enginePlan<Spec>(*problem, context, kernel);
    const auto why = checkPlan(plan, workspaceCapBytes(context.deviceProperties));
    if(!why.empty())
    {
        HIPDNN_PLUGIN_LOG_INFO(Spec::ENGINE << " declined " << kernel.name << ": " << why);
        return false;
    }
    return checkPlanLaunches(context, kernel, *problem, plan).empty();
}

template <typename Spec>
double score(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
             const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto problem = engineProblem<Spec>(context, false);
    return problem.has_value() ? Spec::score(*problem, context, kernel) : -1.0;
}

/// Declines (NOT_APPLICABLE) a compiled launch whose LDS a workgroup (the code object's static
/// size plus the launch's dynamic size) passes what the device reports, where overReportedLds
/// applies the reported size (gfx1250).
inline void declineOverReportedLds(const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                                   const jitkcArtifact_t& artifact,
                                   const jitkcArgs_t& args)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) != "gfx1250")
    {
        return;
    }
    std::array<uint32_t, 3> grid = {1, 1, 1};
    std::array<uint32_t, 3> block = {1, 1, 1};
    uint32_t dynamicLds = 0;
    jitkcDiag_t* diag = nullptr;
    if(jitkcArtifactLaunchDims(&artifact, &args, grid.data(), block.data(), &dynamicLds, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        jitkcDiagDestroy(diag);
        return; // applyJitkcLaunchDims has already reported it
    }
    const auto metadata
        = nlohmann::json::parse(jitkcArtifactMetadataJson(&artifact), nullptr, false);
    int64_t staticLds = 0;
    if(metadata.is_object() && metadata.contains("resources")
       && metadata["resources"].contains("lds_bytes"))
    {
        staticLds = metadata["resources"]["lds_bytes"].get<int64_t>();
    }
    const auto why = overReportedLds(device, staticLds, dynamicLds);
    if(!why.empty())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, why);
    }
}

/// One launch of a prepared plan: its compiled kernel (geometry fixed), its kernel arguments
/// packed at plan build, and the slots each execute writes.
struct PreparedConvLaunch
{
    JitkcLoadedKernel jit;
    ConvLaunch launch;
    /// Compiled with the fused epilogue: writes its operand pointers and runtime values.
    bool takesEpilogue = false;
    /// The batch index its hook's n = 0 stands for (EpilogueLaunch::firstImage).
    int64_t epilogueFirstImage = 0;
    /// Pointer slots: these bindings, then (takesEpilogue) each epilogue operand's. f32 slots:
    /// the epilogue values runtimeScalars names.
    JitkcKernargTemplate kernargs;
    std::vector<PointerBinding> pointers;
    std::vector<size_t> runtimeScalars;
};

/// The compiled launches, the workspace layout and the problem, fixed at plan build;
/// immutable, so launches may run concurrently. A plan with a runtime schedule (ConvPlan::runtime)
/// also holds each launch's compiled facts and the schedule per device, computed at the first
/// execute on that device under a lock.
class PreparedJitkcConvKernel : public hipdnn_plugin_sdk::ingestor::PreparedDispatch
{
public:
    PreparedJitkcConvKernel(std::vector<PreparedConvLaunch> launches,
                            WorkspaceLayout workspace,
                            ConvProblem problem,
                            std::function<RuntimeSchedule(const RuntimeDevice&)> runtime = {},
                            RuntimeDevice compiled = {})
        : _launches(std::move(launches))
        , _workspace(std::move(workspace))
        , _problem(std::move(problem))
        , _runtime(std::move(runtime))
        , _compiled(std::move(compiled))
    {
    }

    /// The schedule on device @p deviceOrdinal with @p computeUnits units; nullptr when the plan
    /// has no runtime schedule. Computed once per device and logged.
    const RuntimeSchedule* scheduleFor(int deviceOrdinal, int64_t computeUnits) const
    {
        if(!_runtime)
        {
            return nullptr;
        }
        const std::lock_guard<std::mutex> lock(_cache->mutex);
        const auto found = _cache->byDevice.find(deviceOrdinal);
        if(found != _cache->byDevice.end())
        {
            return &found->second;
        }
        auto device = _compiled;
        device.computeUnits = computeUnits;
        auto schedule = _runtime(device);
        if(schedule.launches.size() != _launches.size())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "jitkc conv: a runtime schedule of " + std::to_string(schedule.launches.size())
                    + " launches for a plan of " + std::to_string(_launches.size()));
        }
        for(const auto& launch : schedule.launches)
        {
            if(launch.run && launch.grid.has_value())
            {
                for(const int64_t axis : *launch.grid)
                {
                    if(axis < 1 || axis > int64_t{0xffffffff})
                    {
                        throw hipdnn_plugin_sdk::HipdnnPluginException(
                            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                            "jitkc conv: a runtime grid axis of " + std::to_string(axis));
                    }
                }
            }
        }
        HIPDNN_PLUGIN_LOG_TRACE("jitkc conv: device " << deviceOrdinal << " (" << computeUnits
                                                      << " CUs): " << schedule.decision);
        return &_cache->byDevice.emplace(deviceOrdinal, std::move(schedule)).first->second;
    }

    const std::vector<PreparedConvLaunch>& launches() const
    {
        return _launches;
    }

    const WorkspaceLayout& workspace() const
    {
        return _workspace;
    }

    const ConvProblem& problem() const
    {
        return _problem;
    }

    bool hasRuntime() const
    {
        return static_cast<bool>(_runtime);
    }

private:
    struct Cache
    {
        std::mutex mutex;
        std::map<int, RuntimeSchedule> byDevice;
    };

    std::vector<PreparedConvLaunch> _launches;
    WorkspaceLayout _workspace;
    ConvProblem _problem;
    std::function<RuntimeSchedule(const RuntimeDevice&)> _runtime;
    RuntimeDevice _compiled;
    std::unique_ptr<Cache> _cache = std::make_unique<Cache>();
};

/// The device a launch on @p stream runs on, and its compute units, cached per device (hipDNN
/// does not change a device's CU count while the process runs).
inline std::pair<int, int64_t> streamDeviceUnits(hipStream_t stream)
{
    int ordinal = -1;
    if(hipdnn_plugin_sdk::isDefaultStream(stream)
       || hipdnn_plugin_sdk::getDeviceFromStream(stream, &ordinal) != hipSuccess || ordinal < 0)
    {
        if(hipGetDevice(&ordinal) != hipSuccess || ordinal < 0)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                           "jitkc conv: no device for the stream");
        }
    }
    static std::mutex s_mutex;
    static std::map<int, int64_t> s_units;
    const std::lock_guard<std::mutex> lock(s_mutex);
    const auto found = s_units.find(ordinal);
    if(found != s_units.end())
    {
        return {ordinal, found->second};
    }
    int units = 0;
    if(hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, ordinal) != hipSuccess
       || units < 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "jitkc conv: no compute unit count for device " + std::to_string(ordinal));
    }
    s_units.emplace(ordinal, units);
    return {ordinal, units};
}

/// The device address of @p binding: a graph tensor, or a workspace region's start.
inline void* boundPointer(const PointerBinding& binding,
                          const ConvProblem& problem,
                          const WorkspaceLayout& layout,
                          const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                          uint32_t numDeviceBuffers,
                          void* workspace)
{
    if(!binding.region.empty())
    {
        const auto offset = layout.offsetOf(binding.region);
        if(workspace == nullptr || !offset.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                           "jitkc conv: no workspace for region '"
                                                               + binding.region + "'");
        }
        return static_cast<char*>(workspace) + *offset + binding.offsetBytes;
    }
    int64_t uid = problem.operands.y;
    if(binding.operand == ConvOperand::X)
    {
        uid = problem.operands.x;
    }
    else if(binding.operand == ConvOperand::W)
    {
        uid = problem.operands.w;
    }
    return static_cast<char*>(
               hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr)
           + binding.offsetBytes;
}

/// The pointer params of @p launch: its bindings, or x, w and y on the graph's tensors.
inline std::vector<PointerBinding> launchPointers(const ConvLaunch& launch)
{
    if(!launch.pointers.empty())
    {
        return launch.pointers;
    }
    return {PointerBinding{"x", ConvOperand::X, {}},
            PointerBinding{"w", ConvOperand::W, {}},
            PointerBinding{"y", ConvOperand::Y, {}}};
}

template <typename Spec>
class DispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// prepare() compiles in jitkc's worker pool and is thread-safe, so a benchmarking plan
    /// build compiles that many candidates at once.
    size_t prepareConcurrency() const override
    {
        return jitkcCompileConcurrency();
    }

    size_t
        workspaceBytes(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel) const override
    {
        const auto problem = engineProblem<Spec>(context, false);
        if(!problem.has_value())
        {
            return 0;
        }
        const auto layout = carveWorkspace(enginePlan<Spec>(*problem, context, kernel).workspace);
        return layout.has_value() ? static_cast<size_t>(layout->totalBytes) : 0;
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        prepare(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel) const override
    {
        const auto problem = engineProblem<Spec>(context, false);
        const auto x = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, X_TOKEN);
        const auto w = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, W_TOKEN);
        const auto y = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, Y_TOKEN);
        if(!problem.has_value() || x != problem->operands.x || w != problem->operands.w
           || y != problem->operands.y)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                std::string(Spec::ENGINE) + ": the graph no longer matches at prepare");
        }
        const auto plan = enginePlan<Spec>(*problem, context, kernel);
        const auto why = checkPlan(plan, workspaceCapBytes(context.deviceProperties));
        auto layout = carveWorkspace(plan.workspace);
        if(!why.empty() || !layout.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                std::string(Spec::ENGINE) + ": the plan no longer holds at prepare: " + why);
        }
        // Compiles each launch for the plan's device (no fusion request), or loads the
        // shipped object; host work only. A failed compile declines the UKD (NOT_APPLICABLE).
        // The epilogue launches (epilogueLaunchesOf: the plan's, else the last) write y's final
        // values: each applies the epilogue, when there is one, at its own hook or the engine's.
        const auto epilogues = launchEpilogues(plan, problem->epilogue, epilogueHook<Spec>());
        std::vector<PreparedConvLaunch> launches;
        launches.reserve(plan.launches.size());
        RuntimeDevice compiled;
        const std::string arch(
            hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName));
        for(size_t index = 0; index < plan.launches.size(); ++index)
        {
            const auto& launch = plan.launches[index];
            const auto& epilogue = epilogues[index];
            const bool takesEpilogue = epilogue.applies;
            const int64_t firstImage = epilogue.firstImage;
            auto jit = loadJitkcKernel(context,
                                       launchDefinition(kernel, launch),
                                       takesEpilogue ? epilogue.fusion.c_str() : nullptr);
            const auto args = launchArgs(*problem, launch);
            applyJitkcLaunchDims(jit.code, *jit.artifact, *args, launchGridOf(plan, index));
            declineOverReportedLds(context.deviceProperties, *jit.artifact, *args);
            // Every value but the pointers and the runtime values is packed here, once.
            auto pointers = launchPointers(launch);
            std::vector<std::string> pointerParams;
            pointerParams.reserve(pointers.size());
            for(const auto& binding : pointers)
            {
                pointerParams.push_back(binding.param);
            }
            std::vector<std::string> f32Params;
            std::vector<size_t> runtimeScalars;
            if(takesEpilogue)
            {
                bindEpilogueFixedArgs(problem->epilogue, epilogue.hook, *args);
                for(auto& param : epiloguePointerParams(problem->epilogue))
                {
                    pointerParams.push_back(std::move(param));
                }
                runtimeScalars = epilogueRuntimeScalars(problem->epilogue);
                for(const size_t scalar : runtimeScalars)
                {
                    f32Params.push_back(epilogueScalarParam(scalar));
                }
            }
            if(plan.runtime)
            {
                // The launch's compiled facts for the runtime schedule (no device read here).
                const auto metadata = nlohmann::json::parse(
                    jitkcArtifactMetadataJson(jit.artifact.get()), nullptr, false);
                std::array<uint32_t, 3> grid = {1, 1, 1};
                std::array<uint32_t, 3> block = {1, 1, 1};
                uint32_t dynamicLds = 0;
                jitkcDiag_t* diag = nullptr;
                int64_t threads = 0;
                if(jitkcArtifactLaunchDims(jit.artifact.get(),
                                           args.get(),
                                           grid.data(),
                                           block.data(),
                                           &dynamicLds,
                                           &diag)
                   == JITKC_STATUS_SUCCESS)
                {
                    threads = int64_t{block[0]} * block[1] * block[2];
                }
                jitkcDiagDestroy(diag);
                compiled.workgroupsPerUnit.push_back(
                    resourceWorkgroupsPerUnit(metadata, threads, arch));
                compiled.notes.push_back(metadata.is_object() && metadata.contains("notes")
                                             ? metadata["notes"]
                                             : nlohmann::json::object());
            }
            JitkcKernargTemplate kernargs(*jit.artifact, *args, pointerParams, f32Params);
            launches.push_back(PreparedConvLaunch{std::move(jit),
                                                  launch,
                                                  takesEpilogue,
                                                  firstImage,
                                                  std::move(kernargs),
                                                  std::move(pointers),
                                                  std::move(runtimeScalars)});
        }
        return std::make_unique<PreparedJitkcConvKernel>(
            std::move(launches), std::move(*layout), *problem, plan.runtime, std::move(compiled));
    }

    void launch(const Handle& handle,
                const hipdnn_plugin_sdk::ingestor::PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& dispatch = dynamic_cast<const PreparedJitkcConvKernel&>(prepared);
        const auto& problem = dispatch.problem();
        const RuntimeSchedule* schedule = nullptr;
        if(dispatch.hasRuntime())
        {
            const auto [ordinal, units] = streamDeviceUnits(handle.getStream());
            schedule = dispatch.scheduleFor(ordinal, units);
        }
        size_t index = 0;
        // Each launch copies its packed arguments and writes only the pointers and the
        // runtime values: no name lookup and no allocation per execute.
        for(const auto& step : dispatch.launches())
        {
            const RuntimeLaunch* runtime
                = schedule != nullptr ? &schedule->launches[index] : nullptr;
            ++index;
            if(runtime != nullptr && !runtime->run)
            {
                continue;
            }
            JitkcKernargBlock block(step.kernargs);
            size_t slot = 0;
            for(const auto& binding : step.pointers)
            {
                block.setPointer(slot++,
                                 boundPointer(binding,
                                              problem,
                                              dispatch.workspace(),
                                              deviceBuffers,
                                              numDeviceBuffers,
                                              workspace));
            }
            if(step.takesEpilogue)
            {
                for(const auto& operand : problem.epilogue.operands)
                {
                    auto* base
                        = static_cast<char*>(hipdnn_plugin_sdk::findDeviceBuffer(
                                                 operand.uid, deviceBuffers, numDeviceBuffers)
                                                 .ptr);
                    block.setPointer(
                        slot++,
                        base + epilogueOperandOffsetBytes(operand, step.epilogueFirstImage));
                }
                for(size_t i = 0; i < step.runtimeScalars.size(); ++i)
                {
                    block.setF32(
                        i,
                        epilogueScalarValue(problem.epilogue.scalars[step.runtimeScalars[i]],
                                            deviceBuffers,
                                            numDeviceBuffers));
                }
            }
            if(runtime != nullptr && runtime->grid.has_value())
            {
                const auto& g = *runtime->grid;
                block.launchOnGrid(step.jit.code,
                                   handle.getStream(),
                                   {static_cast<unsigned int>(g[0]),
                                    static_cast<unsigned int>(g[1]),
                                    static_cast<unsigned int>(g[2])});
            }
            else
            {
                block.launch(step.jit.code, handle.getStream());
            }
        }
    }
};

/// Registers the Spec engine's four native symbols. The handler is process-lifetime: the
/// registry holds a non-owning pointer to it.
template <typename Spec>
void registerEngine(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    static const DispatchHandler<Spec> s_handler;
    const std::string prefix(Spec::SYMBOL_PREFIX);
    scope.add(prefix + ".graph_match", &graphMatches<Spec>);
    scope.add(prefix + ".kernel_match", &kernelMatches<Spec>);
    scope.add(prefix + ".score", &score<Spec>);
    scope.add(prefix + ".dispatch", &s_handler);
}

template <typename Spec, typename = void>
struct DeclaresCoverageFloor : std::false_type
{
};

template <typename Spec>
struct DeclaresCoverageFloor<Spec, std::void_t<decltype(Spec::COVERAGE_FLOOR)>> : std::true_type
{
};

/// True when the Spec engine is the coverage floor of its direction (COVERAGE_FLOOR).
template <typename Spec>
constexpr bool isCoverageFloor()
{
    if constexpr(DeclaresCoverageFloor<Spec>::value)
    {
        return Spec::COVERAGE_FLOOR;
    }
    else
    {
        return false;
    }
}

/// The Spec engine as the registry lists it.
template <typename Spec>
EngineEntry engineEntry()
{
    EngineEntry entry;
    entry.engine = Spec::ENGINE;
    entry.direction = Spec::DIRECTION;
    entry.coverageFloor = isCoverageFloor<Spec>();
    entry.orderAfter.assign(Spec::ORDER_AFTER.begin(), Spec::ORDER_AFTER.end());
    entry.registerSymbols = &registerEngine<Spec>;
    return entry;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
