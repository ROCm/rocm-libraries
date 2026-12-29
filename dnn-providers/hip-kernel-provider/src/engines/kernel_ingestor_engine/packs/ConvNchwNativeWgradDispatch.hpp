// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"

/// @file ConvNchwNativeWgradDispatch.hpp
/// The native-NCHW wgrad dispatch both wgrad AOT engines (hipkernel:Gfx950ConvWgradAot in
/// ConvWgradAotNative.cpp, hipkernel:Gfx942ConvWgradAot in Gfx942ConvWgradNative.cpp)
/// run: an instance's decoding from its descriptor, the plan's launch set against the
/// kernel's packaged one, and the dispatch handlers of the five native packs (single,
/// fold, ts, pw_ts, stem_ts). The plans themselves are ConvNchwNativeWgradGeometry.hpp's;
/// what an engine supplies (NativeWgradEngine) is its name, its arch and how it turns a
/// graph into a plan of one of its kernels (its own graph contract and problem token).
namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
{

/// The graph tensors a native plan reads and writes, by uid.
struct WgradBinding
{
    int64_t dy;
    int64_t x;
    int64_t dw;
};

/// A native kernel's plan on a graph, as the engine resolved it.
struct WgradMatch
{
    WgradBinding binding;
    WgradPlan plan;
    /// The instance's grouped ABI (one trailing `groups` kernarg).
    bool grouped = false;
    /// The copies of dY and X the kernel reads instead of the graph's tensors: a folded 3-D
    /// graph's planes as packed images, after the plan's own workspace (which spans them).
    // NOLINTNEXTLINE(readability-redundant-member-init)
    conv_nchw::Staging images = {};
};

/// What a wgrad AOT engine supplies to the shared native dispatch.
struct NativeWgradEngine
{
    /// The engine's name, which prefixes every error message.
    std::string_view name;
    /// What a failed HIP call names (conv_aot::checkHip).
    std::string_view hipContext;
    /// The plan of native @p kernel on the graph of @p context, or nullopt when the
    /// engine's graph contract or the plan refuses it (matchWgrad, below).
    std::optional<WgradMatch> (*match)(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);
    /// The engine's graph-matcher tokens that bind the dY, X and dW uids.
    std::string_view dyToken;
    std::string_view xToken;
    std::string_view dwToken;

    /// Whether @p bound holds the engine's graph-matcher bindings of @p binding.
    bool bindingsMatch(const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                       const WgradBinding& binding) const
    {
        using hipdnn_plugin_sdk::ingestor::tryGetBoundInt;
        return tryGetBoundInt(bound, dyToken) == std::optional<int64_t>(binding.dy)
               && tryGetBoundInt(bound, xToken) == std::optional<int64_t>(binding.x)
               && tryGetBoundInt(bound, dwToken) == std::optional<int64_t>(binding.dw);
    }
};

namespace detail
{

/// The scratch type of an engine's `preparedOf(kernel, scratch)` (unevaluated only).
template <typename TPrepared>
TPrepared preparedScratchOf(
    const TPrepared& (*)(const hipdnn_plugin_sdk::ingestor::KernelDefinition&, TPrepared&));

} // namespace detail

/// NativeWgradEngine::match of an engine, from its own pieces: @p MatchProblem (the graph
/// matcher: MatchContext -> an optional matched problem whose `binding` holds the dY, X
/// and dW uids), @p KernelPlan ((matched problem, kernel) -> the kernel's optional
/// WgradPlan, nullopt for every non-native kernel) and @p PreparedOf ((kernel, scratch) ->
/// the kernel's prepared metadata, whose `native` instance is set for a native kernel).
template <auto MatchProblem, auto KernelPlan, auto PreparedOf>
std::optional<WgradMatch> matchWgrad(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                                     const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const auto matched = MatchProblem(context);
    auto plan = matched ? KernelPlan(*matched, kernel) : std::nullopt;
    if(!plan)
    {
        return std::nullopt;
    }
    decltype(detail::preparedScratchOf(PreparedOf)) scratch;
    return WgradMatch{WgradBinding{matched->binding.dy, matched->binding.x, matched->binding.dw},
                      std::move(*plan),
                      PreparedOf(kernel, scratch).native->grouped};
}

/// Whether @p kernel's metadata names a native-NCHW instance (make_conv_nchw_native_kdp.py):
/// layout NCHW, direct_variant "none" and kernel_family 2, which no NHWC instance of the
/// wgrad engines takes.
inline bool isNativeWgradDescriptor(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const conv_aot::KernelMetadata metadata{kernel};
    const auto* layout = metadata.stringField("layout");
    const auto* variant = metadata.stringField("direct_variant");
    return layout != nullptr && *layout == "NCHW" && variant != nullptr && *variant == "none"
           && metadata.intField("kernel_family") == std::optional<int64_t>(KERNEL_FAMILY);
}

/// The native-NCHW wgrad instance @p kernel describes: prebuilt code (kpack), wave size
/// 64, an instance_id naming a native wgrad family in the kernel's dtype for @p arch (a
/// label built for another arch is never launched), and (direct_nchw_wgrad) its split in
/// split_k. @p engine names the engine in the log line of a refused descriptor.
inline std::optional<WgradInstance>
    decodeWgradInstance(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                        std::string_view arch,
                        std::string_view engine)
{
    using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
    const conv_aot::KernelMetadata metadata{kernel};
    const auto isKpack
        = [](const auto& launch) { return launch.second.kind == KernelSourceKind::KPACK; };
    const bool prebuilt = kernel.sources.empty()
                              ? kernel.source.kind == KernelSourceKind::KPACK
                              : std::all_of(kernel.sources.begin(), kernel.sources.end(), isKpack);
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    if(!prebuilt || metadata.intField("wave_size") != std::optional<int64_t>(WAVE_SIZE)
       || label == nullptr || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = parseWgradInstance(*label, metadata.intField("split_k").value_or(0));
    if(!instance || instance->label.dtype != *dtype || instance->label.arch != arch)
    {
        HIPDNN_PLUGIN_LOG_WARN(engine << ": skipping native NCHW kernel " << *label);
        return std::nullopt;
    }
    return instance;
}

/// The launches @p kernel packages in `sources` (none for a single-launch kernel).
inline std::set<std::string>
    packagedLaunchNames(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    std::set<std::string> names;
    for(const auto& launch : kernel.sources)
    {
        names.insert(launch.first);
    }
    return names;
}

/// @p plan, when its launches are the ones @p kernel packages: declined at match, so no
/// handler reaches prepare with a kernel it cannot launch.
inline std::optional<WgradPlan>
    packagedPlan(std::optional<WgradPlan> plan,
                 const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    if(!plan || planLaunchNames(*plan) != packagedLaunchNames(kernel))
    {
        return std::nullopt;
    }
    return plan;
}

/// Whether @p kernel is a native-NCHW kernel of an engine whose `preparedOf(kernel,
/// scratch)` is @p PreparedOf (its prepared metadata carries a `native` instance).
template <auto PreparedOf>
bool isNativeKernel(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    decltype(detail::preparedScratchOf(PreparedOf)) scratch;
    return PreparedOf(kernel, scratch).native.has_value();
}

/// Whether an engine's native kernels serve a graph whose dW is fp32 while dY and X are
/// 16-bit. Neither engine's native catalog writes an fp32 dW: gfx942's matcher admits
/// such a graph for its direct pipelines (MatchedProblem::dwFloat) and refuses it here;
/// gfx950's matcher never admits one.
enum class NativeFloatDw
{
    REFUSE,
    NOT_MATCHED,
};

/// The plan of native-NCHW @p kernel on an engine's matched problem @p matched: dY, X and
/// a 16-bit dW all packed NCHW (dW KCYX; an NHWC tensor whose channels or pixels are 1 is
/// both) in the instance's dtype, the whole problem within the engine's i32 geometry
/// (@p DeriveGeometry), rocKE's plan for it (wgradPlan) and its launches the ones the
/// kernel packages; nullopt for every other kernel. @p FloatDw says whether @p matched
/// can carry an fp32 dW (`matched.dwFloat`) for this to refuse; @p stemMaxC is wgradPlan's.
template <auto PreparedOf, auto DeriveGeometry, NativeFloatDw FloatDw, typename TMatched>
std::optional<WgradPlan>
    nativeKernelPlan(const TMatched& matched,
                     const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                     int64_t stemMaxC = STEM_MAX_C)
{
    decltype(detail::preparedScratchOf(PreparedOf)) scratch;
    const auto& prepared = PreparedOf(kernel, scratch);
    if constexpr(FloatDw == NativeFloatDw::REFUSE)
    {
        if(matched.dwFloat)
        {
            return std::nullopt;
        }
    }
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    const auto readsNchw = [&](size_t operand, int64_t channels, int64_t pixels) {
        return matched.layouts[operand] == conv_aot::Layout::NCHW
               || nhwcIsAlsoNchw(channels, pixels);
    };
    if(!prepared.native || prepared.native->label.dtype != conv_aot::dtypeName(matched.dtype)
       || !DeriveGeometry(p) || !readsNchw(0, p.k, g.ho * g.wo) || !readsNchw(1, p.c, p.hi * p.wi)
       || !readsNchw(2, g.cpg, p.y * p.x))
    {
        return std::nullopt;
    }
    return packagedPlan(wgradPlan(*prepared.native,
                                  Problem{p.n,
                                          p.c,
                                          p.k,
                                          p.hi,
                                          p.wi,
                                          p.y,
                                          p.x,
                                          p.strideH,
                                          p.strideW,
                                          p.padH,
                                          p.padW,
                                          p.dilationH,
                                          p.dilationW,
                                          p.groups},
                                  stemMaxC),
                        kernel);
}

/// The deterministic fallback score of an admitted native kernel: unranked (a trained
/// ranker or BenchmarkPlan scores the catalog), above a refusal (-1); it needs no NCHW
/// transpose.
inline constexpr double NATIVE_FALLBACK_SCORE = -0.25;

/// The matcher's and the fallback score's answer for a native @p kernel on @p matched,
/// whose plan is @p KernelPlan's: whether it is admitted, and its score (-1 refused);
/// nullopt when @p kernel is not native (the engine's own kernels decide).
struct NativeAdmission
{
    bool admitted;
    double score;
};

template <auto KernelPlan, auto PreparedOf, typename TMatched>
std::optional<NativeAdmission>
    nativeAdmission(const TMatched& matched,
                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    if(!isNativeKernel<PreparedOf>(kernel))
    {
        return std::nullopt;
    }
    const bool admitted = KernelPlan(matched, kernel).has_value();
    return NativeAdmission{admitted, admitted ? NATIVE_FALLBACK_SCORE : -1.0};
}

/// The ABI of a native plan step: its pointers, then i32s (rocKE's signature names).
inline const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>&
    wgradStepSignature(WgradKernel kind, bool grouped)
{
    const auto make = [](auto pointers, auto names, bool groups) {
        std::vector<conv_aot::ArgumentSpec> arguments;
        arguments.reserve(pointers.size() + names.size() + 1);
        for(const auto name : pointers)
        {
            arguments.push_back({name, true});
        }
        for(const auto name : names)
        {
            arguments.push_back({name, false});
        }
        if(groups)
        {
            arguments.push_back({"groups", false});
        }
        return conv_aot::kernelSignature(arguments);
    };
    static const auto s_nchw = make(NCHW_WGRAD_POINTER_NAMES, NCHW_WGRAD_KERNARG_NAMES, false);
    static const auto s_nchwGrouped
        = make(NCHW_WGRAD_POINTER_NAMES, NCHW_WGRAD_KERNARG_NAMES, true);
    static const auto s_direct
        = make(DIRECT_WGRAD_POINTER_NAMES, DIRECT_WGRAD_KERNARG_NAMES_NATIVE, false);
    static const auto s_fold = make(FOLD_POINTER_NAMES, FOLD_KERNARG_NAMES_NATIVE, false);
    static const auto s_subsample = make(SUBSAMPLE_POINTER_NAMES, SUBSAMPLE_KERNARG_NAMES, false);
    static const auto s_split = make(PHASE_SPLIT_POINTER_NAMES, PHASE_SPLIT_KERNARG_NAMES, false);
    static const auto s_gather = make(GATHER_POINTER_NAMES, GATHER_KERNARG_NAMES, false);
    static const auto s_cast = make(CAST_POINTER_NAMES, CAST_KERNARG_NAMES, false);
    switch(kind)
    {
    case WgradKernel::CAST:
        return s_cast;
    case WgradKernel::NCHW_WGRAD:
        return grouped ? s_nchwGrouped : s_nchw;
    case WgradKernel::DIRECT_WGRAD:
        return s_direct;
    case WgradKernel::FOLD:
        return s_fold;
    case WgradKernel::SUBSAMPLE:
        return s_subsample;
    case WgradKernel::PHASE_SPLIT:
        return s_split;
    case WgradKernel::GATHER:
    default:
        return s_gather;
    }
}

struct PreparedWgradStep
{
    IngestorKernelCode code;
    WgradStep step;
};

class PreparedWgrad : public hipdnn_plugin_sdk::ingestor::PreparedDispatch
{
public:
    PreparedWgrad(WgradBinding binding,
                  WgradPlan plan,
                  std::vector<PreparedWgradStep> steps,
                  conv_nchw::Staging images,
                  std::vector<conv_nchw::PreparedTranspose> copies,
                  bool mergedCopies)
        : _binding(binding)
        , _plan(std::move(plan))
        , _steps(std::move(steps))
        , _images(std::move(images))
        , _copies(std::move(copies))
        , _mergedCopies(mergedCopies)
    {
    }

    const WgradBinding& binding() const
    {
        return _binding;
    }
    const WgradPlan& plan() const
    {
        return _plan;
    }
    const std::vector<PreparedWgradStep>& steps() const
    {
        return _steps;
    }
    /// The plane copies of a folded 3-D graph's dY and X (WgradMatch::images).
    const conv_nchw::Staging& images() const
    {
        return _images;
    }
    const std::vector<conv_nchw::PreparedTranspose>& copies() const
    {
        return _copies;
    }
    /// Whether the copies and the workspace's zero fill are one launch.
    bool mergedCopies() const
    {
        return _mergedCopies;
    }

private:
    WgradBinding _binding;
    WgradPlan _plan;
    std::vector<PreparedWgradStep> _steps;
    conv_nchw::Staging _images;
    std::vector<conv_nchw::PreparedTranspose> _copies;
    bool _mergedCopies;
};

/// The handler of one native pack: its kernels carry exactly @p launchNames (none for
/// the single-launch dense pack; conv + fold; conv + cast; subsample + conv + cast; split +
/// conv + cast + gather).
/// dW zero-fill (dense), every step and the hand-off through the workspace run on the
/// handle's stream.
class WgradDispatchHandler : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    /// Keeps references to @p engine and @p loader: both must outlive the handler (the
    /// dispatch registry keeps the handler for the process, so both engines pass function
    /// statics; never a temporary).
    WgradDispatchHandler(const NativeWgradEngine& engine,
                         const compilation::KpackKernelLoader& loader,
                         std::set<std::string> launchNames)
        : _engine(engine)
        , _loader(loader)
        , _launchNames(std::move(launchNames))
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _launchNames;
    }

    size_t
        workspaceBytes(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                       const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel) const override
    {
        const auto matched = _engine.match(context, kernel);
        // Refused together with prepare: this handler launches only plans of its launches.
        return matched && planLaunchNames(matched->plan) == _launchNames
                   ? static_cast<size_t>(matched->plan.workspaceBytes)
                   : 0;
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        prepare(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel) const override
    {
        auto matched = _engine.match(context, kernel);
        if(!matched || planLaunchNames(matched->plan) != _launchNames)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                message("graph or native NCHW kernel does not satisfy the convolution "
                        "contract of this dispatch"));
        }
        if(!_engine.bindingsMatch(bound, matched->binding))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                message("dispatch requires this graph matcher's tensor bindings"));
        }
        // The block remap of the dense steps runs on this device's XCD count.
        withDeviceXcds(matched->plan, context.deviceProperties.xcdCount);
        std::vector<PreparedWgradStep> steps;
        for(const auto& step : matched->plan.steps)
        {
            const auto& signature = wgradStepSignature(step.kernel, matched->grouped);
            auto code
                = step.launchName.empty()
                      ? buildIngestorKernelCode(_loader, context, kernel, signature)
                      : buildIngestorKernelCode(_loader,
                                                context,
                                                launchKernelDefinition(kernel, step.launchName),
                                                signature);
            code.setBlockSize(static_cast<unsigned int>(step.launch.block), 1, 1);
            code.setGridSize(static_cast<unsigned int>(step.launch.grid[0]),
                             static_cast<unsigned int>(step.launch.grid[1]),
                             static_cast<unsigned int>(step.launch.grid[2]));
            code.setSharedMemBytes(0);
            steps.push_back({std::move(code), step});
        }
        auto copies = conv_nchw::prepareTransposes(
            _loader, context, _engine.name, conv_aot::archiveOf(kernel), matched->images);
        const bool merged = conv_nchw::mergePlaneInputs(copies, matched->plan.zeroWsBytes);
        return std::make_unique<PreparedWgrad>(matched->binding,
                                               std::move(matched->plan),
                                               std::move(steps),
                                               std::move(matched->images),
                                               std::move(copies),
                                               merged);
    }

    void launch(const Handle& handle,
                const hipdnn_plugin_sdk::ingestor::PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& nativePrepared = dynamic_cast<const PreparedWgrad&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           message("requires device buffers"));
        }
        const auto& binding = nativePrepared.binding();
        const auto& plan = nativePrepared.plan();
        void* dy
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers).ptr;
        void* x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers).ptr;
        void* dw
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dw, deviceBuffers, numDeviceBuffers).ptr;
        for(const auto* ptr : {dy, x, dw})
        {
            if(ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    message("requires non-null device pointers aligned to 16 bytes"));
            }
        }
        if(!conv_wgrad_aot::bufferRangesDoNotOverlap({reinterpret_cast<uintptr_t>(dy),
                                                      reinterpret_cast<uintptr_t>(x),
                                                      reinterpret_cast<uintptr_t>(dw)},
                                                     plan.graphBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                message("requires nonoverlapping gradient, input, and weight-gradient storage"));
        }
        if(plan.workspaceBytes > 0
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                message("native NCHW requires a workspace aligned to 16 bytes"));
        }
        const auto stream = handle.getStream();
        if(!nativePrepared.copies().empty())
        {
            const std::array<void*, 3> tensors{dy, x, dw};
            if(nativePrepared.mergedCopies())
            {
                conv_nchw::launchPlaneInputs(nativePrepared.copies(),
                                             stream,
                                             tensors,
                                             workspace,
                                             static_cast<char*>(workspace) + plan.zeroWsOffset,
                                             plan.zeroWsBytes);
            }
            else
            {
                conv_nchw::launchInputTransposes(
                    nativePrepared.copies(), stream, tensors, workspace);
            }
            const auto images
                = conv_nchw::planeOperands(nativePrepared.images(), tensors, workspace);
            dy = images[0];
            x = images[1];
        }
        if(plan.zeroDw)
        {
            // The atomic dense kernels add every split's partials into dW.
            conv_aot::checkHip(
                hipMemsetAsync(dw, 0, static_cast<size_t>(plan.graphBytes[2]), stream),
                _engine.hipContext,
                "native NCHW dW zero-fill");
        }
        if(plan.zeroWsBytes > 0 && !nativePrepared.mergedCopies())
        {
            // A two-stage plan's fp32 accumulator: its conv adds every split's partials.
            conv_aot::checkHip(hipMemsetAsync(static_cast<char*>(workspace) + plan.zeroWsOffset,
                                              0,
                                              static_cast<size_t>(plan.zeroWsBytes),
                                              stream),
                               _engine.hipContext,
                               "native NCHW workspace zero-fill");
        }
        for(const auto& [code, step] : nativePrepared.steps())
        {
            std::array<void*, 3> pointers{};
            for(size_t i = 0; i < step.pointers.size(); ++i)
            {
                const auto& operand = step.pointers[i];
                switch(operand.buffer)
                {
                case WgradBuffer::DY:
                    pointers[i] = dy;
                    break;
                case WgradBuffer::X:
                    pointers[i] = x;
                    break;
                case WgradBuffer::DW:
                    pointers[i] = dw;
                    break;
                case WgradBuffer::WORKSPACE:
                default:
                    pointers[i] = static_cast<char*>(workspace) + operand.offset;
                    break;
                }
            }
            std::vector<void*> params;
            params.reserve(step.pointers.size() + step.args.size());
            for(size_t i = 0; i < step.pointers.size(); ++i)
            {
                params.push_back(static_cast<void*>(&pointers[i]));
            }
            for(const auto& value : step.args)
            {
                params.push_back(const_cast<int32_t*>(&value));
            }
            code.kernelForStream(stream).launchWithParams(stream, params.data());
        }
    }

private:
    std::string message(std::string_view text) const
    {
        return std::string(_engine.name) + " " + std::string(text);
    }

    const NativeWgradEngine& _engine;
    const compilation::KpackKernelLoader& _loader;
    std::set<std::string> _launchNames;
};

/// The handlers of the five native packs of one engine, registered under its native
/// dispatch symbols ("<prefix>.nchw_{single,fold,ts,pw_ts,stem_ts}_dispatch": the
/// bundle's <bundle>_nchw_*.udd.json).
class WgradDispatchHandlers
{
public:
    /// @p engine and @p loader must outlive the handlers (WgradDispatchHandler).
    WgradDispatchHandlers(const NativeWgradEngine& engine,
                          const compilation::KpackKernelLoader& loader)
        : _single(engine, loader, {})
        , _fold(engine, loader, {WGRAD_CONV_LAUNCH, WGRAD_FOLD_LAUNCH})
        // Two-stage (two_stage labels): the recipe's launches plus the cast. The pw: /
        // pwf: / stem: recipes ship only in this form (make_conv_nchw_native_kdp.py
        // --wgrad-two-stage on two_stage labels), so their single-stage launch sets have
        // no dispatch.
        , _ts(engine, loader, {WGRAD_CONV_LAUNCH, WGRAD_CAST_LAUNCH})
        , _pwTs(engine, loader, {WGRAD_SUBSAMPLE_LAUNCH, WGRAD_CONV_LAUNCH, WGRAD_CAST_LAUNCH})
        , _stemTs(engine,
                  loader,
                  {WGRAD_SPLIT_LAUNCH, WGRAD_CONV_LAUNCH, WGRAD_CAST_LAUNCH, WGRAD_GATHER_LAUNCH})
    {
    }

    void registerSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope,
                         std::string_view prefix) const
    {
        const std::string p(prefix);
        scope.add(p + ".nchw_single_dispatch", &_single);
        scope.add(p + ".nchw_ts_dispatch", &_ts);
        scope.add(p + ".nchw_pw_ts_dispatch", &_pwTs);
        scope.add(p + ".nchw_stem_ts_dispatch", &_stemTs);
        scope.add(p + ".nchw_fold_dispatch", &_fold);
    }

private:
    WgradDispatchHandler _single;
    WgradDispatchHandler _fold;
    WgradDispatchHandler _ts;
    WgradDispatchHandler _pwTs;
    WgradDispatchHandler _stemTs;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native
