// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"

/// @file ConvWgradAotNative.cpp
/// hipkernel:Gfx950ConvWgradAot and hipkernel:Gfx1250ConvWgradAot (one Engine each, the
/// code templated over it as ConvDgradAotNative.cpp's): shape-generic AOT instances of
/// rocKE's backward-weight (wgrad) convolution kernels. Each kernel is one rocKE wgrad
/// KernelIdentity: an implicit-GEMM tile (kernel_family 0, single- or two-stage), one of
/// the engine's direct wgrad pipelines (kernel_family 1), or one of the two helpers
/// (kernel_family 2: direct_wgrad_fold for the folded direct families, direct_wgrad_reduce
/// for a two-stage implicit-GEMM instance's Stage 2 and the fp32 copies a direct family
/// adds into) -- never matched on their own; the dispatch handler loads them beside the
/// instance that pulls them in. Mirrors rocke/library/builders/common/convolution_backward_filter.py.
///
/// The graph matcher, kernel matcher/score and dispatch handler below follow
/// ConvDgradAotNative.cpp's pattern, adapted to wgrad's tensor roles (dY NHWK + X NHWC ->
/// dW KYXC, the opposite binding from dgrad's dY+W->dX) and to ConvWgradAotGeometry.hpp's
/// plan shape (the 4th buffer slot for a two-stage Stage 1's workspace, zeroWs as well as
/// zeroDw). IntegrationGpuGfx950ConvWgrad and IntegrationGpuGfx1250ConvWgrad run them end to
/// end on a device.
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace wgrad = conv_wgrad_aot;

// The <arch>ConvWgradAotKpackModuleCache / register<Arch>ConvWgradAotSymbols /
// reset<Arch>ConvWgradAotModuleCache functions are declared in IngestorKernelCode.hpp /
// IngestorPacks.hpp (both included above) and these engines are registered in
// IngestorPacks.cpp's table and compiled in CMakeLists.txt alongside the other AOT
// engines -- no separate forward declarations needed here.

namespace
{

using conv_aot::archiveOf;
using conv_aot::dtypeName;
using conv_aot::kernelSignature;

void checkHip(hipError_t status, const char* what)
{
    conv_aot::checkHip(status, "wgrad AOT", what);
}

/// One engine this file serves: its architecture's target, its name (for messages), the
/// native symbols its descriptors name, its binding tokens and its kpack module cache.
/// problemToken carries the whole matched problem, so a kernel matcher reads it from what
/// graph_match bound instead of walking the graph again for every kernel
/// (problemTokenValues() order); it is private (`_`), since the graph features already
/// describe the problem.
struct Engine
{
    const wgrad::Target& target;
    std::string_view name;
    std::string_view graphMatcherSymbol;
    std::string_view kernelMatcherSymbol;
    std::string_view scoreSymbol;
    std::string_view dispatchSymbol;
    std::string_view dyToken;
    std::string_view xToken;
    std::string_view dwToken;
    std::string_view problemToken;
    compilation::KpackModuleCache& (*moduleCache)();
};

constexpr Engine GFX950_ENGINE{wgrad::GFX950,
                               "hipkernel:Gfx950ConvWgradAot",
                               "hipkernel.gfx950_conv_wgrad_aot.graph_match",
                               "hipkernel.gfx950_conv_wgrad_aot.kernel_match",
                               "hipkernel.gfx950_conv_wgrad_aot.score",
                               "hipkernel.gfx950_conv_wgrad_aot.dispatch",
                               "gfx950_conv_wgrad.dy.uid",
                               "gfx950_conv_wgrad.x.uid",
                               "gfx950_conv_wgrad.dw.uid",
                               "_gfx950_conv_wgrad.problem",
                               &gfx950ConvWgradAotKpackModuleCache};
constexpr Engine GFX1250_ENGINE{wgrad::GFX1250,
                                "hipkernel:Gfx1250ConvWgradAot",
                                "hipkernel.gfx1250_conv_wgrad_aot.graph_match",
                                "hipkernel.gfx1250_conv_wgrad_aot.kernel_match",
                                "hipkernel.gfx1250_conv_wgrad_aot.score",
                                "hipkernel.gfx1250_conv_wgrad_aot.dispatch",
                                "gfx1250_conv_wgrad.dy.uid",
                                "gfx1250_conv_wgrad.x.uid",
                                "gfx1250_conv_wgrad.dw.uid",
                                "_gfx1250_conv_wgrad.problem",
                                &gfx1250ConvWgradAotKpackModuleCache};
/// problemTokenValues' length: the binding (3), wgrad::Problem's 14 fields, the dtype (1).
constexpr size_t PROBLEM_TOKEN_SIZE = 18;

struct Binding
{
    int64_t dy;
    int64_t x;
    int64_t dw;
};

struct MatchedProblem
{
    Binding binding;
    wgrad::Problem problem;
    wgrad::Geometry geometry;
    data_objects::DataType dtype;
};

/// The graph contract: one ConvolutionWrwAttributes node on @p engine's architecture (at its
/// wave size) with
/// FLOAT accumulation, cross-correlation, 2-D padding that is symmetric per axis (pre ==
/// post on H and on W, enforced by conv_aot::matchBackwardConvNode: wgrad::Problem carries
/// one padding per axis, so a graph whose post padding differs would lose it). pH need not
/// equal pW; deriveGeometry/the instance's own admission decide whether the pair is servable
/// (only direct_wgrad_tiled bakes pH != pW), three distinct device tensors of
/// one 16-bit dtype in packed NHWC/NHWK/KYXC (dims [N|K, C|K, H, W] with the channel-like
/// extent always at position 1, matching conv_aot::hasPackedNhwcStrides and dgrad's own W),
/// dY NHWK, X NHWC, dW KYXC, groups = X.dims[1] / dW.dims[1] dividing dY's K. NOT YET
/// IMPLEMENTED: NCHW staging for wgrad (the fwd and dgrad packs stage NCHW operands through
/// ConvNchwTranspose.hpp); an NCHW graph is refused here and served by another engine.
std::optional<MatchedProblem> matchProblem(const Engine& engine, const MatchContext& context)
{
    const auto* node
        = conv_aot::matchBackwardConvNode<data_objects::ConvolutionWrwAttributes,
                                          data_objects::NodeAttributes::ConvolutionWrwAttributes>(
            context, engine.target.arch, engine.target.waveSize);
    if(node == nullptr)
    {
        return std::nullopt;
    }
    const auto& attributes = *node;
    const Binding binding{
        attributes.dy_tensor_uid(), attributes.x_tensor_uid(), attributes.dw_tensor_uid()};
    const auto tensors = conv_aot::packedTensorTriple(context, {binding.dy, binding.x, binding.dw});
    if(!tensors)
    {
        return std::nullopt;
    }
    const auto* dy = (*tensors)[0];
    const auto* x = (*tensors)[1];
    const auto* dw = (*tensors)[2];
    const auto* dyDims = dy->dims();
    const auto* xDims = x->dims();
    const auto* dwDims = dw->dims(); // [K, C/groups, Y, X] KYXC, channel at position 1 like
        // dgrad's W -- hasPackedNhwcStrides (ConvAotGraphPredicates
        // .hpp) fixes every one of these tensors' channel-like
        // extent at dims position 1, never position 3.
    // hipDNN carries no groups attribute: dW's own channel-per-group extent encodes it.
    const auto cpg = dwDims->Get(1);
    if(cpg <= 0 || xDims->Get(1) % cpg != 0)
    {
        return std::nullopt;
    }
    const auto groups = xDims->Get(1) / cpg;
    const wgrad::Problem problem{xDims->Get(0),
                                 xDims->Get(2),
                                 xDims->Get(3),
                                 xDims->Get(1),
                                 dwDims->Get(0),
                                 dwDims->Get(2),
                                 dwDims->Get(3),
                                 attributes.stride()->Get(0),
                                 attributes.stride()->Get(1),
                                 attributes.pre_padding()->Get(0),
                                 attributes.pre_padding()->Get(1),
                                 attributes.dilation()->Get(0),
                                 attributes.dilation()->Get(1),
                                 groups};
    const auto geometry = wgrad::deriveGeometry(problem);
    if(!geometry || dyDims->Get(0) != problem.n || dyDims->Get(1) != problem.k
       || dyDims->Get(2) != geometry->ho || dyDims->Get(3) != geometry->wo
       || dwDims->Get(1) != geometry->cpg)
    {
        return std::nullopt;
    }
    return MatchedProblem{binding, problem, *geometry, dy->data_type()};
}

/// The problem token's value: the binding, the problem in wgrad::Problem's field order, then
/// the dtype. The geometry is derived from the problem again on reading.
std::vector<int64_t> problemTokenValues(const MatchedProblem& matched)
{
    const auto& p = matched.problem;
    return {matched.binding.dy,
            matched.binding.x,
            matched.binding.dw,
            p.n,
            p.hi,
            p.wi,
            p.c,
            p.k,
            p.y,
            p.x,
            p.strideH,
            p.strideW,
            p.padH,
            p.padW,
            p.dilationH,
            p.dilationW,
            p.groups,
            static_cast<int64_t>(matched.dtype)};
}

std::optional<MatchedProblem>
    matchedFromBound(const Engine& engine, const MatchContext& context, const BoundTokens& bound)
{
    const auto it = bound.find(std::string(engine.problemToken));
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    // problemTokenValues' 18 values: the binding (3), wgrad::Problem's 14 fields, the dtype.
    if(values == nullptr || values->size() != PROBLEM_TOKEN_SIZE)
    {
        return matchProblem(engine, context);
    }
    const auto& v = *values;
    const wgrad::Problem problem{
        v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16]};
    const auto geometry = wgrad::deriveGeometry(problem);
    if(!geometry)
    {
        return std::nullopt;
    }
    return MatchedProblem{
        Binding{v[0], v[1], v[2]}, problem, *geometry, static_cast<data_objects::DataType>(v[17])};
}

template <const Engine& E>
std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchProblem(E, context);
    if(!matched)
    {
        return std::nullopt;
    }
    return BoundTokens{{std::string(E.dyToken), matched->binding.dy},
                       {std::string(E.xToken), matched->binding.x},
                       {std::string(E.dwToken), matched->binding.dw},
                       {std::string(E.problemToken), problemTokenValues(*matched)}};
}

using conv_aot::KernelMetadata;

std::optional<wgrad::AotInstance> aotInstance(const Engine& engine, const KernelDefinition& kernel)
{
    if(kernel.source.kind != KernelSourceKind::KPACK)
    {
        return std::nullopt;
    }
    return wgrad::parseAotInstance(KernelMetadata{kernel}, engine.target);
}

/// Where a helper is looked up: the same pack, the same archive, the instance's dtype, and
/// the fields that pin it down -- taps and block shape for the fold helper, the replica count
/// for the reduce helper.
struct HelperKey
{
    std::string archive;
    DescriptorId packId;
    std::string dtype;
    wgrad::DirectVariant variant;
    int64_t extra; ///< taps (fold) or reduceWsReplicas (reduce).
    int64_t foldCols = 0;
    int64_t foldSlices = 0;
    int64_t foldUnroll = 0;

    bool operator<(const HelperKey& other) const
    {
        return std::tie(archive, packId, dtype, variant, extra, foldCols, foldSlices, foldUnroll)
               < std::tie(other.archive,
                          other.packId,
                          other.dtype,
                          other.variant,
                          other.extra,
                          other.foldCols,
                          other.foldSlices,
                          other.foldUnroll);
    }
};

/// Every helper kernel the engine has loaded, filed by HelperKey (HelperRegistry.hpp,
/// the dgrad pack's own).
HelperRegistry<HelperKey>& helperRegistry()
{
    static HelperRegistry<HelperKey> s_registry;
    return s_registry;
}

HelperKey helperKey(const KernelDefinition& kernel,
                    const std::string& dtype,
                    const wgrad::DirectInstance& helper)
{
    if(helper.variant == wgrad::DirectVariant::HELPER_FOLD)
    {
        return HelperKey{archiveOf(kernel),
                         kernel.packId,
                         dtype,
                         helper.variant,
                         helper.taps,
                         helper.foldCols,
                         helper.foldSlices,
                         helper.foldUnroll};
    }
    return HelperKey{
        archiveOf(kernel), kernel.packId, dtype, helper.variant, helper.reduceWsReplicas};
}

/// The helper a plan step launches: HELPER_FOLD's taps and block shape, or HELPER_REDUCE's
/// replica count, read off the MAIN instance (the fold/reduce knobs the main instance's own
/// fields imply -- see ConvWgradAotGeometry.hpp's directPlan/implicitTwoStagePlan, which size
/// the workspace from exactly these same fields) rather than from the step itself, which
/// carries no knobs.
std::optional<KernelDefinition> findHelper(const KernelDefinition& kernel,
                                           const std::string& dtype,
                                           wgrad::PlanKernel step,
                                           const wgrad::HelperExtras& extras)
{
    switch(step)
    {
    case wgrad::PlanKernel::HELPER_FOLD:
        return helperRegistry().find(HelperKey{archiveOf(kernel),
                                               kernel.packId,
                                               dtype,
                                               wgrad::DirectVariant::HELPER_FOLD,
                                               extras.taps,
                                               extras.fold.cols,
                                               extras.fold.slices,
                                               extras.fold.unroll});
    case wgrad::PlanKernel::HELPER_REDUCE:
        return helperRegistry().find(HelperKey{archiveOf(kernel),
                                               kernel.packId,
                                               dtype,
                                               wgrad::DirectVariant::HELPER_REDUCE,
                                               extras.reduceWsReplicas});
    case wgrad::PlanKernel::SELF:
    default:
        return std::nullopt;
    }
}

struct AotPrepared
{
    std::optional<wgrad::AotInstance> instance;
};

AotPrepared decodeAot(const Engine& engine, const KernelDefinition& kernel)
{
    return AotPrepared{aotInstance(engine, kernel)};
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: runs once per kernel
/// when the engine loads. Also files each helper kernel for the main instances to find.
template <const Engine& E>
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        auto prepared = std::make_shared<const AotPrepared>(decodeAot(E, kernel));
        const auto& instance = prepared->instance;
        if(instance && instance->isHelper() && instance->direct
           && (instance->dtype == "fp16" || instance->dtype == "bf16"))
        {
            helperRegistry().add(helperKey(kernel, instance->dtype, *instance->direct), kernel);
        }
        return prepared;
    }
    catch(...)
    {
        return nullptr;
    }
}

template <const Engine& E>
const AotPrepared& preparedOf(const KernelDefinition& kernel, AotPrepared& scratch)
{
    if(kernel.preparedBy == &aotPrepare<E> && kernel.prepared != nullptr)
    {
        return *static_cast<const AotPrepared*>(kernel.prepared.get());
    }
    scratch = decodeAot(E, kernel);
    return scratch;
}

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch
/// contract that computes it, with every helper its steps need present in its pack.
template <const Engine& E>
std::optional<wgrad::Plan> aotKernelPlan(const MatchedProblem& matched,
                                         const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf<E>(kernel, scratch);
    if(!prepared.instance || prepared.instance->dtype != dtypeName(matched.dtype))
    {
        return std::nullopt;
    }
    auto plan = wgrad::instancePlan(matched.problem, *prepared.instance);
    if(!plan)
    {
        return std::nullopt;
    }
    const auto extras = wgrad::helperExtras(matched.problem, *prepared.instance);
    for(const auto& step : plan->steps)
    {
        if(step.kernel != wgrad::PlanKernel::SELF
           && !findHelper(kernel, prepared.instance->dtype, step.kernel, extras))
        {
            return std::nullopt;
        }
    }
    return plan;
}

template <const Engine& E>
bool aotKernelMatches(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    const auto matched = matchedFromBound(E, context, bound);
    return matched && aotKernelPlan<E>(*matched, kernel).has_value();
}

template <const Engine& E>
double
    aotScore(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    // Deterministic fallback only; a trained ranker replaces it. Only kernels the matcher
    // admitted are scored, so a refusal ranks last.
    const auto matched = matchedFromBound(E, context, bound);
    if(!matched)
    {
        return -1.0;
    }
    const auto plan = aotKernelPlan<E>(*matched, kernel);
    if(!plan)
    {
        return -1.0;
    }
    AotPrepared scratch;
    return wgrad::planScore(*preparedOf<E>(kernel, scratch).instance, *plan);
}

std::string engineMessage(const Engine& engine, std::string_view message)
{
    return std::string(engine.name) + " " + std::string(message);
}

void requireBindings(const Engine& engine, const BoundTokens& bound, const Binding& binding)
{
    if(tryGetBoundInt(bound, engine.dyToken) != std::optional<int64_t>(binding.dy)
       || tryGetBoundInt(bound, engine.xToken) != std::optional<int64_t>(binding.x)
       || tryGetBoundInt(bound, engine.dwToken) != std::optional<int64_t>(binding.dw))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            engineMessage(engine, "dispatch requires this graph matcher's tensor bindings"));
    }
}

/// The signature of @p abi as KernelArguments (wgrad::stepArguments, laid out by
/// kernelSignature).
std::vector<KernelArgument> buildStepSignature(wgrad::Abi abi)
{
    std::vector<conv_aot::ArgumentSpec> arguments;
    for(const auto& argument : wgrad::stepArguments(abi))
    {
        arguments.push_back({argument.name, argument.pointer});
    }
    return kernelSignature(arguments);
}

const std::vector<KernelArgument>& stepSignature(wgrad::Abi abi)
{
    static const auto s_implicit = buildStepSignature(wgrad::Abi::IMPLICIT);
    static const auto s_implicitTwoStage = buildStepSignature(wgrad::Abi::IMPLICIT_TWO_STAGE);
    static const auto s_direct = buildStepSignature(wgrad::Abi::DIRECT_WGRAD);
    static const auto s_fold = buildStepSignature(wgrad::Abi::FOLD);
    static const auto s_reduce = buildStepSignature(wgrad::Abi::WGRAD_REDUCE);
    switch(abi)
    {
    case wgrad::Abi::IMPLICIT:
        return s_implicit;
    case wgrad::Abi::IMPLICIT_TWO_STAGE:
        return s_implicitTwoStage;
    case wgrad::Abi::DIRECT_WGRAD:
        return s_direct;
    case wgrad::Abi::FOLD:
        return s_fold;
    case wgrad::Abi::WGRAD_REDUCE:
    default:
        return s_reduce;
    }
}

IngestorKernelCode loadKernel(const compilation::KpackKernelLoader& loader,
                              const MatchContext& context,
                              const KernelDefinition& kernel,
                              const wgrad::Step& step)
{
    return conv_aot::loadStepKernel(loader, context, kernel, step, stepSignature(step.abi));
}

struct PreparedStep
{
    IngestorKernelCode code;
    wgrad::Step step;
};

class PreparedConvWgrad : public PreparedDispatch
{
public:
    PreparedConvWgrad(Binding binding,
                      std::array<int64_t, 3> bytes,
                      std::vector<PreparedStep> steps,
                      std::vector<wgrad::Workspace> workspaces,
                      bool zeroDw,
                      bool zeroWs)
        : _binding(binding)
        , _bytes(bytes)
        , _steps(std::move(steps))
        , _workspaces(std::move(workspaces))
        , _zeroDw(zeroDw)
        , _zeroWs(zeroWs)
    {
    }

    const Binding& binding() const
    {
        return _binding;
    }
    /// dY, X, dW storage sizes in bytes (dW at its real, native-dtype width -- the graph
    /// tensor's own size, never the fp32 scratch a folded/two-stage instance uses).
    const std::array<int64_t, 3>& bytes() const
    {
        return _bytes;
    }
    const std::vector<PreparedStep>& steps() const
    {
        return _steps;
    }
    const std::vector<wgrad::Workspace>& workspaces() const
    {
        return _workspaces;
    }
    bool zeroDw() const
    {
        return _zeroDw;
    }
    bool zeroWs() const
    {
        return _zeroWs;
    }

private:
    Binding _binding;
    std::array<int64_t, 3> _bytes;
    std::vector<PreparedStep> _steps;
    std::vector<wgrad::Workspace> _workspaces;
    bool _zeroDw;
    bool _zeroWs;
};

template <const Engine& E>
class ConvWgradDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit ConvWgradDispatchHandler(const compilation::KpackKernelLoader& loader)
        : _loader(loader)
    {
    }

    /// The plan's caller workspace: the two-stage f32 scratch, or a folded direct family's
    /// partial-slot scratch; none for a single-kernel direct/implicit instance. A kernel the
    /// graph does not admit needs none: prepare() refuses it. Both functions take the plan
    /// from the same aotKernelPlan call on the same context, so the workspace sized here is
    /// the one prepare() launches with and a kernel one refuses the other refuses too.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(E, context);
        const auto plan = matched ? aotKernelPlan<E>(*matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->workspaceBytes()) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(E, context);
        auto plan = matched ? aotKernelPlan<E>(*matched, kernel) : std::nullopt;
        if(!plan)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(
                    E, "graph or packaged kernel does not satisfy the convolution contract"));
        }
        requireBindings(E, bound, matched->binding);
        AotPrepared scratch;
        const auto& prepared = preparedOf<E>(kernel, scratch);
        const auto extras = wgrad::helperExtras(matched->problem, *prepared.instance);
        std::vector<PreparedStep> steps;
        for(auto& step : plan->steps)
        {
            if(step.kernel == wgrad::PlanKernel::SELF)
            {
                steps.push_back({loadKernel(_loader, context, kernel, step), std::move(step)});
                continue;
            }
            const auto helper = findHelper(kernel, prepared.instance->dtype, step.kernel, extras);
            if(!helper)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E, "instance has no fold/reduce helper in its pack"));
            }
            steps.push_back({loadKernel(_loader, context, *helper, step), std::move(step)});
        }
        // dW's real (native-dtype) tensor bytes -- dwBytes = 2, never the fp32 scratch
        // width a folded/two-stage instance's workspace uses.
        const auto bytes = wgrad::tensorBytes(matched->problem, matched->geometry, 2);
        return std::make_unique<PreparedConvWgrad>(matched->binding,
                                                   bytes,
                                                   std::move(steps),
                                                   plan->workspaces,
                                                   plan->zeroDw,
                                                   plan->zeroWs);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& wgradPrepared = dynamic_cast<const PreparedConvWgrad&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, engineMessage(E, "requires device buffers"));
        }
        const auto& binding = wgradPrepared.binding();
        void* dy
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers).ptr;
        void* x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers).ptr;
        void* dw
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dw, deviceBuffers, numDeviceBuffers).ptr;
        const auto& bytes = wgradPrepared.bytes();
        const auto& workspaces = wgradPrepared.workspaces();
        int64_t workspaceBytes = 0;
        for(const auto& entry : workspaces)
        {
            workspaceBytes = std::max(workspaceBytes, entry.offset + entry.bytes);
        }
        if(const auto error = wgrad::launchBuffersError({reinterpret_cast<uintptr_t>(dy),
                                                         reinterpret_cast<uintptr_t>(x),
                                                         reinterpret_cast<uintptr_t>(dw)},
                                                        bytes,
                                                        !workspaces.empty(),
                                                        reinterpret_cast<uintptr_t>(workspace),
                                                        workspaceBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           engineMessage(E, *error));
        }
        const auto region = [&](wgrad::Buffer name) -> std::pair<char*, int64_t> {
            switch(name)
            {
            case wgrad::Buffer::DY:
                return {static_cast<char*>(dy), bytes[0]};
            case wgrad::Buffer::X:
                return {static_cast<char*>(x), bytes[1]};
            case wgrad::Buffer::DW:
                return {static_cast<char*>(dw), bytes[2]};
            default:
                break;
            }
            for(const auto& entry : workspaces)
            {
                if(entry.name == name)
                {
                    return {static_cast<char*>(workspace) + entry.offset, entry.bytes};
                }
            }
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                engineMessage(E, "plan binds a buffer it does not lay out"));
        };
        const auto stream = handle.getStream();
        // Exactly one of zeroDw / zeroWs is ever set (never both): a split implicit instance
        // atomic-adds into dW directly (zeroDw); a two-stage instance's Stage 1, and a direct
        // instance writing fp32 dW, add into the workspace instead, which the reduce helper
        // then folds or casts and writes dW whole (zeroWs); a folded direct instance's fold
        // step also writes dW whole (neither flag set).
        if(wgradPrepared.zeroDw())
        {
            checkHip(hipMemsetAsync(dw, 0, static_cast<size_t>(bytes[2]), stream), "dW zero-fill");
        }
        if(wgradPrepared.zeroWs())
        {
            const auto& steps = wgradPrepared.steps();
            if(!steps.empty())
            {
                const auto [wsBase, wsBytes] = region(wgrad::Buffer::WS);
                checkHip(hipMemsetAsync(wsBase, 0, static_cast<size_t>(wsBytes), stream),
                         "workspace zero-fill");
            }
        }
        for(const auto& [code, step] : wgradPrepared.steps())
        {
            std::array<void*, 4> pointers{};
            std::array<int32_t, 4> sizes{};
            for(size_t i = 0; i < step.buffers.size(); ++i)
            {
                if(step.buffers[i] == wgrad::Buffer::NONE)
                {
                    continue;
                }
                auto [base, size] = region(step.buffers[i]);
                pointers[i] = base;
                sizes[i] = static_cast<int32_t>(size);
            }
            std::vector<void*> params;
            switch(step.abi)
            {
            case wgrad::Abi::FOLD:
                // (A=ws*, D=dw*, A_bytes, D_bytes) then parts, channels.
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(&pointers[2]),
                          static_cast<void*>(sizes.data()),
                          static_cast<void*>(&sizes[2])};
                break;
            case wgrad::Abi::WGRAD_REDUCE:
                // (ws_ptr*, dw_ptr*) then wg_M, wg_N, ws_bytes, dw_bytes, groups.
                params = {static_cast<void*>(pointers.data()), static_cast<void*>(&pointers[2])};
                break;
            default:
                // IMPLICIT, DIRECT_WGRAD and IMPLICIT_TWO_STAGE: (dY*, X*, dW*, dY_bytes,
                // X_bytes, dW_bytes, ...). For IMPLICIT_TWO_STAGE the 4th
                // (WS) buffer slot is bound as ws_ptr immediately before ws_bytes, which
                // already rides in step.values at the right position (ConvWgradAotGeometry.hpp's
                // kernargs omit ws_ptr from values precisely because it binds here).
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(&pointers[1]),
                          static_cast<void*>(&pointers[2]),
                          static_cast<void*>(sizes.data()),
                          static_cast<void*>(&sizes[1]),
                          static_cast<void*>(&sizes[2])};
                break;
            }
            for(const auto& value : step.values)
            {
                params.push_back(const_cast<int32_t*>(&value));
            }
            if(step.abi == wgrad::Abi::IMPLICIT_TWO_STAGE)
            {
                // ws_ptr itself: conv_abi.py's _wgrad_arg_names places
                // (ws_ptr, ws_bytes) immediately before the trailing (ks, ks_count)
                // pair, not right after the 6 fixed operand params -- dims/wg_M,N,K/
                // strides/magic-numbers/grid all come first. step.values already
                // carries ws_bytes (and ks, ks_count) at the right position, with
                // ws_ptr itself omitted (it is a pointer, bound here, not a plain
                // i32 value); insert it 3 slots from the end, i.e. immediately
                // before ws_bytes.
                params.insert(params.end() - 3, static_cast<void*>(&pointers[3]));
            }
            code.kernelForStream(stream).launchWithParams(stream, params.data());
        }
    }

private:
    const compilation::KpackKernelLoader& _loader;
};

template <const Engine& E>
const ConvWgradDispatchHandler<E>& dispatchHandler()
{
    // The registries retain non-owning pointers; both dependencies live for the process,
    // including across provider handle destruction and recreation.
    static const compilation::KpackKernelLoader s_loader(E.moduleCache());
    static const ConvWgradDispatchHandler<E> s_handler(s_loader);
    return s_handler;
}

template <const Engine& E>
void registerSymbols(SymbolScope<Handle>& scope)
{
    // No CandidateFilterFn: the catalog is small, so every serving instance is a candidate
    // and the ranker chooses.
    scope.add(std::string(E.graphMatcherSymbol), &graphMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotKernelMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotPrepare<E>);
    scope.add(std::string(E.scoreSymbol), &aotScore<E>);
    scope.add(std::string(E.dispatchSymbol), &dispatchHandler<E>());
}

} // namespace

compilation::KpackModuleCache& gfx950ConvWgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx1250ConvWgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx950ConvWgradAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX950_ENGINE>(scope);
}

void registerGfx1250ConvWgradAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX1250_ENGINE>(scope);
}

void resetGfx950ConvWgradAotModuleCache()
{
    gfx950ConvWgradAotKpackModuleCache().clear();
}

void resetGfx1250ConvWgradAotModuleCache()
{
    gfx1250ConvWgradAotKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
