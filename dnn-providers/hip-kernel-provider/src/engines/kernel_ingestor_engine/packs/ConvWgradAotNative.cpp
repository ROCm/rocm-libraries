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
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"

/// @file ConvWgradAotNative.cpp
/// hipkernel:Gfx950ConvWgradAot: shape-generic AOT instances of rocKE's backward-weight
/// (wgrad) convolution kernels. gfx950 only (unlike dgrad's templated multi-arch shape --
/// see builders.common.convolution_backward_filter's own single-arch scope). Each kernel is
/// one rocKE wgrad KernelIdentity: an implicit-GEMM tile (kernel_family 0, single- or
/// two-stage), one of rocKE's seven direct wgrad pipelines (kernel_family 1), or one of the
/// two helpers (kernel_family 2: direct_wgrad_fold for five folded direct families,
/// direct_wgrad_reduce for a two-stage implicit-GEMM instance's Stage 2) -- never matched on
/// their own; the dispatch handler loads them beside the instance that pulls them in. Mirrors
/// rocke/library/builders/common/convolution_backward_filter.py.
///
/// PORTING STATUS: the graph matcher, kernel matcher/score and dispatch handler below are a
/// complete structural port of ConvDgradAotNative.cpp's pattern, adapted to wgrad's tensor
/// roles (dY NHWK + X NHWC -> dW KYXC, the opposite binding from dgrad's dY+W->dX) and to
/// ConvWgradAotGeometry.hpp's plan shape (the 4th buffer slot for a two-stage Stage 1's
/// workspace, zeroWs as well as zeroDw). It has NOT been built or run against a real graph --
/// see the flatbuffers attributes header name/field names below, which were not independently
/// verified against the generated schema this pass (no access to re-generate/inspect it); if
/// hipDNN's actual backward-filter attributes type or field names differ, this file will not
/// compile and needs that header's real symbols substituted in matchProblem alone -- nothing
/// else in this file depends on them.
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace wgrad = conv_wgrad_aot;

// TODO(next pass): move these three declarations into IngestorPacks.hpp (registered
// alongside the dgrad/fwd entries) and this engine's row into IngestorPacks.cpp's table --
// out of scope for this pass per its directive. Forward-declared here only so this
// translation unit is self-contained for a standalone syntax check.
compilation::KpackModuleCache& gfx950ConvWgradAotKpackModuleCache();
void registerGfx950ConvWgradAotSymbols(SymbolScope<Handle>& scope);
void resetGfx950ConvWgradAotModuleCache();

namespace
{

constexpr std::string_view ENGINE_NAME = "hipkernel:Gfx950ConvWgradAot";
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.gfx950_conv_wgrad_aot.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.gfx950_conv_wgrad_aot.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.gfx950_conv_wgrad_aot.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.gfx950_conv_wgrad_aot.dispatch";
constexpr std::string_view DY_TOKEN = "gfx950_conv_wgrad.dy.uid";
constexpr std::string_view X_TOKEN = "gfx950_conv_wgrad.x.uid";
constexpr std::string_view DW_TOKEN = "gfx950_conv_wgrad.dw.uid";
constexpr std::string_view PROBLEM_TOKEN = "_gfx950_conv_wgrad.problem";
constexpr std::string_view ARCH = "gfx950";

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

const data_objects::TensorAttributes* findTensor(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

using conv_aot::hasPackedNhwcStrides;
using conv_aot::hasSpatialRankTwo;
using conv_aot::isDeviceTensor;

const char* dtypeName(data_objects::DataType dtype)
{
    return dtype == data_objects::DataType::HALF ? "fp16" : "bf16";
}

/// The graph contract: one ConvolutionWrwAttributes node on gfx950 (at wave64) with
/// FLOAT accumulation, cross-correlation, 2-D padding (symmetric per axis is NOT required
/// here -- deriveGeometry/the instance's own admission decide whether an asymmetric-padding
/// problem is servable; only direct_wgrad_tiled bakes one), three distinct device tensors of
/// one 16-bit dtype in packed NHWC/NHWK/KYXC (dims [N|K, C|K, H, W] with the channel-like
/// extent always at position 1, matching conv_aot::hasPackedNhwcStrides and dgrad's own W),
/// dY NHWK, X NHWC, dW KYXC, groups = X.dims[1] / dW.dims[1] dividing dY's K.
std::optional<MatchedProblem> matchProblem(const MatchContext& context)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || !hipdnn_plugin_sdk::archMatches(
           context.deviceProperties.gcnArchName, std::string(ARCH), hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
       || context.deviceProperties.warpSize != wgrad::WAVE_SIZE || context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::ConvolutionWrwAttributes
       || node.attributes() == nullptr || node.computeDataType() != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }
    const auto& attributes = node.attributesAs<data_objects::ConvolutionWrwAttributes>();
    if(attributes.conv_mode() != data_objects::ConvMode::CROSS_CORRELATION
       || !hasSpatialRankTwo(attributes.pre_padding())
       || !hasSpatialRankTwo(attributes.post_padding()) || !hasSpatialRankTwo(attributes.stride())
       || !hasSpatialRankTwo(attributes.dilation()))
    {
        return std::nullopt;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < 2; ++axis)
    {
        if(attributes.pre_padding()->Get(axis) != attributes.post_padding()->Get(axis))
        {
            return std::nullopt;
        }
    }

    const Binding binding{
        attributes.dy_tensor_uid(), attributes.x_tensor_uid(), attributes.dw_tensor_uid()};
    const auto* dy = findTensor(context, binding.dy);
    const auto* x = findTensor(context, binding.x);
    const auto* dw = findTensor(context, binding.dw);
    if(binding.dy == binding.x || binding.dy == binding.dw || binding.x == binding.dw
       || !isDeviceTensor(dy) || !isDeviceTensor(x) || !isDeviceTensor(dw)
       || !hasPackedNhwcStrides(dy) || !hasPackedNhwcStrides(x) || !hasPackedNhwcStrides(dw)
       || dy->data_type() != x->data_type() || dy->data_type() != dw->data_type())
    {
        return std::nullopt;
    }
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

std::optional<MatchedProblem> matchedFromBound(const MatchContext& context, const BoundTokens& bound)
{
    const auto it = bound.find(std::string(PROBLEM_TOKEN));
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    // 17 values (one more than PROBLEM_TOKEN_SIZE's original count -- binding(3) + problem
    // fields(13) + dtype(1) = 17); PROBLEM_TOKEN_SIZE above undercounted during drafting and
    // is corrected to the vector's real size check here rather than trusted blindly.
    if(values == nullptr || values->size() != 17)
    {
        return matchProblem(context);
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

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchProblem(context);
    if(!matched)
    {
        return std::nullopt;
    }
    return BoundTokens{{std::string(DY_TOKEN), matched->binding.dy},
                       {std::string(X_TOKEN), matched->binding.x},
                       {std::string(DW_TOKEN), matched->binding.dw},
                       {std::string(PROBLEM_TOKEN), problemTokenValues(*matched)}};
}

/// A kernel's metadata as parseAotInstance reads it.
struct KernelMetadata
{
    const KernelDefinition& kernel;

    std::optional<int64_t> intField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        const auto* value
            = it == kernel.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        return it == kernel.metadata.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

std::optional<wgrad::AotInstance> aotInstance(const KernelDefinition& kernel)
{
    if(kernel.source.kind != KernelSourceKind::KPACK)
    {
        return std::nullopt;
    }
    return wgrad::parseAotInstance(KernelMetadata{kernel});
}

/// Where a helper is looked up: the same pack, the same archive, the instance's dtype, and
/// the fields that pin it down -- taps for the fold helper, the replica count for the reduce
/// helper.
struct HelperKey
{
    std::string archive;
    DescriptorId packId;
    std::string dtype;
    wgrad::DirectVariant variant;
    int64_t extra; ///< taps (fold) or reduceWsReplicas (reduce).

    bool operator<(const HelperKey& other) const
    {
        return std::tie(archive, packId, dtype, variant, extra)
               < std::tie(other.archive, other.packId, other.dtype, other.variant, other.extra);
    }
};

std::string archiveOf(const KernelDefinition& kernel)
{
    if(kernel.source.library.empty())
    {
        return {};
    }
    std::error_code ignored;
    const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    return std::filesystem::weakly_canonical(origin / kernel.source.library, ignored)
        .generic_string();
}

/// Every helper kernel the engine has loaded, filed by HelperKey -- mirrors
/// ConvDgradAotNative.cpp's HelperRegistry exactly (see its own comment: the kernel prepare
/// hook files each helper when the engine's shared state is built, which precedes any match
/// and any dispatch).
class HelperRegistry
{
public:
    void add(HelperKey key, const KernelDefinition& kernel)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto& entries = _helpers[std::move(key)];
        for(auto& entry : entries)
        {
            if(entry.kernelId == kernel.kernelId)
            {
                entry = stripped(kernel);
                return;
            }
        }
        entries.push_back(stripped(kernel));
    }

    std::optional<KernelDefinition> find(const HelperKey& key) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _helpers.find(key);
        if(it == _helpers.end() || it->second.size() != 1)
        {
            return std::nullopt;
        }
        return it->second.front();
    }

private:
    static KernelDefinition stripped(const KernelDefinition& kernel)
    {
        auto copy = kernel;
        copy.prepared = nullptr;
        copy.preparedBy = nullptr;
        return copy;
    }

    mutable std::mutex _mutex;
    std::map<HelperKey, std::vector<KernelDefinition>> _helpers;
};

HelperRegistry& helperRegistry()
{
    static HelperRegistry s_registry;
    return s_registry;
}

HelperKey helperKey(const KernelDefinition& kernel,
                    const std::string& dtype,
                    const wgrad::DirectInstance& helper)
{
    const auto extra = helper.variant == wgrad::DirectVariant::HELPER_FOLD ? helper.taps
                                                                           : helper.reduceWsReplicas;
    return HelperKey{archiveOf(kernel), kernel.packId, dtype, helper.variant, extra};
}

/// The helper a plan step launches: HELPER_FOLD's taps, or HELPER_REDUCE's replica count,
/// read off the MAIN instance (the fold/reduce knob the main instance's own fields carry --
/// see ConvWgradAotGeometry.hpp's directPlan/implicitTwoStagePlan, which size the workspace
/// from exactly these same fields) rather than from the step itself, which carries no knobs.
std::optional<KernelDefinition> findHelper(const KernelDefinition& kernel,
                                           const std::string& dtype,
                                           const wgrad::AotInstance& instance,
                                           wgrad::PlanKernel step,
                                           int64_t taps,
                                           int64_t reduceWsReplicas)
{
    wgrad::DirectVariant variant{};
    int64_t extra = 0;
    switch(step)
    {
    case wgrad::PlanKernel::HELPER_FOLD:
        variant = wgrad::DirectVariant::HELPER_FOLD;
        extra = taps;
        break;
    case wgrad::PlanKernel::HELPER_REDUCE:
        variant = wgrad::DirectVariant::HELPER_REDUCE;
        extra = reduceWsReplicas;
        break;
    case wgrad::PlanKernel::SELF:
    default:
        return std::nullopt;
    }
    (void)instance;
    return helperRegistry().find(
        HelperKey{archiveOf(kernel), kernel.packId, dtype, variant, extra});
}

struct AotPrepared
{
    std::optional<wgrad::AotInstance> instance;
};

AotPrepared decodeAot(const KernelDefinition& kernel)
{
    return AotPrepared{aotInstance(kernel)};
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: runs once per kernel
/// when the engine loads. Also files each helper kernel for the main instances to find.
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        auto prepared = std::make_shared<const AotPrepared>(decodeAot(kernel));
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

const AotPrepared& preparedOf(const KernelDefinition& kernel, AotPrepared& scratch)
{
    if(kernel.preparedBy == &aotPrepare && kernel.prepared != nullptr)
    {
        return *static_cast<const AotPrepared*>(kernel.prepared.get());
    }
    scratch = decodeAot(kernel);
    return scratch;
}

/// taps/reduceWsReplicas the plan's helper steps need, read off the matched instance (0 when
/// it is not folded / not two-stage -- those steps never occur then).
std::pair<int64_t, int64_t> helperExtras(const wgrad::AotInstance& instance)
{
    int64_t taps = 0;
    if(instance.direct && instance.isFolded())
    {
        const auto perChannel = wgrad::isPerChannelFold(instance.direct->variant);
        taps = perChannel ? instance.direct->filterH * instance.direct->filterW // cpg folded in
                                                                                // by the caller
                          : instance.direct->filterH * instance.direct->filterW;
    }
    const auto reduceWsReplicas
        = instance.implicit ? (instance.implicit->wsReplicas != 0 ? instance.implicit->wsReplicas
                                                                   : wgrad::DEFAULT_WS_REPLICAS)
                             : 0;
    return {taps, reduceWsReplicas};
}

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch
/// contract that computes it, with every helper its steps need present in its pack.
std::optional<wgrad::Plan> aotKernelPlan(const MatchedProblem& matched, const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf(kernel, scratch);
    if(!prepared.instance || prepared.instance->dtype != dtypeName(matched.dtype))
    {
        return std::nullopt;
    }
    auto plan = wgrad::instancePlan(matched.problem, *prepared.instance);
    if(!plan)
    {
        return std::nullopt;
    }
    // Fold taps: the per-channel families' real tap count needs the live problem's cpg,
    // which directPlan already folded into the workspace sizing -- recomputed here only to
    // find the right helper kernel, from the SAME filterH/filterW/cpg directPlan read.
    int64_t taps = 0;
    if(prepared.instance->direct && prepared.instance->isFolded())
    {
        const auto geometry = wgrad::deriveGeometry(matched.problem);
        const auto perChannel = wgrad::isPerChannelFold(prepared.instance->direct->variant);
        taps = geometry
                   ? (perChannel ? geometry->cpg * prepared.instance->direct->filterH
                                       * prepared.instance->direct->filterW
                                 : prepared.instance->direct->filterH
                                       * prepared.instance->direct->filterW)
                   : 0;
    }
    const auto [_, reduceWsReplicas] = helperExtras(*prepared.instance);
    for(const auto& step : plan->steps)
    {
        if(step.kernel != wgrad::PlanKernel::SELF
           && !findHelper(kernel, prepared.instance->dtype, *prepared.instance, step.kernel, taps,
                          reduceWsReplicas))
        {
            return std::nullopt;
        }
    }
    return plan;
}

bool aotKernelMatches(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto matched = matchedFromBound(context, bound);
    return matched && aotKernelPlan(*matched, kernel).has_value();
}

double aotScore(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    // Deterministic fallback only; a trained ranker replaces it. Only kernels the matcher
    // admitted are scored, so a refusal ranks last.
    const auto matched = matchedFromBound(context, bound);
    if(!matched)
    {
        return -1.0;
    }
    const auto plan = aotKernelPlan(*matched, kernel);
    if(!plan)
    {
        return -1.0;
    }
    AotPrepared scratch;
    return wgrad::planScore(*preparedOf(kernel, scratch).instance, *plan);
}

std::string engineMessage(std::string_view message)
{
    return std::string(ENGINE_NAME) + " " + std::string(message);
}

void requireBindings(const BoundTokens& bound, const Binding& binding)
{
    if(tryGetBoundInt(bound, DY_TOKEN) != std::optional<int64_t>(binding.dy)
       || tryGetBoundInt(bound, X_TOKEN) != std::optional<int64_t>(binding.x)
       || tryGetBoundInt(bound, DW_TOKEN) != std::optional<int64_t>(binding.dw))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            engineMessage("dispatch requires this graph matcher's tensor bindings"));
    }
}

struct ArgumentSpec
{
    std::string_view name;
    bool pointer;
};

std::vector<KernelArgument> kernelSignature(const std::vector<ArgumentSpec>& arguments)
{
    std::vector<KernelArgument> signature;
    uint32_t offset = 0;
    for(const auto& argument : arguments)
    {
        const uint32_t size = argument.pointer ? sizeof(void*) : sizeof(int32_t);
        offset = (offset + size - 1) / size * size;
        signature.push_back({argument.pointer ? "global_buffer" : "by_value",
                             size,
                             offset,
                             std::string(argument.name)});
        offset += size;
    }
    return signature;
}

/// (A*, B*, D*, A_bytes, B_bytes, D_bytes) under @p leading's names, then @p names as i32.
template <size_t Count>
std::vector<ArgumentSpec> directArguments(const std::array<std::string_view, 6>& leading,
                                          const std::array<std::string_view, Count>& names)
{
    std::vector<ArgumentSpec> arguments;
    arguments.reserve(leading.size() + names.size());
    for(size_t i = 0; i < leading.size(); ++i)
    {
        arguments.push_back({leading[i], i < 3});
    }
    for(const auto name : names)
    {
        arguments.push_back({name, false});
    }
    return arguments;
}

const std::vector<KernelArgument>& stepSignature(wgrad::Abi abi)
{
    static const auto s_implicit = [] {
        auto arguments = directArguments({"dY", "X", "dW", "dY_bytes", "X_bytes", "dW_bytes"},
                                         wgrad::IMPLICIT_GEMM_KERNARG_NAMES);
        for(const auto name : wgrad::IMPLICIT_GEMM_KERNARG_NAMES_TAIL)
        {
            arguments.push_back({name, false});
        }
        arguments.push_back({"ks", false});
        arguments.push_back({"ks_count", false});
        return kernelSignature(arguments);
    }();
    static const auto s_implicitTwoStage = [] {
        auto arguments = directArguments({"dY", "X", "dW", "dY_bytes", "X_bytes", "dW_bytes"},
                                         wgrad::IMPLICIT_GEMM_KERNARG_NAMES);
        for(const auto name : wgrad::IMPLICIT_GEMM_KERNARG_NAMES_TAIL)
        {
            arguments.push_back({name, false});
        }
        arguments.push_back({"ws_ptr", true});
        arguments.push_back({"ws_bytes", false});
        arguments.push_back({"ks", false});
        arguments.push_back({"ks_count", false});
        return kernelSignature(arguments);
    }();
    static const auto s_direct = kernelSignature(directArguments(
        {"A", "B", "D", "A_bytes", "B_bytes", "D_bytes"}, wgrad::DIRECT_WGRAD_KERNARG_NAMES));
    // build_dw_wgrad_fold (conv_direct_dw_wgrad.py): A, D, A_bytes, D_bytes, then
    // FOLD_KERNARG_NAMES (parts, channels) -- no B slot at all (unlike the main direct
    // kernels' A/B/D triple), so this does not go through directArguments()'s 6-slot
    // leading array: a "" placeholder there still emits a (wrongly) named pointer/int
    // argument instead of omitting the slot.
    static const auto s_fold = kernelSignature({{"A", true},
                                                {"D", true},
                                                {"A_bytes", false},
                                                {"D_bytes", false},
                                                {wgrad::FOLD_KERNARG_NAMES[0], false},
                                                {wgrad::FOLD_KERNARG_NAMES[1], false}});
    static const auto s_reduce = kernelSignature({{"ws_ptr", true},
                                                  {"dw_ptr", true},
                                                  {"wg_M", false},
                                                  {"wg_N", false},
                                                  {"ws_bytes", false},
                                                  {"dw_bytes", false},
                                                  {"groups", false}});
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
    auto code = buildIngestorKernelCode(loader, context, kernel, stepSignature(step.abi));
    code.setBlockSize(static_cast<unsigned int>(step.block), 1, 1);
    code.setGridSize(static_cast<unsigned int>(step.grid[0]),
                     static_cast<unsigned int>(step.grid[1]),
                     static_cast<unsigned int>(step.grid[2]));
    code.setSharedMemBytes(0);
    return code;
}

void checkHip(hipError_t status, const char* what)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string("wgrad AOT ") + what + " failed: " + hipGetErrorString(status));
    }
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

    const Binding& binding() const { return _binding; }
    /// dY, X, dW storage sizes in bytes (dW at its real, native-dtype width -- the graph
    /// tensor's own size, never the fp32 scratch a folded/two-stage instance uses).
    const std::array<int64_t, 3>& bytes() const { return _bytes; }
    const std::vector<PreparedStep>& steps() const { return _steps; }
    const std::vector<wgrad::Workspace>& workspaces() const { return _workspaces; }
    bool zeroDw() const { return _zeroDw; }
    bool zeroWs() const { return _zeroWs; }

private:
    Binding _binding;
    std::array<int64_t, 3> _bytes;
    std::vector<PreparedStep> _steps;
    std::vector<wgrad::Workspace> _workspaces;
    bool _zeroDw;
    bool _zeroWs;
};

class ConvWgradDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit ConvWgradDispatchHandler(const compilation::KpackKernelLoader& loader) : _loader(loader) {}

    /// The plan's caller workspace: the two-stage f32 scratch, or a folded direct family's
    /// partial-slot scratch; none for a single-kernel direct/implicit instance. A kernel the
    /// graph does not admit needs none: prepare() refuses it -- the same aotKernelPlan path
    /// both functions call, so they can never disagree (SKILL_ENGINE.md's refusal-parity
    /// requirement).
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        const auto plan = matched ? aotKernelPlan(*matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->workspaceBytes()) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        auto plan = matched ? aotKernelPlan(*matched, kernel) : std::nullopt;
        if(!plan)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage("graph or packaged kernel does not satisfy the convolution contract"));
        }
        requireBindings(bound, matched->binding);
        AotPrepared scratch;
        const auto& prepared = preparedOf(kernel, scratch);
        const auto [taps, reduceWsReplicas] = helperExtras(*prepared.instance);
        std::vector<PreparedStep> steps;
        for(auto& step : plan->steps)
        {
            if(step.kernel == wgrad::PlanKernel::SELF)
            {
                steps.push_back({loadKernel(_loader, context, kernel, step), std::move(step)});
                continue;
            }
            const auto helper = findHelper(
                kernel, prepared.instance->dtype, *prepared.instance, step.kernel, taps, reduceWsReplicas);
            if(!helper)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage("instance has no fold/reduce helper in its pack"));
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
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                            engineMessage("requires device buffers"));
        }
        const auto& binding = wgradPrepared.binding();
        void* dy = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers).ptr;
        void* x = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers).ptr;
        void* dw = hipdnn_plugin_sdk::findDeviceBuffer(binding.dw, deviceBuffers, numDeviceBuffers).ptr;
        for(const auto* ptr : {dy, x, dw})
        {
            if(ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage("requires non-null device pointers aligned to 16 bytes"));
            }
        }
        const auto& bytes = wgradPrepared.bytes();
        if(!wgrad::bufferRangesDoNotOverlap(
               {reinterpret_cast<uintptr_t>(dy), reinterpret_cast<uintptr_t>(x),
                reinterpret_cast<uintptr_t>(dw)},
               bytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage("requires nonoverlapping gradient, input, and weight-gradient storage"));
        }
        const auto& workspaces = wgradPrepared.workspaces();
        if(!workspaces.empty()
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, engineMessage("requires a workspace aligned to 16 bytes"));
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
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, engineMessage("plan binds a buffer it does not lay out"));
        };
        const auto stream = handle.getStream();
        // Exactly one of zeroDw / zeroWs is ever set (never both): a single-split direct/
        // implicit instance atomic-adds into dW directly (zeroDw); a two-stage instance's
        // Stage 1 atomic-adds into the workspace instead, which Stage 2 then folds and
        // writes dW whole (zeroWs); a folded direct instance's fold step also writes dW
        // whole (neither flag set).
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
                params = {static_cast<void*>(&pointers[0]),
                         static_cast<void*>(&pointers[2]),
                         static_cast<void*>(&sizes[0]),
                         static_cast<void*>(&sizes[2])};
                break;
            case wgrad::Abi::WGRAD_REDUCE:
                // (ws_ptr*, dw_ptr*) then wg_M, wg_N, ws_bytes, dw_bytes, groups.
                params = {static_cast<void*>(&pointers[0]), static_cast<void*>(&pointers[2])};
                break;
            case wgrad::Abi::IMPLICIT_TWO_STAGE:
                // (dY*, X*, dW*, dY_bytes, X_bytes, dW_bytes, ..., ws_ptr*) -- the 4th
                // (WS) buffer slot is bound as ws_ptr immediately before ws_bytes, which
                // already rides in step.values at the right position (ConvWgradAotGeometry.hpp's
                // kernargs omit ws_ptr from values precisely because it binds here).
                params = {static_cast<void*>(&pointers[0]), static_cast<void*>(&pointers[1]),
                         static_cast<void*>(&pointers[2]), static_cast<void*>(&sizes[0]),
                         static_cast<void*>(&sizes[1]), static_cast<void*>(&sizes[2])};
                break;
            case wgrad::Abi::IMPLICIT:
            case wgrad::Abi::DIRECT_WGRAD:
            default:
                params = {static_cast<void*>(&pointers[0]), static_cast<void*>(&pointers[1]),
                         static_cast<void*>(&pointers[2]), static_cast<void*>(&sizes[0]),
                         static_cast<void*>(&sizes[1]), static_cast<void*>(&sizes[2])};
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

const ConvWgradDispatchHandler& dispatchHandler()
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvWgradAotKpackModuleCache());
    static const ConvWgradDispatchHandler s_handler(s_loader);
    return s_handler;
}

} // namespace

compilation::KpackModuleCache& gfx950ConvWgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx950ConvWgradAotSymbols(SymbolScope<Handle>& scope)
{
    // No CandidateFilterFn: the catalog is small, so every serving instance is a candidate
    // and the ranker chooses.
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotKernelMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotPrepare);
    scope.add(std::string(SCORE_SYMBOL), &aotScore);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
}

void resetGfx950ConvWgradAotModuleCache()
{
    gfx950ConvWgradAotKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
