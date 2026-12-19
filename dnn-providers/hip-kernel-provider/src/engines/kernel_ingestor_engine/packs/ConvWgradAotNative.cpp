// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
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
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradNumericsRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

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
/// The graph matcher, kernel matcher/score and dispatch handler below follow
/// ConvDgradAotNative.cpp's pattern, adapted to wgrad's tensor roles (dY NHWK + X NHWC ->
/// dW KYXC, the opposite binding from dgrad's dY+W->dX) and to ConvWgradAotGeometry.hpp's
/// plan shape (the 4th buffer slot for a two-stage Stage 1's workspace, zeroWs as well as
/// zeroDw). IntegrationGpuGfx950ConvWgrad runs them end to end on a gfx950 device.
///
/// The bundle also ships the NCHW transposes of ConvNchwTranspose.hpp: an operand the graph
/// holds packed NCHW (dW as KCYX) runs through an NHWC copy in the caller's workspace.
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace wgrad = conv_wgrad_aot;
namespace native = conv_nchw_native;

// gfx950ConvWgradAotKpackModuleCache / registerGfx950ConvWgradAotSymbols /
// resetGfx950ConvWgradAotModuleCache are declared in IngestorKernelCode.hpp /
// IngestorPacks.hpp (both included above) and this engine is registered in
// IngestorPacks.cpp's table and compiled in CMakeLists.txt alongside the other AOT
// engines -- no separate forward declarations needed here.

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
/// problemTokenValues' length: the binding (3), wgrad::Problem's 14 fields, the dtype (1),
/// the layouts (3).
constexpr size_t PROBLEM_TOKEN_SIZE = 21;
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
    /// How the graph stores dY, X and dW.
    std::array<conv_aot::Layout, 3> layouts;
};

const data_objects::TensorAttributes* findTensor(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

using conv_aot::hasSpatialRankTwo;
using conv_aot::isDeviceTensor;
using conv_aot::packedLayout;

const char* dtypeName(data_objects::DataType dtype)
{
    return dtype == data_objects::DataType::HALF ? "fp16" : "bf16";
}

/// The graph contract: one ConvolutionWrwAttributes node on gfx950 (at wave64) with
/// FLOAT accumulation, cross-correlation, 2-D padding (symmetric per axis is NOT required
/// here -- deriveGeometry/the instance's own admission decide whether an asymmetric-padding
/// problem is servable; only direct_wgrad_tiled bakes one), three distinct device tensors of
/// one 16-bit dtype (dims [N|K, C|K, H, W] with the channel-like extent always at position
/// 1, like dgrad's own W), each packed NHWC or packed NCHW (dY NHWK or NKHW, X NHWC or
/// NCHW, dW KYXC or KCYX; an NCHW one through an NHWC copy: conv_nchw), groups =
/// X.dims[1] / dW.dims[1] dividing dY's K.
/// The geometry of @p problem: deriveGeometry's, or, for an all-NHWC batch whose dY or X
/// passes the i32 kernel ABI as a whole while its batch slices fit, a slice's (the geometry
/// does not depend on the batch); only batch-split plans (wgrad::batchSplitPlan) serve it.
std::optional<wgrad::Geometry> matchedGeometry(const wgrad::Problem& problem,
                                               const std::array<conv_aot::Layout, 3>& layouts)
{
    if(auto geometry = wgrad::deriveGeometry(problem))
    {
        return geometry;
    }
    for(const auto layout : layouts)
    {
        if(layout != conv_aot::Layout::NHWC)
        {
            return std::nullopt;
        }
    }
    const auto images = wgrad::batchSliceImages(problem);
    if(!images)
    {
        return std::nullopt;
    }
    auto slice = problem;
    slice.n = *images;
    return wgrad::deriveGeometry(slice);
}

std::optional<MatchedProblem> matchProblem(const MatchContext& context)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || !hipdnn_plugin_sdk::archMatches(context.deviceProperties.gcnArchName,
                                          std::string(ARCH),
                                          hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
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
       || dy->data_type() != x->data_type() || dy->data_type() != dw->data_type())
    {
        return std::nullopt;
    }
    const auto dyLayout = packedLayout(dy);
    auto xLayout = packedLayout(x);
    auto dwLayout = packedLayout(dw);
    if(!dyLayout || !xLayout || !dwLayout)
    {
        return std::nullopt;
    }
    const auto* dyDims = dy->dims();
    const auto* xDims = x->dims();
    // [K, C/groups, Y, X], channel at position 1 like dgrad's W, whatever the layout:
    // hipDNN dims are logical, the strides (packedLayout) place them.
    const auto* dwDims = dw->dims();
    // hipDNN carries no groups attribute: dW's own channel-per-group extent encodes it.
    const auto cpg = dwDims->Get(1);
    if(cpg <= 0 || xDims->Get(1) % cpg != 0)
    {
        return std::nullopt;
    }
    const auto groups = xDims->Get(1) / cpg;
    int64_t cpgView = cpg;
    // A filter covering the whole unpadded X is a 1x1 conv on C * H * W channels (a view
    // of the same bytes, no copy).
    int64_t channels = xDims->Get(1);
    int64_t hi = xDims->Get(2);
    int64_t wi = xDims->Get(3);
    int64_t fy = dwDims->Get(2);
    int64_t fx = dwDims->Get(3);
    int64_t strideH = attributes.stride()->Get(0);
    int64_t strideW = attributes.stride()->Get(1);
    if(const auto view
       = conv_aot::fullWindowView(channels,
                                  hi,
                                  wi,
                                  cpg,
                                  fy,
                                  fx,
                                  attributes.pre_padding()->Get(0),
                                  attributes.pre_padding()->Get(1),
                                  attributes.dilation()->Get(0),
                                  attributes.dilation()->Get(1),
                                  conv_aot::hasPackedStrides(x, conv_aot::Layout::NCHW),
                                  conv_aot::hasPackedStrides(dw, conv_aot::Layout::NCHW),
                                  false))
    {
        channels = view->channels;
        cpgView = view->channelsPerGroup;
        hi = wi = fy = fx = 1;
        strideH = strideW = 1;
        xLayout = dwLayout = conv_aot::Layout::NHWC;
    }
    const wgrad::Problem problem{xDims->Get(0),
                                 hi,
                                 wi,
                                 channels,
                                 dwDims->Get(0),
                                 fy,
                                 fx,
                                 strideH,
                                 strideW,
                                 attributes.pre_padding()->Get(0),
                                 attributes.pre_padding()->Get(1),
                                 attributes.dilation()->Get(0),
                                 attributes.dilation()->Get(1),
                                 groups};
    const auto geometry = matchedGeometry(problem, {*dyLayout, *xLayout, *dwLayout});
    if(!geometry || dyDims->Get(0) != problem.n || dyDims->Get(1) != problem.k
       || dyDims->Get(2) != geometry->ho || dyDims->Get(3) != geometry->wo
       || cpgView != geometry->cpg)
    {
        return std::nullopt;
    }
    return MatchedProblem{
        binding, problem, *geometry, dy->data_type(), {*dyLayout, *xLayout, *dwLayout}};
}

/// The problem token's value: the binding, the problem in wgrad::Problem's field order, the
/// dtype, then the layouts of dY, X and dW. The geometry is derived from the problem again
/// on reading.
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
            static_cast<int64_t>(matched.dtype),
            static_cast<int64_t>(matched.layouts[0]),
            static_cast<int64_t>(matched.layouts[1]),
            static_cast<int64_t>(matched.layouts[2])};
}

std::optional<MatchedProblem> matchedFromBound(const MatchContext& context,
                                               const BoundTokens& bound)
{
    const auto it = bound.find(std::string(PROBLEM_TOKEN));
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    // problemTokenValues' 21 values: the binding (3), wgrad::Problem's 14 fields, the dtype,
    // the layouts (3).
    if(values == nullptr || values->size() != PROBLEM_TOKEN_SIZE)
    {
        return matchProblem(context);
    }
    const auto& v = *values;
    const wgrad::Problem problem{
        v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16]};
    const auto geometry = matchedGeometry(
        problem, {conv_aot::layoutOf(v[18]), conv_aot::layoutOf(v[19]), conv_aot::layoutOf(v[20])});
    if(!geometry)
    {
        return std::nullopt;
    }
    return MatchedProblem{
        Binding{v[0], v[1], v[2]},
        problem,
        *geometry,
        static_cast<data_objects::DataType>(v[17]),
        {conv_aot::layoutOf(v[18]), conv_aot::layoutOf(v[19]), conv_aot::layoutOf(v[20])}};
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
    const KernelMetadata metadata{kernel};
    auto instance = wgrad::parseAotInstance(metadata);
    const auto* instanceId = metadata.stringField("instance_id");
    if(!instance || instanceId == nullptr)
    {
        return instance;
    }
    // Label-carried entries (make_conv_wgrad_label_kdp.py): the label's launch knobs.
    return wgrad::applyLabel(
        std::move(*instance), *instanceId, metadata.intField(wgrad::LABEL_ORDINAL_FIELD));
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

using conv_nchw::archiveOf;

/// Every helper kernel the engine has loaded, filed by HelperKey (HelperRegistry.hpp): the
/// kernel prepare hook files each helper when the engine's shared state is built, which
/// precedes any match and any dispatch.
HelperRegistry<HelperKey>& helperRegistry()
{
    static HelperRegistry<HelperKey> s_registry;
    return s_registry;
}

HelperKey helperKey(const KernelDefinition& kernel,
                    const std::string& dtype,
                    const wgrad::DirectInstance& helper)
{
    const auto extra = helper.variant == wgrad::DirectVariant::HELPER_FOLD ? helper.taps
                       : helper.variant == wgrad::DirectVariant::HELPER_SLAB_FOLD
                           ? helper.slabSlices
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
    case wgrad::PlanKernel::HELPER_SLAB_FOLD:
        // helperExtras carries a slab instance's fold slices in the taps slot.
        variant = wgrad::DirectVariant::HELPER_SLAB_FOLD;
        extra = taps;
        break;
    case wgrad::PlanKernel::SELF:
    default:
        return std::nullopt;
    }
    (void)instance;
    if(auto helper = helperRegistry().find(
           HelperKey{archiveOf(kernel), kernel.packId, dtype, variant, extra}))
    {
        return helper;
    }
    // The helper of another pack of the same archive, when exactly one ships it.
    return helperRegistry().find(HelperKey{archiveOf(kernel), DescriptorId{}, dtype, variant, extra});
}

struct AotPrepared
{
    std::optional<wgrad::AotInstance> instance;
    /// A native-NCHW instance (make_conv_nchw_native_kdp.py): layout NCHW and
    /// kernel_family 2, which no instance above takes (it reads layout NHWC only).
    std::optional<native::WgradInstance> native = std::nullopt;
};

std::optional<native::WgradInstance> nativeWgradInstance(const KernelDefinition& kernel);

AotPrepared decodeAot(const KernelDefinition& kernel)
{
    const KernelMetadata metadata{kernel};
    const auto* layout = metadata.stringField("layout");
    const auto* variant = metadata.stringField("direct_variant");
    if(layout != nullptr && *layout == "NCHW" && variant != nullptr && *variant == "none"
       && metadata.intField("kernel_family") == std::optional<int64_t>(native::KERNEL_FAMILY))
    {
        return AotPrepared{std::nullopt, nativeWgradInstance(kernel)};
    }
    return AotPrepared{aotInstance(kernel)};
}

/// The native-NCHW wgrad instance @p kernel describes: prebuilt code (kpack), wave size
/// 64, an instance_id naming a native wgrad family this pack launches in the kernel's
/// dtype, and (direct_nchw_wgrad) its split in split_k.
std::optional<native::WgradInstance> nativeWgradInstance(const KernelDefinition& kernel)
{
    const KernelMetadata metadata{kernel};
    const auto isKpack
        = [](const auto& launch) { return launch.second.kind == KernelSourceKind::KPACK; };
    const bool prebuilt = kernel.sources.empty()
                              ? kernel.source.kind == KernelSourceKind::KPACK
                              : std::all_of(kernel.sources.begin(), kernel.sources.end(), isKpack);
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    if(!prebuilt || metadata.intField("wave_size") != std::optional<int64_t>(native::WAVE_SIZE)
       || label == nullptr || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = native::parseWgradInstance(*label, metadata.intField("split_k").value_or(0));
    if(!instance || instance->label.dtype != *dtype)
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvWgradAot: skipping native NCHW kernel " << *label);
        return std::nullopt;
    }
    return instance;
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: runs once per kernel
/// when the engine loads. Also files each helper kernel for the main instances to find, and
/// the NCHW transposes (conv_nchw::fileTranspose).
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        auto prepared = std::make_shared<const AotPrepared>(decodeAot(kernel));
        const auto& instance = prepared->instance;
        if(instance && instance->isHelper() && instance->direct
           && (instance->dtype == "fp16" || instance->dtype == "bf16"))
        {
            auto key = helperKey(kernel, instance->dtype, *instance->direct);
            helperRegistry().add(key, kernel);
            // Also filed for any pack of the archive (packId unset): an instance packaged
            // in a pack of its own (make_conv_direct_kdp.py) finds the helper the engine's
            // catalog already ships instead of a duplicate descriptor.
            key.packId = DescriptorId{};
            helperRegistry().add(std::move(key), kernel);
        }
        else if(!instance && !prepared->native)
        {
            conv_nchw::fileTranspose(ENGINE_NAME, wgrad::WAVE_SIZE, kernel);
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

constexpr const char* NO_16BIT_ATOMIC_SPLIT_K_ENV = "ROCKE_WGRAD_NO_16BIT_ATOMIC_SPLIT_K";

/// The engine setting instancePlan takes as allowAtomic16BitSplitK, read once from
/// ROCKE_WGRAD_NO_16BIT_ATOMIC_SPLIT_K at this entry point (nothing below reads the
/// environment; the Python dispatcher states the same setting on its request). A malformed
/// value refuses the atomic instances, the safe side, and says so once.
bool atomic16BitSplitKAllowed()
{
    static const bool s_allowed = [] {
        const auto raw = hipdnn_data_sdk::utilities::getEnv(NO_16BIT_ATOMIC_SPLIT_K_ENV);
        const auto parsed = wgrad::parseAtomic16BitSplitKAllowed(raw);
        if(!parsed)
        {
            HIPDNN_PLUGIN_LOG_WARN("unrecognized value for "
                                   << NO_16BIT_ATOMIC_SPLIT_K_ENV << ": '" << raw
                                   << "' (expected unset, '0' or '1'); refusing the single-stage "
                                      "split-K instances");
        }
        return parsed.value_or(false);
    }();
    return s_allowed;
}

/// The NHWC copies of @p matched's NCHW operands (dY, X, dW), after @p plan's workspace;
/// @p nativeDy: the instance reads dY NCHW (label-carried ndy), which stays unstaged.
conv_nchw::Staging
    stagingOf(const MatchedProblem& matched, const wgrad::Plan& plan, bool nativeDy = false)
{
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    // dW at its native 16-bit width, the graph tensor's own size.
    const auto bytes = wgrad::tensorBytes(p, g, 2);
    return conv_nchw::stage(
        plan.workspaceBytes(),
        {conv_nchw::Operand{nativeDy ? conv_nchw::Layout::NHWC : matched.layouts[0],
                            true,
                            p.n,
                            p.k,
                            g.ho * g.wo,
                            bytes[0]},
         conv_nchw::Operand{matched.layouts[1], true, p.n, p.c, p.hi * p.wi, bytes[1]},
         conv_nchw::Operand{matched.layouts[2], false, p.k, g.cpg, p.y * p.x, bytes[2]}});
}

/// An instance's plan on NHWC operands and the NHWC copies it runs on.
struct StagedPlan
{
    wgrad::Plan plan;
    conv_nchw::Staging staging;
};

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch
/// contract that computes it, with every helper its steps need present in its pack and a
/// transpose in the engine for every NCHW operand.
std::optional<StagedPlan> aotKernelPlan(const MatchedProblem& matched,
                                        const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf(kernel, scratch);
    if(!prepared.instance || prepared.instance->dtype != dtypeName(matched.dtype))
    {
        return std::nullopt;
    }
    auto plan
        = wgrad::instancePlan(matched.problem, *prepared.instance, atomic16BitSplitKAllowed());
    // A batch past the i32 kernel ABI: the instance's plan on its batch slices.
    const auto sliceImages = wgrad::batchSliceImages(matched.problem);
    if(!plan && sliceImages)
    {
        plan = wgrad::batchSplitPlan(
            matched.problem, *prepared.instance, atomic16BitSplitKAllowed());
    }
    if(!plan)
    {
        return std::nullopt;
    }
    auto helperProblem = matched.problem;
    if(sliceImages)
    {
        helperProblem.n = *sliceImages;
    }
    const auto [taps, reduceWsReplicas] = wgrad::helperExtras(helperProblem, *prepared.instance);
    for(const auto& step : plan->steps)
    {
        if(step.kernel != wgrad::PlanKernel::SELF
           && !findHelper(kernel,
                          prepared.instance->dtype,
                          *prepared.instance,
                          step.kernel,
                          taps,
                          reduceWsReplicas))
        {
            return std::nullopt;
        }
    }
    const bool nativeDy = prepared.instance->direct && prepared.instance->direct->ndy;
    if(nativeDy && matched.layouts[0] != conv_nchw::Layout::NCHW)
    {
        return std::nullopt; // ndy reads an NCHW dY only
    }
    auto staging = stagingOf(matched, *plan, nativeDy);
    if(!conv_nchw::stagingVariants(ENGINE_NAME, archiveOf(kernel), staging))
    {
        return std::nullopt;
    }
    return StagedPlan{std::move(*plan), std::move(staging)};
}

/// The plan of native-NCHW @p kernel on @p matched: dY, X and dW all packed NCHW (dW
/// KCYX) in the instance's dtype, and rocKE's plan for the whole problem
/// (native::wgradPlan); nullopt for every other kernel.
std::optional<native::WgradPlan> nativeKernelPlan(const MatchedProblem& matched,
                                                  const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf(kernel, scratch);
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    const auto readsNchw = [&](size_t operand, int64_t channels, int64_t pixels) {
        return matched.layouts[operand] == conv_aot::Layout::NCHW
               || native::nhwcIsAlsoNchw(channels, pixels);
    };
    if(!prepared.native || prepared.native->label.dtype != dtypeName(matched.dtype)
       || !wgrad::deriveGeometry(p) || !readsNchw(0, p.k, g.ho * g.wo)
       || !readsNchw(1, p.c, p.hi * p.wi)
       || !readsNchw(2, g.cpg, p.y * p.x))
    {
        return std::nullopt;
    }
    return native::wgradPlan(*prepared.native,
                             native::Problem{p.n,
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
                                             p.groups});
}

bool isNativeKernel(const KernelDefinition& kernel)
{
    AotPrepared scratch;
    return preparedOf(kernel, scratch).native.has_value();
}

bool aotKernelMatches(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    const auto matched = matchedFromBound(context, bound);
    if(matched && isNativeKernel(kernel))
    {
        return nativeKernelPlan(*matched, kernel).has_value();
    }
    return matched && aotKernelPlan(*matched, kernel).has_value();
}

double
    aotScore(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    // Deterministic fallback only; a trained ranker replaces it. Only kernels the matcher
    // admitted are scored, so a refusal ranks last.
    const auto matched = matchedFromBound(context, bound);
    if(!matched)
    {
        return -1.0;
    }
    if(isNativeKernel(kernel))
    {
        // Native NCHW: unranked here (the trained ranker scores the catalog), above a
        // refusal; it needs no NCHW transpose.
        return nativeKernelPlan(*matched, kernel) ? -0.25 : -1.0;
    }
    const auto plan = aotKernelPlan(*matched, kernel);
    if(!plan)
    {
        return -1.0;
    }
    AotPrepared scratch;
    return wgrad::planScore(*preparedOf(kernel, scratch).instance, plan->plan);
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
    // build_wgrad_slab_fold (conv_direct_wgrad_tiled.py): FOLD's slots, n_elems last.
    static const auto s_slabFold = kernelSignature({{"A", true},
                                                    {"D", true},
                                                    {"A_bytes", false},
                                                    {"D_bytes", false},
                                                    {"parts", false},
                                                    {"n_elems", false}});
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
    case wgrad::Abi::SLAB_FOLD:
        return s_slabFold;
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
                      bool zeroWs,
                      conv_nchw::Staging staging,
                      std::vector<conv_nchw::PreparedTranspose> transposes)
        : _binding(binding)
        , _bytes(bytes)
        , _steps(std::move(steps))
        , _workspaces(std::move(workspaces))
        , _zeroDw(zeroDw)
        , _zeroWs(zeroWs)
        , _staging(std::move(staging))
        , _transposes(std::move(transposes))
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
    /// The NHWC copies of the graph's NCHW operands, after the plan's regions.
    const conv_nchw::Staging& staging() const
    {
        return _staging;
    }
    /// The loaded transpose of each staged operand.
    const std::vector<conv_nchw::PreparedTranspose>& transposes() const
    {
        return _transposes;
    }
    /// The inputs' transposes and the zero fill (dW or the workspace) as one launch, when
    /// merged.
    const std::optional<conv_nchw::PreparedPrep>& prep() const
    {
        return _prep;
    }
    void setPrep(std::optional<conv_nchw::PreparedPrep> prep)
    {
        _prep = std::move(prep);
    }
    /// The reduce helper's fold and cast and dW's output transpose as one launch, when
    /// fused (the last step is then not launched).
    const std::optional<conv_nchw::PreparedTail>& tail() const
    {
        return _tail;
    }
    void setTail(std::optional<conv_nchw::PreparedTail> tail)
    {
        _tail = std::move(tail);
    }

private:
    Binding _binding;
    std::array<int64_t, 3> _bytes;
    std::vector<PreparedStep> _steps;
    std::vector<wgrad::Workspace> _workspaces;
    bool _zeroDw;
    bool _zeroWs;
    conv_nchw::Staging _staging;
    std::vector<conv_nchw::PreparedTranspose> _transposes;
    std::optional<conv_nchw::PreparedPrep> _prep;
    std::optional<conv_nchw::PreparedTail> _tail;
};

class ConvWgradDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit ConvWgradDispatchHandler(const compilation::KpackKernelLoader& loader)
        : _loader(loader)
    {
    }

    /// The plan's caller workspace: the two-stage f32 scratch, or a folded direct family's
    /// partial-slot scratch, then the NHWC copies of the graph's NCHW operands; none for a
    /// single-kernel direct/implicit instance on NHWC. A kernel the graph does not admit
    /// needs none: prepare() refuses it -- the same aotKernelPlan path both functions call,
    /// so they can never disagree (SKILL_ENGINE.md's refusal-parity requirement).
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        const auto plan = matched ? aotKernelPlan(*matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->staging.workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        auto staged = matched ? aotKernelPlan(*matched, kernel) : std::nullopt;
        if(!staged)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(
                    "graph or packaged kernel does not satisfy the convolution contract"));
        }
        requireBindings(bound, matched->binding);
        auto* plan = &staged->plan;
        AotPrepared scratch;
        const auto& prepared = preparedOf(kernel, scratch);
        const auto [taps, reduceWsReplicas]
            = wgrad::helperExtras(matched->problem, *prepared.instance);
        std::vector<PreparedStep> steps;
        for(auto& step : plan->steps)
        {
            if(step.kernel == wgrad::PlanKernel::SELF)
            {
                steps.push_back({loadKernel(_loader, context, kernel, step), std::move(step)});
                continue;
            }
            const auto helper = findHelper(kernel,
                                           prepared.instance->dtype,
                                           *prepared.instance,
                                           step.kernel,
                                           taps,
                                           reduceWsReplicas);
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
        auto transposes = conv_nchw::prepareTransposes(
            _loader, context, ENGINE_NAME, archiveOf(kernel), staged->staging);
        // A plan that ends in the reduce helper on a staged dW: its fold of the workspace's
        // replicas, the cast and dW's transpose as one launch. A ws-store plan's Stage 1 writes
        // exactly plan->wsStoreSlabs slabs per group whole, so its tail folds only those (slab
        // stride and group stride unchanged) and the workspace needs no zero fill.
        std::optional<conv_nchw::PreparedTail> tail;
        if(!steps.empty() && steps.back().step.kernel == wgrad::PlanKernel::HELPER_REDUCE
           && steps.back().step.abi == wgrad::Abi::WGRAD_REDUCE
           && steps.back().step.values.size() == 5 && reduceWsReplicas > 0)
        {
            const auto& values = steps.back().step.values;
            const int64_t wgM = values[0];
            const int64_t wgN = values[1];
            const int64_t groups = values[4];
            const auto* dwStaged = staged->staging.find(2);
            if(dwStaged != nullptr && !dwStaged->input && wgM > 0 && groups > 0
               && dwStaged->transpose.batch == wgM * groups
               && dwStaged->transpose.rows * dwStaged->transpose.cols == wgN)
            {
                const int64_t slabs = plan->wsStoreSlabs > 0 ? plan->wsStoreSlabs
                                                             : reduceWsReplicas;
                tail = conv_nchw::prepareTail(_loader,
                                              context,
                                              ENGINE_NAME,
                                              archiveOf(kernel),
                                              staged->staging,
                                              {slabs,
                                               wgM * wgN,
                                               wgM,
                                               reduceWsReplicas * wgM * wgN,
                                               wgN,
                                               prepared.instance->dtype == "bf16"});
            }
        }
        const bool wsStoreTail = tail.has_value() && plan->wsStoreSlabs > 0;
        if(wsStoreTail)
        {
            plan->zeroWs = false;
        }
        // The input transposes and the zero fill (dW, or the workspace a two-stage or fp32
        // instance adds into) as one launch.
        int64_t zeroBytes = plan->zeroDw ? bytes[2] : 0;
        if(plan->zeroWs && !steps.empty())
        {
            for(const auto& entry : plan->workspaces)
            {
                if(entry.name == wgrad::Buffer::WS)
                {
                    zeroBytes = entry.bytes;
                }
            }
        }
        auto prep = conv_nchw::preparePrep(
            _loader, context, ENGINE_NAME, archiveOf(kernel), staged->staging, zeroBytes, {});
        auto wgradPrepared = std::make_unique<PreparedConvWgrad>(matched->binding,
                                                                 bytes,
                                                                 std::move(steps),
                                                                 plan->workspaces,
                                                                 plan->zeroDw,
                                                                 plan->zeroWs,
                                                                 std::move(staged->staging),
                                                                 std::move(transposes));
        wgradPrepared->setPrep(std::move(prep));
        wgradPrepared->setTail(std::move(tail));
        return wgradPrepared;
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
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, engineMessage("requires device buffers"));
        }
        const auto& binding = wgradPrepared.binding();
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
                    engineMessage("requires non-null device pointers aligned to 16 bytes"));
            }
        }
        const auto& bytes = wgradPrepared.bytes();
        if(!wgrad::bufferRangesDoNotOverlap({reinterpret_cast<uintptr_t>(dy),
                                             reinterpret_cast<uintptr_t>(x),
                                             reinterpret_cast<uintptr_t>(dw)},
                                            bytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(
                    "requires nonoverlapping gradient, input, and weight-gradient storage"));
        }
        const auto& workspaces = wgradPrepared.workspaces();
        const auto& staging = wgradPrepared.staging();
        if((!workspaces.empty() || !staging.operands.empty())
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage("requires a workspace aligned to 16 bytes"));
        }
        // Each buffer a step can bind, with its size: the graph tensors (or their NHWC
        // copies) and the regions of the caller's workspace.
        const std::array<void*, 3> tensors{dy, x, dw};
        const auto operands = conv_nchw::kernelOperands(staging, tensors, workspace);
        const auto region = [&](wgrad::Buffer name) -> std::pair<char*, int64_t> {
            switch(name)
            {
            case wgrad::Buffer::DY:
                return {static_cast<char*>(operands[0]), bytes[0]};
            case wgrad::Buffer::X:
                return {static_cast<char*>(operands[1]), bytes[1]};
            case wgrad::Buffer::DW:
                return {static_cast<char*>(operands[2]), bytes[2]};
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
                engineMessage("plan binds a buffer it does not lay out"));
        };
        const auto stream = handle.getStream();
        // The NCHW inputs into their NHWC copies, ahead of every step that reads them; with
        // the zero fill in the same launch where it merged.
        const auto& merged = wgradPrepared.prep();
        const bool zeroMerged = merged && merged->plan.zeroTask >= 0;
        if(merged)
        {
            void* zero = nullptr;
            if(zeroMerged)
            {
                zero = wgradPrepared.zeroDw() ? operands[2] : region(wgrad::Buffer::WS).first;
            }
            conv_nchw::launchPrep(*merged, stream, tensors, workspace, zero, nullptr);
        }
        else
        {
            conv_nchw::launchInputTransposes(
                wgradPrepared.transposes(), stream, tensors, workspace);
        }
        // Exactly one of zeroDw / zeroWs is ever set (never both): a single-split direct/
        // implicit instance atomic-adds into dW directly (zeroDw); a two-stage instance's
        // Stage 1, and an fp32-dW direct_wgrad_tiled instance, add into the workspace
        // instead, which the reduce helper then folds or casts and writes dW whole
        // (zeroWs); a folded direct instance's fold step also writes dW whole (neither
        // flag set).
        if(wgradPrepared.zeroDw() && !zeroMerged)
        {
            checkHip(hipMemsetAsync(operands[2], 0, static_cast<size_t>(bytes[2]), stream),
                     "dW zero-fill");
        }
        if(wgradPrepared.zeroWs() && !zeroMerged)
        {
            const auto& steps = wgradPrepared.steps();
            if(!steps.empty())
            {
                const auto [wsBase, wsBytes] = region(wgrad::Buffer::WS);
                checkHip(hipMemsetAsync(wsBase, 0, static_cast<size_t>(wsBytes), stream),
                         "workspace zero-fill");
            }
        }
        const auto& tail = wgradPrepared.tail();
        const auto& allSteps = wgradPrepared.steps();
        const size_t launchedSteps = allSteps.size() - (tail ? 1 : 0);
        for(size_t stepIndex = 0; stepIndex < launchedSteps; ++stepIndex)
        {
            const auto& [code, step] = allSteps[stepIndex];
            std::array<void*, 4> pointers{};
            std::array<int32_t, 4> sizes{};
            for(size_t i = 0; i < step.buffers.size(); ++i)
            {
                if(step.buffers[i] == wgrad::Buffer::NONE)
                {
                    continue;
                }
                auto [base, size] = region(step.buffers[i]);
                if(step.window && i < 2)
                {
                    // A batch-slice launch: its windows of dY and X.
                    base += (*step.window)[2 * i];
                    size = (*step.window)[2 * i + 1];
                }
                pointers[i] = base;
                sizes[i] = static_cast<int32_t>(size);
            }
            std::vector<void*> params;
            switch(step.abi)
            {
            case wgrad::Abi::FOLD:
            case wgrad::Abi::SLAB_FOLD:
                // (A=ws*, D=dw*, A_bytes, D_bytes) then parts, channels (n_elems).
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
        if(tail)
        {
            // The reduce helper's fold and cast, stored straight into the NCHW dW.
            conv_nchw::launchTail(*tail, stream, region(wgrad::Buffer::WS).first, tensors);
            return;
        }
        // An NCHW dW out of its NHWC copy, after the last step wrote it.
        conv_nchw::launchOutputTransposes(wgradPrepared.transposes(), stream, tensors, workspace);
    }

private:
    const compilation::KpackKernelLoader& _loader;
};

// ---------------------------------------------------------------------------------------
// Native-NCHW dispatch (ConvNchwNativeWgradGeometry.hpp)
// ---------------------------------------------------------------------------------------

/// The ABI of a native plan step: its pointers, then i32s (rocKE's signature names).
const std::vector<KernelArgument>& nativeStepSignature(native::WgradKernel kind, bool grouped)
{
    const auto make = [](auto pointers, auto names, bool groups) {
        std::vector<ArgumentSpec> arguments;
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
        return kernelSignature(arguments);
    };
    static const auto s_nchw
        = make(native::NCHW_WGRAD_POINTER_NAMES, native::NCHW_WGRAD_KERNARG_NAMES, false);
    static const auto s_nchwGrouped
        = make(native::NCHW_WGRAD_POINTER_NAMES, native::NCHW_WGRAD_KERNARG_NAMES, true);
    static const auto s_direct = make(
        native::DIRECT_WGRAD_POINTER_NAMES, native::DIRECT_WGRAD_KERNARG_NAMES_NATIVE, false);
    static const auto s_fold
        = make(native::FOLD_POINTER_NAMES, native::FOLD_KERNARG_NAMES_NATIVE, false);
    static const auto s_subsample
        = make(native::SUBSAMPLE_POINTER_NAMES, native::SUBSAMPLE_KERNARG_NAMES, false);
    static const auto s_split
        = make(native::PHASE_SPLIT_POINTER_NAMES, native::PHASE_SPLIT_KERNARG_NAMES, false);
    static const auto s_gather
        = make(native::GATHER_POINTER_NAMES, native::GATHER_KERNARG_NAMES, false);
    static const auto s_cast
        = make(native::CAST_POINTER_NAMES, native::CAST_KERNARG_NAMES, false);
    switch(kind)
    {
    case native::WgradKernel::CAST:
        return s_cast;
    case native::WgradKernel::NCHW_WGRAD:
        return grouped ? s_nchwGrouped : s_nchw;
    case native::WgradKernel::DIRECT_WGRAD:
        return s_direct;
    case native::WgradKernel::FOLD:
        return s_fold;
    case native::WgradKernel::SUBSAMPLE:
        return s_subsample;
    case native::WgradKernel::PHASE_SPLIT:
        return s_split;
    case native::WgradKernel::GATHER:
    default:
        return s_gather;
    }
}

struct PreparedNativeStep
{
    IngestorKernelCode code;
    native::WgradStep step;
};

class PreparedNativeWgrad : public PreparedDispatch
{
public:
    PreparedNativeWgrad(Binding binding, native::WgradPlan plan, std::vector<PreparedNativeStep> steps)
        : _binding(binding)
        , _plan(std::move(plan))
        , _steps(std::move(steps))
    {
    }

    const Binding& binding() const
    {
        return _binding;
    }
    const native::WgradPlan& plan() const
    {
        return _plan;
    }
    const std::vector<PreparedNativeStep>& steps() const
    {
        return _steps;
    }

private:
    Binding _binding;
    native::WgradPlan _plan;
    std::vector<PreparedNativeStep> _steps;
};

/// The handler of one native pack: its kernels carry exactly @p launchNames (none for
/// the single-launch dense pack; conv + fold; subsample + conv; split + conv + gather).
/// dW zero-fill (dense), every step and the hand-off through the workspace run on the
/// handle's stream.
class NativeWgradDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    NativeWgradDispatchHandler(const compilation::KpackKernelLoader& loader,
                               std::set<std::string> launchNames)
        : _loader(loader)
        , _launchNames(std::move(launchNames))
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _launchNames;
    }

    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        const auto plan = matched ? nativeKernelPlan(*matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(context);
        auto plan = matched ? nativeKernelPlan(*matched, kernel) : std::nullopt;
        std::set<std::string> names;
        if(plan)
        {
            for(const auto& step : plan->steps)
            {
                if(!step.launchName.empty())
                {
                    names.insert(step.launchName);
                }
            }
        }
        if(!plan || names != _launchNames)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage("graph or native NCHW kernel does not satisfy the convolution "
                              "contract of this dispatch"));
        }
        requireBindings(bound, matched->binding);
        AotPrepared scratch;
        const bool grouped = preparedOf(kernel, scratch).native->grouped;
        std::vector<PreparedNativeStep> steps;
        for(const auto& step : plan->steps)
        {
            const auto& signature = nativeStepSignature(step.kernel, grouped);
            auto code = step.launchName.empty()
                            ? buildIngestorKernelCode(_loader, context, kernel, signature)
                            : buildIngestorKernelCode(
                                  _loader,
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
        return std::make_unique<PreparedNativeWgrad>(
            matched->binding, std::move(*plan), std::move(steps));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& nativePrepared = dynamic_cast<const PreparedNativeWgrad&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, engineMessage("requires device buffers"));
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
                    engineMessage("requires non-null device pointers aligned to 16 bytes"));
            }
        }
        if(!wgrad::bufferRangesDoNotOverlap({reinterpret_cast<uintptr_t>(dy),
                                             reinterpret_cast<uintptr_t>(x),
                                             reinterpret_cast<uintptr_t>(dw)},
                                            plan.graphBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(
                    "requires nonoverlapping gradient, input, and weight-gradient storage"));
        }
        if(plan.workspaceBytes > 0
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage("native NCHW requires a workspace aligned to 16 bytes"));
        }
        const auto stream = handle.getStream();
        if(plan.zeroDw)
        {
            // The atomic dense kernels add every split's partials into dW.
            checkHip(hipMemsetAsync(dw, 0, static_cast<size_t>(plan.graphBytes[2]), stream),
                     "native NCHW dW zero-fill");
        }
        if(plan.zeroWsBytes > 0)
        {
            // A two-stage plan's fp32 accumulator: its conv adds every split's partials.
            checkHip(hipMemsetAsync(static_cast<char*>(workspace) + plan.zeroWsOffset,
                                    0,
                                    static_cast<size_t>(plan.zeroWsBytes),
                                    stream),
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
                case native::WgradBuffer::DY:
                    pointers[i] = dy;
                    break;
                case native::WgradBuffer::X:
                    pointers[i] = x;
                    break;
                case native::WgradBuffer::DW:
                    pointers[i] = dw;
                    break;
                case native::WgradBuffer::WORKSPACE:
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
    const compilation::KpackKernelLoader& _loader;
    std::set<std::string> _launchNames;
};

const compilation::KpackKernelLoader& nativeLoader()
{
    static const compilation::KpackKernelLoader s_loader(gfx950ConvWgradAotKpackModuleCache());
    return s_loader;
}

/// The native packs' dispatch symbols (the bundle's gfx950_conv_wgrad_aot_nchw_*.udd.json)
/// and their handlers.
void registerNativeWgradSymbols(SymbolScope<Handle>& scope)
{
    static const NativeWgradDispatchHandler s_single(nativeLoader(), {});
    static const NativeWgradDispatchHandler s_fold(
        nativeLoader(), {native::WGRAD_CONV_LAUNCH, native::WGRAD_FOLD_LAUNCH});
    static const NativeWgradDispatchHandler s_pw(
        nativeLoader(), {native::WGRAD_SUBSAMPLE_LAUNCH, native::WGRAD_CONV_LAUNCH});
    static const NativeWgradDispatchHandler s_stem(
        nativeLoader(),
        {native::WGRAD_SPLIT_LAUNCH, native::WGRAD_CONV_LAUNCH, native::WGRAD_GATHER_LAUNCH});
    // Two-stage (two_stage labels): the recipe's launches plus the cast.
    static const NativeWgradDispatchHandler s_ts(
        nativeLoader(), {native::WGRAD_CONV_LAUNCH, native::WGRAD_CAST_LAUNCH});
    static const NativeWgradDispatchHandler s_pwTs(nativeLoader(),
                                                   {native::WGRAD_SUBSAMPLE_LAUNCH,
                                                    native::WGRAD_CONV_LAUNCH,
                                                    native::WGRAD_CAST_LAUNCH});
    static const NativeWgradDispatchHandler s_stemTs(nativeLoader(),
                                                     {native::WGRAD_SPLIT_LAUNCH,
                                                      native::WGRAD_CONV_LAUNCH,
                                                      native::WGRAD_CAST_LAUNCH,
                                                      native::WGRAD_GATHER_LAUNCH});
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_single_dispatch", &s_single);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_ts_dispatch", &s_ts);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_pw_ts_dispatch", &s_pwTs);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_stem_ts_dispatch", &s_stemTs);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_fold_dispatch", &s_fold);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_pw_dispatch", &s_pw);
    scope.add("hipkernel.gfx950_conv_wgrad_aot.nchw_stem_dispatch", &s_stem);
}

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

/// The candidate filter: only the numerics refusal (conv_wgrad_numerics_refusal), for bf16
/// NHWC 3x3 stride-1 dilation-1 ungrouped problems; every other serving instance is a
/// candidate and the ranker chooses.
std::vector<bool> aotCandidateFilter(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const std::vector<const KernelDefinition*>& candidates)
{
    std::vector<bool> keep(candidates.size(), true);
    const auto matched = matchedFromBound(context, bound);
    if(matched)
    {
        const auto& p = matched->problem;
        const bool nhwc = matched->layouts[0] == conv_aot::Layout::NHWC
                          && matched->layouts[1] == conv_aot::Layout::NHWC
                          && matched->layouts[2] == conv_aot::Layout::NHWC;
        conv_wgrad_numerics_refusal::apply(
            nhwc && matched->dtype == data_objects::DataType::BFLOAT16 && p.y == 3 && p.x == 3
                && p.strideH == 1 && p.strideW == 1 && p.dilationH == 1 && p.dilationW == 1
                && p.groups == 1,
            conv_wgrad_numerics_refusal::shapeKey(p.n, p.c, p.k, p.hi, p.wi),
            candidates,
            keep);
    }
    return keep;
}

void registerGfx950ConvWgradAotSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotKernelMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotCandidateFilter);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &aotPrepare);
    scope.add(std::string(SCORE_SYMBOL), &aotScore);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    registerNativeWgradSymbols(scope);
}

void resetGfx950ConvWgradAotModuleCache()
{
    gfx950ConvWgradAotKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
