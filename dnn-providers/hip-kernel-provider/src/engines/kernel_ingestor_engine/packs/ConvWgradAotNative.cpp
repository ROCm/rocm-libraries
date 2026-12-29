// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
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
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradAotTail.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradNumericsRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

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
///
/// The gfx950 bundle also ships the NCHW transposes of ConvNchwTranspose.hpp: an operand the graph
/// holds packed NCHW (dW as KCYX) runs through an NHWC copy in the caller's workspace.
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace wgrad = conv_wgrad_aot;
namespace native = conv_nchw_native;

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
/// operandPaths: whether the engine serves operands beyond the plain NHWC graph its kernels
/// read: packed NCHW ones (through the bundle's NHWC transposes, the native-NCHW kernels or
/// the full-window view) and batches past the i32 kernel ABI (batch slices). gfx1250's bundle
/// ships no transposes and its catalog is measured on plain NHWC graphs only.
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
    bool operandPaths;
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
                               &gfx950ConvWgradAotKpackModuleCache,
                               true};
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
                                &gfx1250ConvWgradAotKpackModuleCache,
                                false};
/// problemTokenValues' length: the binding (3), wgrad::Problem's 14 fields, the dtype (1),
/// the layouts (3).
constexpr size_t PROBLEM_TOKEN_SIZE = 21;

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

using conv_aot::packedLayout;

/// The geometry of @p problem: deriveGeometry's, or, for an all-NHWC batch whose dY or X
/// passes the i32 kernel ABI as a whole while its batch slices fit, a slice's (the geometry
/// does not depend on the batch); only batch-split plans (wgrad::batchSplitPlan) serve it, on an
/// engine with operandPaths.
std::optional<wgrad::Geometry> matchedGeometry(const Engine& engine,
                                               const wgrad::Problem& problem,
                                               const std::array<conv_aot::Layout, 3>& layouts)
{
    if(auto geometry = wgrad::deriveGeometry(problem))
    {
        return geometry;
    }
    if(!engine.operandPaths)
    {
        return std::nullopt;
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

/// The graph contract: one ConvolutionWrwAttributes node on @p engine's architecture (at its
/// wave size) with
/// FLOAT accumulation, cross-correlation, 2-D padding that is symmetric per axis (pre ==
/// post on H and on W, enforced by conv_aot::matchBackwardConvNode: wgrad::Problem carries
/// one padding per axis, so a graph whose post padding differs would lose it). pH need not
/// equal pW; deriveGeometry/the instance's own admission decide whether the pair is servable
/// (only direct_wgrad_tiled bakes pH != pW), three distinct device tensors of
/// one 16-bit dtype (dims [N|K, C|K, H, W] with the channel-like extent always at position
/// 1, like dgrad's own W), each packed NHWC or packed NCHW (dY NHWK or NKHW, X NHWC or
/// NCHW, dW KYXC or KCYX; an NCHW one through an NHWC copy: conv_nchw), groups =
/// X.dims[1] / dW.dims[1] dividing dY's K. An engine without operandPaths takes packed NHWC
/// only; another engine serves its NCHW graphs.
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
    const auto tensors = conv_aot::deviceTensorTriple(context, {binding.dy, binding.x, binding.dw});
    if(!tensors)
    {
        return std::nullopt;
    }
    const auto* dy = (*tensors)[0];
    const auto* x = (*tensors)[1];
    const auto* dw = (*tensors)[2];
    const auto dyLayout = packedLayout(dy);
    auto xLayout = packedLayout(x);
    auto dwLayout = packedLayout(dw);
    if(!dyLayout || !xLayout || !dwLayout)
    {
        return std::nullopt;
    }
    if(!engine.operandPaths
       && (*dyLayout != conv_aot::Layout::NHWC || *xLayout != conv_aot::Layout::NHWC
           || *dwLayout != conv_aot::Layout::NHWC))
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
       = !engine.operandPaths
             ? std::nullopt
             : conv_aot::fullWindowView(channels,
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
    const auto geometry = matchedGeometry(engine, problem, {*dyLayout, *xLayout, *dwLayout});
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

std::optional<MatchedProblem>
    matchedFromBound(const Engine& engine, const MatchContext& context, const BoundTokens& bound)
{
    const auto it = bound.find(std::string(engine.problemToken));
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    // problemTokenValues' 21 values: the binding (3), wgrad::Problem's 14 fields, the dtype,
    // the layouts (3).
    if(values == nullptr || values->size() != PROBLEM_TOKEN_SIZE)
    {
        return matchProblem(engine, context);
    }
    const auto& v = *values;
    const wgrad::Problem problem{
        v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16]};
    const auto geometry = matchedGeometry(
        engine,
        problem,
        {conv_aot::layoutOf(v[18]), conv_aot::layoutOf(v[19]), conv_aot::layoutOf(v[20])});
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
    const KernelMetadata metadata{kernel};
    auto instance = wgrad::parseAotInstance(metadata, engine.target);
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
/// the fields that pin it down -- taps and block shape for the fold helper, the replica count
/// for the reduce helper, the slices for the slab fold.
struct HelperKey
{
    std::string archive;
    DescriptorId packId;
    std::string dtype;
    wgrad::DirectVariant variant;
    int64_t extra; ///< taps (fold), slices (slab fold) or reduceWsReplicas (reduce).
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
    const auto extra = helper.variant == wgrad::DirectVariant::HELPER_SLAB_FOLD
                           ? helper.slabSlices
                           : helper.reduceWsReplicas;
    return HelperKey{archiveOf(kernel), kernel.packId, dtype, helper.variant, extra};
}

/// The helper a plan step launches: HELPER_FOLD's taps and block shape, HELPER_REDUCE's
/// replica count or HELPER_SLAB_FOLD's slices, read off the MAIN instance (the fold/reduce
/// knobs the main instance's own fields imply -- see ConvWgradAotGeometry.hpp's
/// directPlan/implicitTwoStagePlan, which size the workspace from exactly these same fields)
/// rather than from the step itself, which carries no knobs.
std::optional<KernelDefinition> findHelper(const KernelDefinition& kernel,
                                           const std::string& dtype,
                                           wgrad::PlanKernel step,
                                           const wgrad::HelperExtras& extras)
{
    HelperKey key{archiveOf(kernel), kernel.packId, dtype, wgrad::DirectVariant{}, 0};
    switch(step)
    {
    case wgrad::PlanKernel::HELPER_FOLD:
        key.variant = wgrad::DirectVariant::HELPER_FOLD;
        key.extra = extras.taps;
        key.foldCols = extras.fold.cols;
        key.foldSlices = extras.fold.slices;
        key.foldUnroll = extras.fold.unroll;
        break;
    case wgrad::PlanKernel::HELPER_REDUCE:
        key.variant = wgrad::DirectVariant::HELPER_REDUCE;
        key.extra = extras.reduceWsReplicas;
        break;
    case wgrad::PlanKernel::HELPER_SLAB_FOLD:
        key.variant = wgrad::DirectVariant::HELPER_SLAB_FOLD;
        key.extra = extras.slabSlices;
        break;
    case wgrad::PlanKernel::SELF:
    default:
        return std::nullopt;
    }
    if(auto helper = helperRegistry().find(key))
    {
        return helper;
    }
    // The helper of another pack of the same archive, when exactly one ships it.
    key.packId = DescriptorId{};
    return helperRegistry().find(key);
}

struct AotPrepared
{
    std::optional<wgrad::AotInstance> instance;
    /// A native-NCHW instance (make_conv_nchw_native_kdp.py): layout NCHW and
    /// kernel_family 2, which no instance above takes (it reads layout NHWC only).
    std::optional<native::WgradInstance> native = std::nullopt;
};

AotPrepared decodeAot(const Engine& engine, const KernelDefinition& kernel)
{
    if(engine.operandPaths && native::isNativeWgradDescriptor(kernel))
    {
        return AotPrepared{std::nullopt,
                           native::decodeWgradInstance(kernel, engine.target.arch, "ConvWgradAot")};
    }
    return AotPrepared{aotInstance(engine, kernel)};
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: runs once per kernel
/// when the engine loads. Also files each helper kernel for the main instances to find, and
/// the NCHW transposes (conv_nchw::fileTranspose).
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
            auto key = helperKey(kernel, instance->dtype, *instance->direct);
            helperRegistry().add(key, kernel);
            // Also filed for any pack of the archive (packId unset): an instance packaged
            // in a pack of its own (make_conv_direct_kdp.py) finds the helper the engine's
            // catalog already ships instead of a duplicate descriptor.
            key.packId = DescriptorId{};
            helperRegistry().add(std::move(key), kernel);
        }
        else if(E.operandPaths && !instance && !prepared->native)
        {
            conv_nchw::fileTranspose(E.name, E.target.waveSize, kernel);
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

/// The NHWC copies of @p matched's NCHW operands (dY, X, dW), after @p plan's workspace;
/// @p nativeDy: the instance reads dY NCHW (label-carried ndy), which stays unstaged.
conv_nchw::Staging
    stagingOf(const MatchedProblem& matched, const wgrad::Plan& plan, bool nativeDy = false)
{
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    // dW at its native 16-bit width, the graph tensor's own size.
    auto layouts = matched.layouts;
    if(nativeDy)
    {
        layouts[0] = conv_nchw::Layout::NHWC;
    }
    return conv_nchw::stageWgrad(plan.workspaceBytes(),
                                 layouts,
                                 {p.n, p.c, p.k, g.cpg, g.ho * g.wo, p.hi * p.wi, p.y * p.x},
                                 wgrad::tensorBytes(p, g, 2));
}

/// An instance's plan on NHWC operands and the NHWC copies it runs on.
struct StagedPlan
{
    wgrad::Plan plan;
    conv_nchw::Staging staging;
    /// The helper extras the plan's helpers were found by, read on the problem each launch
    /// computes (one batch slice when sliced), so prepare() loads the helpers the matcher
    /// checked.
    wgrad::HelperExtras extras;
};

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch
/// contract that computes it, with every helper its steps need present in its pack and a
/// transpose in the engine for every NCHW operand.
template <const Engine& E>
std::optional<StagedPlan> aotKernelPlan(const MatchedProblem& matched,
                                        const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf<E>(kernel, scratch);
    if(!prepared.instance || prepared.instance->dtype != dtypeName(matched.dtype))
    {
        return std::nullopt;
    }
    // A single-stage split-K instance (wgrad::usesPacked16BitAtomic) adds its partial sums
    // into the 16-bit dW with packed atomics, rounding dW once per split. On a long reduction
    // the split-K resolver runs it at the degree cap (WGRAD_ATOMIC_16BIT_MAX_SPLIT_K), and dW
    // then misses torch.testing.assert_close's default 16-bit tolerance that a plan rounding
    // the fp32 sum once meets (TestGfx950ConvWgradGeometry.PackedAtomicDegreeOfTheErrorCases
    // pins the degree; IntegrationGpuGfx950ConvWgrad.TwoStageSplitKRoundsDwOnceOnLongReductions
    // measures the two-stage side, the only one the gfx950 catalog ships). The error is
    // that of the arithmetic, not of the layout: an NCHW operand runs through an exact NHWC
    // copy. The paths this engine serves beyond plain NHWC graphs (NCHW operands through
    // their NHWC copies here, batch slices in wgrad::batchSplitPlan) take only the
    // instances that round once. A full-window NCHW graph is matched as its 1x1 NHWC view
    // (no copies, a reduction over N alone) and is served as that NHWC problem. Plain NHWC
    // graphs keep the staging base's serving set unchanged: gating every layout (on the
    // degree, or on the reduction length) would drop serving coverage the base ships and
    // belongs with the base engine's split-K policy. The atomic_16bit_split_k=0 pin drops
    // these instances on every layout.
    const bool nchw
        = std::any_of(matched.layouts.begin(), matched.layouts.end(), [](conv_aot::Layout layout) {
              return layout == conv_aot::Layout::NCHW;
          });
    const bool packedAtomic
        = prepared.instance->implicit && wgrad::usesPacked16BitAtomic(*prepared.instance->implicit);
    if(nchw && packedAtomic)
    {
        return std::nullopt;
    }
    auto plan = wgrad::instancePlan(matched.problem, *prepared.instance);
    // A batch past the i32 kernel ABI: the instance's plan on its batch slices.
    const auto sliceImages
        = E.operandPaths ? wgrad::batchSliceImages(matched.problem) : std::nullopt;
    if(!plan && sliceImages)
    {
        plan = wgrad::batchSplitPlan(matched.problem, *prepared.instance);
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
    const auto extras = wgrad::helperExtras(helperProblem, *prepared.instance);
    for(const auto& step : plan->steps)
    {
        if(step.kernel != wgrad::PlanKernel::SELF
           && !findHelper(kernel, prepared.instance->dtype, step.kernel, extras))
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
    if(!conv_nchw::stagingVariants(E.name, archiveOf(kernel), staging))
    {
        return std::nullopt;
    }
    // A ws-store plan whose reduce runs as dW's NCHW tail: the tail folds exactly the
    // plan->wsStoreSlabs slabs Stage 1 wrote whole, so the workspace needs no zero fill.
    // Decided here, with the staging, so the matcher's plan and prepare()'s agree.
    if(wgrad::wsStoreFoldTail(*plan,
                              staging,
                              extras.reduceWsReplicas,
                              prepared.instance->dtype,
                              E.name,
                              archiveOf(kernel)))
    {
        plan->zeroWs = false;
    }
    return StagedPlan{std::move(*plan), std::move(staging), extras};
}

/// The plan of native-NCHW @p kernel on @p matched (native::nativeKernelPlan); nullopt
/// for every other kernel. The matcher admits no fp32 dW.
template <const Engine& E>
std::optional<native::WgradPlan> nativeKernelPlan(const MatchedProblem& matched,
                                                  const KernelDefinition& kernel)
{
    return native::nativeKernelPlan<&preparedOf<E>,
                                    &wgrad::deriveGeometry,
                                    native::NativeFloatDw::NOT_MATCHED>(matched, kernel);
}

template <const Engine& E>
bool aotKernelMatches(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    const auto matched = matchedFromBound(E, context, bound);
    if(!matched)
    {
        return false;
    }
    if(const auto admission
       = native::nativeAdmission<&nativeKernelPlan<E>, &preparedOf<E>>(*matched, kernel))
    {
        return admission->admitted;
    }
    return aotKernelPlan<E>(*matched, kernel).has_value();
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
    if(const auto admission
       = native::nativeAdmission<&nativeKernelPlan<E>, &preparedOf<E>>(*matched, kernel))
    {
        return admission->score;
    }
    const auto plan = aotKernelPlan<E>(*matched, kernel);
    if(!plan)
    {
        return -1.0;
    }
    AotPrepared scratch;
    return wgrad::planScore(*preparedOf<E>(kernel, scratch).instance, plan->plan);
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
    static const auto s_slabFold = buildStepSignature(wgrad::Abi::SLAB_FOLD);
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

template <const Engine& E>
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
    /// needs none: prepare() refuses it. Both functions take the plan from the same
    /// aotKernelPlan call on the same context, so the workspace sized here is the one
    /// prepare() launches with and a kernel one refuses the other refuses too.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(E, context);
        const auto plan = matched ? aotKernelPlan<E>(*matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->staging.workspaceBytes) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(E, context);
        auto staged = matched ? aotKernelPlan<E>(*matched, kernel) : std::nullopt;
        if(!staged)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(
                    E, "graph or packaged kernel does not satisfy the convolution contract"));
        }
        requireBindings(E, bound, matched->binding);
        auto* plan = &staged->plan;
        AotPrepared scratch;
        const auto& prepared = preparedOf<E>(kernel, scratch);
        const auto& extras = staged->extras;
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
        auto transposes = conv_nchw::prepareTransposes(
            _loader, context, E.name, archiveOf(kernel), staged->staging);
        // A plan that ends in the reduce helper on a staged dW: its fold of the workspace's
        // replicas, the cast and dW's transpose as one launch. A ws-store plan's Stage 1 writes
        // exactly plan->wsStoreSlabs slabs per group whole, so its tail folds only those (slab
        // stride and group stride unchanged); aotKernelPlan already dropped its zero fill.
        // (The steps were moved out of the plan above; the tail reads the prepared ones.)
        std::optional<conv_nchw::PreparedTail> tail;
        wgrad::Plan tailPlan{};
        tailPlan.wsStoreSlabs = plan->wsStoreSlabs;
        if(!steps.empty())
        {
            tailPlan.steps = {steps.back().step};
        }
        if(const auto source = wgrad::reduceTailSource(
               tailPlan, staged->staging, extras.reduceWsReplicas, prepared.instance->dtype))
        {
            tail = conv_nchw::prepareTail(
                _loader, context, E.name, archiveOf(kernel), staged->staging, *source);
        }
        // A ws-store plan that launches fewer slabs than the workspace holds and has no tail
        // (wgrad::wsStoreFoldTail refused it, or the tail kernel left the registry since
        // matching): the plain reduce folds every slab, so the unwritten ones must read zero.
        if(!tail && plan->wsStoreSlabs > 0 && plan->wsStoreSlabs < extras.reduceWsReplicas)
        {
            plan->zeroWs = true;
        }
        // The input transposes and the zero fill (dW, or the workspace a two-stage or fp32
        // instance adds into) as one launch.
        std::optional<int64_t> wsBytes;
        for(const auto& entry : plan->workspaces)
        {
            if(entry.name == wgrad::Buffer::WS)
            {
                wsBytes = entry.bytes;
            }
        }
        const auto zeroBytes = conv_nchw::wgradZeroBytes(
            plan->zeroDw, bytes[2], plan->zeroWs && !steps.empty(), wsBytes);
        auto prep = conv_nchw::preparePrep(
            _loader, context, E.name, archiveOf(kernel), staged->staging, zeroBytes, {});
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
        const auto& staging = wgradPrepared.staging();
        // The NHWC copies sit after the plan's own regions: the workspace spans both.
        workspaceBytes = std::max(workspaceBytes, staging.workspaceBytes);
        if(const auto error
           = wgrad::launchBuffersError({reinterpret_cast<uintptr_t>(dy),
                                        reinterpret_cast<uintptr_t>(x),
                                        reinterpret_cast<uintptr_t>(dw)},
                                       bytes,
                                       !workspaces.empty() || !staging.operands.empty(),
                                       reinterpret_cast<uintptr_t>(workspace),
                                       workspaceBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           engineMessage(E, *error));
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
                engineMessage(E, "plan binds a buffer it does not lay out"));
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
        // Exactly one of zeroDw / zeroWs is ever set (never both): a split implicit instance
        // atomic-adds into dW directly (zeroDw); a two-stage instance's Stage 1, and a direct
        // instance writing fp32 dW, add into the workspace instead, which the reduce helper
        // then folds or casts and writes dW whole (zeroWs); a folded direct instance's fold
        // step also writes dW whole (neither flag set).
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
// Native-NCHW dispatch (ConvNchwNativeWgradDispatch.hpp)
// ---------------------------------------------------------------------------------------

/// matchProblem of gfx950's engine, the only one with native-NCHW packs.
std::optional<MatchedProblem> matchGfx950Problem(const MatchContext& context)
{
    return matchProblem(GFX950_ENGINE, context);
}

/// The native packs' dispatch symbols (the bundle's gfx950_conv_wgrad_aot_nchw_*.udd.json)
/// and their handlers.
void registerNativeWgradSymbols(SymbolScope<Handle>& scope)
{
    static const native::NativeWgradEngine s_engine{
        GFX950_ENGINE.name,
        "wgrad AOT",
        &native::matchWgrad<&matchGfx950Problem,
                            &nativeKernelPlan<GFX950_ENGINE>,
                            &preparedOf<GFX950_ENGINE>>,
        GFX950_ENGINE.dyToken,
        GFX950_ENGINE.xToken,
        GFX950_ENGINE.dwToken};
    static const compilation::KpackKernelLoader s_loader(gfx950ConvWgradAotKpackModuleCache());
    static const native::WgradDispatchHandlers s_handlers(s_engine, s_loader);
    s_handlers.registerSymbols(scope, "hipkernel.gfx950_conv_wgrad_aot");
}

template <const Engine& E>
const ConvWgradDispatchHandler<E>& dispatchHandler()
{
    // The registries retain non-owning pointers; both dependencies live for the process,
    // including across provider handle destruction and recreation.
    static const compilation::KpackKernelLoader s_loader(E.moduleCache());
    static const ConvWgradDispatchHandler<E> s_handler(s_loader);
    return s_handler;
}

/// gfx950's candidate filter (the table's entries were measured there): only the numerics refusal (conv_wgrad_numerics_refusal), for bf16
/// 3x3 stride-1 dilation-1 ungrouped problems of any layout (an NCHW graph runs the same
/// instances on its NHWC copies); every other serving instance is a candidate and the
/// ranker chooses. Scope and key read the matched problem, so a full-window graph (matchProblem's
/// view) is keyed as the 1x1 problem it runs, and an entry of its 3x3 extents does not
/// apply to it: the view runs other arithmetic (a 1x1 conv over C*H*W channels, reducing
/// over N alone) than the 3x3 problems the table's entries were measured on.
std::vector<bool> aotCandidateFilter(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const std::vector<const KernelDefinition*>& candidates)
{
    std::vector<bool> keep(candidates.size(), true);
    if(const auto matched = matchedFromBound(GFX950_ENGINE, context, bound))
    {
        const auto& p = matched->problem;
        conv_wgrad_numerics_refusal::apply(
            matched->dtype == data_objects::DataType::BFLOAT16 && p.y == 3 && p.x == 3
                && p.strideH == 1 && p.strideW == 1 && p.dilationH == 1 && p.dilationW == 1
                && p.groups == 1,
            conv_wgrad_numerics_refusal::shapeKey(p.n, p.c, p.k, p.hi, p.wi),
            candidates,
            keep);
    }
    return keep;
}

template <const Engine& E>
void registerSymbols(SymbolScope<Handle>& scope)
{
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
    scope.add(std::string(GFX950_ENGINE.kernelMatcherSymbol), &aotCandidateFilter);
    registerNativeWgradSymbols(scope);
}

void registerGfx1250ConvWgradAotSymbols(SymbolScope<Handle>& scope)
{
    // No CandidateFilterFn: every serving instance is a candidate and the ranker chooses.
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
