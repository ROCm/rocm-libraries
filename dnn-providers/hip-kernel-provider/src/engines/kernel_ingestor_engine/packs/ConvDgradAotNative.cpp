// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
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
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_dgrad_aot/ConvDgradTableUploadContract.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotGraphPredicates.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvAotNativeCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDgradAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvDirectLabelGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFlexGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwTranspose.hpp"
#include "engines/kernel_ingestor_engine/packs/HelperRegistry.hpp"

/// @file ConvDgradAotNative.cpp
/// hipkernel:Gfx950ConvDgradAot, hipkernel:Gfx942ConvDgradAot and
/// hipkernel:Gfx1250ConvDgradAot: shape-generic AOT
/// instances of rocKE's backward-data (dgrad) convolution kernels, one engine per
/// architecture (Engine; the hooks are templates over it). Each kernel is one rocKE dgrad
/// KernelIdentity: an implicit-GEMM tile (kernel_family 0), one of rocKE's direct dgrad
/// pipelines (kernel_family 1), or one of the MFMA pipelines' weight transforms
/// (kernel_family 2, never matched; an MFMA dispatch loads it beside its instance). Its metadata holds
/// tuning and capability fields only and the problem reaches the kernel as AOT
/// arguments, so matching is the launch plan of ConvDgradAotGeometry.hpp, not an
/// equality on the geometry: a kernel serves a graph exactly when it has a plan there,
/// and the dispatch runs that plan. Mirrors
/// rocke/library/builders/common/convolution_backward_data.py.
///
/// Each engine also ships one HIP kernel of its own, ConvDgradTableUpload (kernel_family 2,
/// direct_variant "table_upload", never matched): an implicit-GEMM dispatch launches it to
/// write the plan's record tables into the caller's workspace (isTableUpload), and the
/// NCHW transposes of ConvNchwTranspose.hpp: an operand the graph holds packed NCHW (W as
/// KCYX) runs through an NHWC copy in the workspace.
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace dgrad = conv_dgrad_aot;
namespace native = conv_nchw_native;
namespace direct_label = conv_direct_label;

namespace
{

using conv_aot::archiveOf;
using conv_aot::dtypeName;
using conv_aot::kernelSignature;

void checkHip(hipError_t status, const char* what)
{
    conv_aot::checkHip(status, "dgrad AOT", what);
}

/// One engine this file serves: its architecture's target, its name (for messages), the
/// native symbols its descriptors name, its binding tokens and its kpack module cache.
/// problemToken carries the whole matched problem, so a kernel matcher reads it from what
/// graph_match bound instead of walking the graph again for every kernel
/// (problemTokenValues() order); it is private (`_`), since the graph features already
/// describe the problem.
struct Engine
{
    const dgrad::Target& target;
    std::string_view name;
    /// Whether the engine plans a conv whose filter covers its whole unpadded NCHW dX as a
    /// 1x1 conv on C * H * W channels (conv_aot::fullWindowView): off until the engine's
    /// own kernels have been checked on that view.
    bool fullWindowView;
    std::string_view graphMatcherSymbol;
    std::string_view kernelMatcherSymbol;
    std::string_view scoreSymbol;
    std::string_view dispatchSymbol;
    std::string_view dyToken;
    std::string_view wToken;
    std::string_view dxToken;
    std::string_view problemToken;
    compilation::KpackModuleCache& (*moduleCache)();
    /// The packs of multi-launch flex kernels (make_conv_flex_kdp.py): ("transpose",
    /// "conv") and ("conv", "reduce"). Empty: the engine ships no flex kernel.
    std::string_view flexRtcDispatchSymbol = {};
    std::string_view flexSplitCDispatchSymbol = {};
    /// The packs of two-launch label kernels (make_conv_direct_label_kdp.py, rr): launches
    /// "wfmt" and "conv". Empty: the engine ships none.
    std::string_view labelRrDispatchSymbol = {};
};

constexpr Engine GFX950_ENGINE{dgrad::GFX950,
                               "hipkernel:Gfx950ConvDgradAot",
                               true,
                               "hipkernel.gfx950_conv_dgrad_aot.graph_match",
                               "hipkernel.gfx950_conv_dgrad_aot.kernel_match",
                               "hipkernel.gfx950_conv_dgrad_aot.score",
                               "hipkernel.gfx950_conv_dgrad_aot.dispatch",
                               "gfx950_conv_dgrad.dy.uid",
                               "gfx950_conv_dgrad.w.uid",
                               "gfx950_conv_dgrad.dx.uid",
                               "_gfx950_conv_dgrad.problem",
                               &gfx950ConvDgradAotKpackModuleCache,
                               "hipkernel.gfx950_conv_dgrad_aot.flex_rtc_dispatch",
                               "hipkernel.gfx950_conv_dgrad_aot.flex_split_c_dispatch",
                               "hipkernel.gfx950_conv_dgrad_aot.label_rr_dispatch"};
constexpr Engine GFX942_ENGINE{dgrad::GFX942,
                               "hipkernel:Gfx942ConvDgradAot",
                               false,
                               "hipkernel.gfx942_conv_dgrad_aot.graph_match",
                               "hipkernel.gfx942_conv_dgrad_aot.kernel_match",
                               "hipkernel.gfx942_conv_dgrad_aot.score",
                               "hipkernel.gfx942_conv_dgrad_aot.dispatch",
                               "gfx942_conv_dgrad.dy.uid",
                               "gfx942_conv_dgrad.w.uid",
                               "gfx942_conv_dgrad.dx.uid",
                               "_gfx942_conv_dgrad.problem",
                               &gfx942ConvDgradAotKpackModuleCache};
constexpr Engine GFX1250_ENGINE{dgrad::GFX1250,
                                "hipkernel:Gfx1250ConvDgradAot",
                                false,
                                "hipkernel.gfx1250_conv_dgrad_aot.graph_match",
                                "hipkernel.gfx1250_conv_dgrad_aot.kernel_match",
                                "hipkernel.gfx1250_conv_dgrad_aot.score",
                                "hipkernel.gfx1250_conv_dgrad_aot.dispatch",
                                "gfx1250_conv_dgrad.dy.uid",
                                "gfx1250_conv_dgrad.w.uid",
                                "gfx1250_conv_dgrad.dx.uid",
                                "_gfx1250_conv_dgrad.problem",
                                &gfx1250ConvDgradAotKpackModuleCache};
constexpr size_t PROBLEM_TOKEN_SIZE = 21;

struct Binding
{
    int64_t dy;
    int64_t w;
    int64_t dx;
};

struct MatchedProblem
{
    Binding binding;
    dgrad::Problem problem;
    dgrad::Geometry geometry;
    data_objects::DataType dtype;
    /// How the graph stores dY, W and dX.
    std::array<conv_aot::Layout, 3> layouts;
};

using conv_aot::packedLayout;

/// The graph contract: one ConvolutionBwdAttributes node on @p engine's architecture (at
/// its wave size) with FLOAT accumulation, cross-correlation, 2-D symmetric padding, three
/// distinct device tensors of one 16-bit dtype, each packed NHWC or packed NCHW (W as KYXC
/// or KCYX, through an NHWC copy: conv_nchw), groups = dX.C / W.dims[1]
/// in [1, 65535] dividing K, and dY's dims equal to the forward output of dX (whose dims
/// define the problem: several Hi give one Ho under a stride).
std::optional<MatchedProblem> matchProblem(const Engine& engine, const MatchContext& context)
{
    const auto* node
        = conv_aot::matchBackwardConvNode<data_objects::ConvolutionBwdAttributes,
                                          data_objects::NodeAttributes::ConvolutionBwdAttributes>(
            context, engine.target.arch, engine.target.waveSize);
    if(node == nullptr)
    {
        return std::nullopt;
    }
    const auto& attributes = *node;
    const Binding binding{
        attributes.dy_tensor_uid(), attributes.w_tensor_uid(), attributes.dx_tensor_uid()};
    const auto tensors = conv_aot::deviceTensorTriple(context, {binding.dy, binding.w, binding.dx});
    if(!tensors)
    {
        return std::nullopt;
    }
    const auto* dy = (*tensors)[0];
    const auto* w = (*tensors)[1];
    const auto* dx = (*tensors)[2];
    const auto dyLayout = packedLayout(dy);
    auto wLayout = packedLayout(w);
    auto dxLayout = packedLayout(dx);
    if(!dyLayout || !wLayout || !dxLayout)
    {
        return std::nullopt;
    }
    const auto* dxDims = dx->dims();
    const auto* wDims = w->dims();
    const auto* dyDims = dy->dims();
    // hipDNN carries no groups attribute: a filter holding C / groups channels encodes it.
    // The layout checks above already made every extent positive.
    auto channelsPerGroup = wDims->Get(1);
    if(dxDims->Get(1) % channelsPerGroup != 0)
    {
        return std::nullopt;
    }
    const auto groups = dxDims->Get(1) / channelsPerGroup;
    // A filter covering the whole unpadded dX is a 1x1 conv on C * Hi * Wi channels (a view
    // of the same bytes, no copy).
    int64_t channels = dxDims->Get(1);
    int64_t hi = dxDims->Get(2);
    int64_t wi = dxDims->Get(3);
    int64_t fy = wDims->Get(2);
    int64_t fx = wDims->Get(3);
    int64_t strideH = attributes.stride()->Get(0);
    int64_t strideW = attributes.stride()->Get(1);
    const auto view
        = engine.fullWindowView
              ? conv_aot::fullWindowView(channels,
                                         hi,
                                         wi,
                                         channelsPerGroup,
                                         fy,
                                         fx,
                                         attributes.pre_padding()->Get(0),
                                         attributes.pre_padding()->Get(1),
                                         attributes.dilation()->Get(0),
                                         attributes.dilation()->Get(1),
                                         conv_aot::hasPackedStrides(dx, conv_aot::Layout::NCHW),
                                         conv_aot::hasPackedStrides(w, conv_aot::Layout::NCHW),
                                         false)
              : std::nullopt;
    if(view)
    {
        channels = view->channels;
        channelsPerGroup = view->channelsPerGroup;
        hi = wi = fy = fx = 1;
        strideH = strideW = 1;
        wLayout = dxLayout = conv_aot::Layout::NHWC;
    }
    const dgrad::Problem problem{dxDims->Get(0),
                                 channels,
                                 wDims->Get(0),
                                 hi,
                                 wi,
                                 fy,
                                 fx,
                                 strideH,
                                 strideW,
                                 attributes.pre_padding()->Get(0),
                                 attributes.pre_padding()->Get(1),
                                 attributes.dilation()->Get(0),
                                 attributes.dilation()->Get(1),
                                 groups};
    // groups in [1, 65535] dividing C and K, a positive dY, every byte count in i32.
    const auto geometry = dgrad::deriveGeometry(problem);
    if(!geometry || dyDims->Get(0) != problem.n || dyDims->Get(1) != problem.k
       || dyDims->Get(2) != geometry->ho || dyDims->Get(3) != geometry->wo)
    {
        return std::nullopt;
    }
    return MatchedProblem{
        binding, problem, *geometry, dx->data_type(), {*dyLayout, *wLayout, *dxLayout}};
}

/// The problem token's value: the binding, the problem in dgrad::Problem's field order, the
/// dtype, then the layouts of dY, W and dX. The geometry is derived from the problem again
/// on reading.
std::vector<int64_t> problemTokenValues(const MatchedProblem& matched)
{
    const auto& p = matched.problem;
    return {matched.binding.dy,
            matched.binding.w,
            matched.binding.dx,
            p.n,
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
            p.groups,
            static_cast<int64_t>(matched.dtype),
            static_cast<int64_t>(matched.layouts[0]),
            static_cast<int64_t>(matched.layouts[1]),
            static_cast<int64_t>(matched.layouts[2])};
}

/// The problem graphMatches resolved for @p context, read back from @p bound: the SDK
/// passes every kernel matcher what graph_match bound for that same context. Falls back
/// to matching the graph when the token is absent, as for a caller with no graph match.
std::optional<MatchedProblem>
    matchedFromBound(const Engine& engine, const MatchContext& context, const BoundTokens& bound)
{
    const auto it = bound.find(std::string(engine.problemToken));
    const auto* values
        = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    if(values == nullptr || values->size() != PROBLEM_TOKEN_SIZE)
    {
        return matchProblem(engine, context);
    }
    const auto& v = *values;
    const dgrad::Problem problem{
        v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16]};
    const auto geometry = dgrad::deriveGeometry(problem);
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
                       {std::string(E.wToken), matched->binding.w},
                       {std::string(E.dxToken), matched->binding.dx},
                       {std::string(E.problemToken), problemTokenValues(*matched)}};
}

using conv_aot::KernelMetadata;

/// The instance @p kernel describes, when it is a kpack kernel whose metadata is a
/// complete instance of one family of @p target's engine (dgrad::parseAotInstance).
std::optional<dgrad::AotInstance> aotInstance(const KernelDefinition& kernel,
                                              const dgrad::Target& target)
{
    if(kernel.source.kind != KernelSourceKind::KPACK)
    {
        return std::nullopt;
    }
    // A label-carried implicit-GEMM instance (a rocKE label-carried catalog entry): its fields
    // are the engine's spec of a base identity whose other fields select code only, its
    // instance_id the rocKE label, and block_q a catalog ordinal (>= 1) that keeps its
    // enrolled knob tuple apart from the base's. It launches exactly as that base.
    const KernelMetadata metadata{kernel};
    if(const auto* id = metadata.stringField("instance_id");
       id != nullptr && id->rfind("dgrad-implicit_gemm-", 0) == 0)
    {
        const auto ordinal = metadata.intField("block_q");
        if(!ordinal || *ordinal < 1)
        {
            return std::nullopt;
        }
        auto base = kernel;
        base.metadata["block_q"] = int64_t{0};
        const auto instance = dgrad::parseAotInstance(KernelMetadata{base}, target);
        if(!instance || instance->family != dgrad::KernelFamily::IMPLICIT_GEMM)
        {
            return std::nullopt;
        }
        return instance;
    }
    // An ordinal-tagged direct instance (convolution_direct_label.py): the engine's own
    // spec of a direct identity whose enrolled knob tuple another instance takes, told
    // apart by a catalog ordinal (>= 1) in block_q, which its variant does not read. It
    // is that spec with block_q 0.
    if(const auto ordinal = metadata.intField("block_q");
       ordinal && *ordinal >= 1
       && metadata.intField("kernel_family")
              == std::optional<int64_t>(static_cast<int64_t>(dgrad::KernelFamily::DIRECT)))
    {
        const auto* variantName = metadata.stringField("direct_variant");
        const auto variant
            = variantName == nullptr ? std::nullopt : dgrad::parseDirectVariant(*variantName);
        // A variant that reads block_q states its own value there: decoded as is below.
        if(variant && !dgrad::directVariantUses(*variant, "block_q"))
        {
            auto base = kernel;
            base.metadata["block_q"] = int64_t{0};
            return dgrad::parseAotInstance(KernelMetadata{base}, target);
        }
    }
    return dgrad::parseAotInstance(metadata, target);
}

/// Where a helper is looked up: the same pack, the same archive, the instance's dtype,
/// and the identity fields conv_dgrad_aot_helper_fields names.
struct HelperKey
{
    std::string archive;
    DescriptorId packId;
    std::string dtype;
    dgrad::DirectVariant variant;
    int64_t filter;
    int64_t cpg;
    int64_t kpg;
    int64_t foldK32;

    bool operator<(const HelperKey& other) const
    {
        return std::tie(archive, packId, dtype, variant, filter, cpg, kpg, foldK32)
               < std::tie(other.archive,
                          other.packId,
                          other.dtype,
                          other.variant,
                          other.filter,
                          other.cpg,
                          other.kpg,
                          other.foldK32);
    }
};

/// Where the table-upload kernel is looked up: the same archive and the same engine
/// (its dispatch). It is no rocKE instance, so it has no pack, dtype or identity of its
/// own to key on.
struct TableUploadKey
{
    std::string archive;
    DescriptorId dispatchId;

    bool operator<(const TableUploadKey& other) const
    {
        return std::tie(archive, dispatchId) < std::tie(other.archive, other.dispatchId);
    }
};

/// Every helper kernel the engine has loaded, filed by its key (HelperRegistry.hpp): the
/// MFMA matcher looks its helpers up by HelperKey, the dispatch its table upload by
/// TableUploadKey.
HelperRegistry<HelperKey>& helperRegistry()
{
    static HelperRegistry<HelperKey> s_registry;
    return s_registry;
}

HelperRegistry<TableUploadKey>& tableUploadRegistry()
{
    static HelperRegistry<TableUploadKey> s_registry;
    return s_registry;
}

/// A helper's own key, from its instance.
HelperKey helperKey(const KernelDefinition& kernel,
                    const std::string& dtype,
                    const dgrad::DirectInstance& helper)
{
    const bool reorganize = helper.variant == dgrad::DirectVariant::REORGANIZE
                            || helper.variant == dgrad::DirectVariant::REORGANIZE_RTC;
    return HelperKey{archiveOf(kernel),
                     kernel.packId,
                     dtype,
                     helper.variant,
                     helper.compiled.filterH,
                     helper.compiled.cpg,
                     helper.compiled.kpg,
                     reorganize ? helper.knobs.foldK32 : 0};
}

/// The helper a plan step of an MFMA instance launches: the transform of that kind
/// for the instance's filter and channel counts (and, for a reorganize, its fold_k32).
std::optional<KernelDefinition> findHelper(const KernelDefinition& kernel,
                                           const std::string& dtype,
                                           const dgrad::DirectInstance& instance,
                                           dgrad::PlanKernel step)
{
    dgrad::DirectVariant variant{};
    switch(step)
    {
    case dgrad::PlanKernel::TRANSPOSE:
        variant = dgrad::DirectVariant::TRANSPOSE;
        break;
    case dgrad::PlanKernel::REORGANIZE:
        variant = dgrad::DirectVariant::REORGANIZE;
        break;
    case dgrad::PlanKernel::TRANSPOSE_RTC:
        variant = dgrad::DirectVariant::TRANSPOSE_RTC;
        break;
    case dgrad::PlanKernel::REORGANIZE_RTC:
        variant = dgrad::DirectVariant::REORGANIZE_RTC;
        break;
    case dgrad::PlanKernel::SELF:
    default:
        return std::nullopt;
    }
    const bool reorganize
        = step == dgrad::PlanKernel::REORGANIZE || step == dgrad::PlanKernel::REORGANIZE_RTC;
    return helperRegistry().find(HelperKey{archiveOf(kernel),
                                           kernel.packId,
                                           dtype,
                                           variant,
                                           instance.compiled.filterH,
                                           instance.compiled.cpg,
                                           instance.compiled.kpg,
                                           reorganize ? instance.knobs.foldK32 : 0});
}

/// Whether @p kernel is @p target's table-upload kernel: packaged code whose metadata
/// names the helper family and the "table_upload" variant. parseAotInstance knows no
/// such variant, so it decodes as no instance and is never matched.
bool isTableUpload(const KernelDefinition& kernel, const dgrad::Target& target)
{
    const KernelMetadata metadata{kernel};
    const auto* variant = metadata.stringField("direct_variant");
    const auto* layout = metadata.stringField("layout");
    return kernel.source.kind == KernelSourceKind::KPACK && variant != nullptr
           && *variant == "table_upload" && layout != nullptr && *layout == "NHWC"
           && metadata.intField("kernel_family")
                  == std::optional<int64_t>(static_cast<int64_t>(dgrad::KernelFamily::HELPER))
           && metadata.intField("wave_size") == std::optional<int64_t>(target.waveSize);
}

/// The table-upload kernel an implicit-GEMM dispatch of @p kernel launches: the one its
/// engine ships in the same archive.
std::optional<KernelDefinition> findTableUpload(const KernelDefinition& kernel)
{
    return tableUploadRegistry().find(TableUploadKey{archiveOf(kernel), kernel.dispatchId});
}

/// Whether @p kernel describes a flex instance (make_conv_flex_kdp.py): layout NCHW and
/// kernel_family conv_flex::KERNEL_FAMILY.
bool isFlexKernel(const KernelDefinition& kernel)
{
    const KernelMetadata metadata{kernel};
    const auto* layout = metadata.stringField("layout");
    return layout != nullptr && *layout == "NCHW"
           && metadata.intField("kernel_family")
                  == std::optional<int64_t>(conv_flex::KERNEL_FAMILY);
}

/// The flex instance @p kernel describes on @p target: gfx950, prebuilt code for every
/// launch, wave size 64, and an instance_id that is a dgrad flex label (direct_dgrad_flex_mfma,
/// or a forward one for the stride-1 dgrad) in the kernel's dtype.
std::optional<conv_flex::Instance> flexInstance(const KernelDefinition& kernel,
                                                const dgrad::Target& target)
{
    const KernelMetadata metadata{kernel};
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    const auto isKpack
        = [](const auto& launch) { return launch.second.kind == KernelSourceKind::KPACK; };
    const bool prebuilt = kernel.sources.empty()
                              ? kernel.source.kind == KernelSourceKind::KPACK
                              : std::all_of(kernel.sources.begin(), kernel.sources.end(), isKpack);
    if(target.arch != "gfx950" || !prebuilt
       || metadata.intField("wave_size") != std::optional<int64_t>(conv_flex::WAVE_SIZE)
       || label == nullptr || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = conv_flex::parseInstance(*label);
    if(!instance || instance->label.dtype != *dtype)
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvDgradAot: skipping flex kernel " << *label);
        return std::nullopt;
    }
    return instance;
}

/// Whether @p kernel describes a generic label instance (make_conv_direct_label_kdp.py):
/// layout NHWC and kernel_family direct_label::KERNEL_FAMILY.
bool isDirectLabelKernel(const KernelDefinition& kernel)
{
    const KernelMetadata metadata{kernel};
    const auto* layout = metadata.stringField("layout");
    return layout != nullptr && *layout == "NHWC"
           && metadata.intField("kernel_family")
                  == std::optional<int64_t>(direct_label::KERNEL_FAMILY);
}

/// The generic label instance @p kernel describes on @p target: gfx950, a single prebuilt
/// launch, wave size 64, and an instance_id that is the rocKE label of a dgrad family
/// ConvDirectLabelGeometry.hpp launches, in the kernel's dtype.
std::optional<direct_label::Instance> directLabelInstance(const KernelDefinition& kernel,
                                                          const dgrad::Target& target)
{
    const KernelMetadata metadata{kernel};
    const auto* label = metadata.stringField("instance_id");
    const auto* dtype = metadata.stringField("dtype");
    const auto isKpack
        = [](const auto& launch) { return launch.second.kind == KernelSourceKind::KPACK; };
    const bool prebuilt = kernel.sources.empty()
                              ? kernel.source.kind == KernelSourceKind::KPACK
                              : std::all_of(kernel.sources.begin(), kernel.sources.end(), isKpack);
    if(target.arch != "gfx950" || !prebuilt
       || metadata.intField("wave_size") != std::optional<int64_t>(direct_label::WAVE_SIZE)
       || label == nullptr || dtype == nullptr)
    {
        return std::nullopt;
    }
    auto instance = direct_label::parseInstance(*label);
    if(!instance
       || (instance->family != direct_label::Family::PP_DGRAD
           && instance->family != direct_label::Family::WIN_DGRAD
           && instance->family != direct_label::Family::SMALLC_DGRAD
           && instance->family != direct_label::Family::RR
           && instance->family != direct_label::Family::TAP1D
           && instance->family != direct_label::Family::PP_FWD)
       || instance->label.dtype != *dtype
       || (instance->family == direct_label::Family::RR) == kernel.sources.empty())
    {
        HIPDNN_PLUGIN_LOG_WARN("ConvDgradAot: skipping label kernel " << *label);
        return std::nullopt;
    }
    return instance;
}

/// What an engine reads of one kernel on every graph, decoded from its metadata once: its
/// dtype and its instance (nullopt for metadata no reviewed launch contract describes), or
/// its flex or generic label instance.
struct AotPrepared
{
    std::string dtype;
    std::optional<dgrad::AotInstance> instance;
    /// A flex kernel with onchw (the stride-1 dgrad as a forward over dY): it stores dX
    /// NCHW, so it runs on the graph's dX in place of an NHWC copy (1; 0 otherwise).
    int64_t outNchw = 0;
    std::optional<conv_flex::Instance> flex = std::nullopt;
    std::optional<direct_label::Instance> label = std::nullopt;
};

AotPrepared decodeAot(const KernelDefinition& kernel, const dgrad::Target& target)
{
    const auto* dtype = KernelMetadata{kernel}.stringField("dtype");
    if(isFlexKernel(kernel))
    {
        auto flex = flexInstance(kernel, target);
        // onchw: a forward flex kernel (the stride-1 dgrad over dY) that stores dX NCHW
        const int64_t outNchw = flex && flex->onchw && !flex->ds ? 1 : 0;
        return AotPrepared{
            dtype == nullptr ? std::string() : *dtype, std::nullopt, outNchw, std::move(flex)};
    }
    if(isDirectLabelKernel(kernel))
    {
        return AotPrepared{dtype == nullptr ? std::string() : *dtype,
                           std::nullopt,
                           0,
                           std::nullopt,
                           directLabelInstance(kernel, target)};
    }
    return AotPrepared{dtype == nullptr ? std::string() : *dtype, aotInstance(kernel, target)};
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: the SDK runs it once
/// per kernel when the engine loads, so matching a graph reads AotPrepared instead of
/// parsing some sixty metadata fields per kernel. It also files each helper kernel for
/// the MFMA pipelines to find, the table-upload kernel for implicit GEMM, and the NCHW
/// transposes (conv_nchw::fileTranspose). Must not throw.
template <const Engine& E>
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        auto prepared = std::make_shared<const AotPrepared>(decodeAot(kernel, E.target));
        if(prepared->flex || prepared->label || isFlexKernel(kernel) || isDirectLabelKernel(kernel))
        {
            return prepared;
        }
        const auto& instance = prepared->instance;
        if(instance && instance->direct && dgrad::isHelperVariant(instance->direct->variant)
           && (prepared->dtype == "fp16" || prepared->dtype == "bf16"))
        {
            helperRegistry().add(
                helperKey(kernel, prepared->dtype, *instance->direct), kernel, prepared);
        }
        else if(!instance && isTableUpload(kernel, E.target))
        {
            tableUploadRegistry().add(
                TableUploadKey{archiveOf(kernel), kernel.dispatchId}, kernel, prepared);
        }
        else if(!instance)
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

/// @p kernel's AotPrepared: the one aotPrepare stored, or one decoded into @p scratch for
/// a definition that carries none (one built outside the engine's shared state).
template <const Engine& E>
const AotPrepared& preparedOf(const KernelDefinition& kernel, AotPrepared& scratch)
{
    if(kernel.preparedBy == &aotPrepare<E> && kernel.prepared != nullptr)
    {
        return *static_cast<const AotPrepared*>(kernel.prepared.get());
    }
    scratch = decodeAot(kernel, E.target);
    return scratch;
}

/// The NHWC copies of @p matched's NCHW operands (dY, W, dX), after @p plan's workspace.
/// A kernel that stores dX NCHW (@p dxInPlace) writes the graph's dX, so dX gets no copy.
/// @p flipFilter: W's copy is the filter of the forward problem over dY (flipped taps,
/// channels swapped), made by the merged prep launch, for a forward flex kernel without wt.
/// @p flipFromNhwc: with @p flipFilter, the graph's filter is NHWC (KYXC), the one operand
/// an NHWC graph stages.
conv_nchw::Staging stagingOf(const MatchedProblem& matched,
                             const dgrad::Plan& plan,
                             bool dxInPlace,
                             bool flipFilter = false,
                             bool flipFromNhwc = false)
{
    const auto& p = matched.problem;
    const auto& g = matched.geometry;
    return conv_nchw::stage(
        plan.workspaceBytes(),
        {conv_nchw::Operand{matched.layouts[0], true, p.n, p.k, g.ho * g.wo, g.tensorBytes[0]},
         conv_nchw::Operand{matched.layouts[1],
                            true,
                            p.k,
                            p.c / p.groups,
                            p.y * p.x,
                            g.tensorBytes[1],
                            flipFilter,
                            flipFromNhwc},
         conv_nchw::Operand{dxInPlace ? conv_aot::Layout::NHWC : matched.layouts[2],
                            false,
                            p.n,
                            p.c,
                            p.hi * p.wi,
                            g.tensorBytes[2]}});
}

/// An instance's plan on NHWC operands and the NHWC copies it runs on.
struct StagedPlan
{
    dgrad::Plan plan;
    conv_nchw::Staging staging;
};

/// The plan of flex @p instance on @p matched (conv_flex::dgradPlan): one launch of the
/// kernel itself over dY, W (KYXC) and dX, all NHWC, so the engine's NCHW transposes
/// stage them as for its own kernels (NHWC graphs: their own tensors).
std::optional<dgrad::Plan>
    flexPlan(const MatchedProblem& matched, const conv_flex::Instance& instance, bool prepFlip)
{
    const auto& p = matched.problem;
    const native::Problem problem{p.n,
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
                                  p.groups};
    const auto launch = conv_flex::dgradPlan(instance, problem, prepFlip);
    if(!launch)
    {
        return std::nullopt;
    }
    dgrad::Plan plan;
    plan.launched = p;
    plan.geometry = matched.geometry;
    // Workspace: the transposed filter at 0, the split-C slabs after it (256-aligned).
    auto weights = dgrad::Buffer::W;
    int64_t end = 0;
    if(launch->transposeGrid)
    {
        plan.workspaces.push_back({dgrad::Buffer::WS_T, 0, launch->transposeBytes});
        end = launch->transposeBytes;
        plan.steps.push_back(
            dgrad::makeStep(dgrad::PlanKernel::FLEX_TRANSPOSE,
                            dgrad::Abi::TRANSFORM_RTC,
                            *launch->transposeGrid,
                            launch->transposeBlock,
                            {dgrad::Buffer::W, dgrad::Buffer::NONE, dgrad::Buffer::WS_T},
                            {launch->transposeArgs[0], launch->transposeArgs[1]}));
        weights = dgrad::Buffer::WS_T;
    }
    const auto convAbi
        = launch->abi == conv_flex::Abi::DGRAD ? dgrad::Abi::DIRECT_DGRAD : dgrad::Abi::DIRECT_FWD;
    if(launch->reduceGrid)
    {
        const auto offset = (end + 255) / 256 * 256;
        plan.workspaces.push_back({dgrad::Buffer::WS_SPLIT, offset, launch->workspaceBytes});
        plan.steps.push_back(dgrad::makeStep(
            dgrad::PlanKernel::SELF,
            convAbi,
            launch->grid,
            launch->block,
            {dgrad::Buffer::DY, weights, dgrad::Buffer::WS_SPLIT},
            std::vector<int32_t>(launch->kernargs.begin(), launch->kernargs.end())));
        plan.steps.push_back(dgrad::makeStep(
            dgrad::PlanKernel::FLEX_REDUCE,
            dgrad::Abi::DIRECT_FWD,
            *launch->reduceGrid,
            conv_flex::SPLIT_REDUCE_THREADS,
            {dgrad::Buffer::WS_SPLIT, dgrad::Buffer::W, dgrad::Buffer::DX},
            std::vector<int32_t>(launch->reduceKernargs.begin(), launch->reduceKernargs.end())));
        return plan;
    }
    plan.steps.push_back(
        dgrad::makeStep(dgrad::PlanKernel::SELF,
                        convAbi,
                        launch->grid,
                        launch->block,
                        {dgrad::Buffer::DY, weights, dgrad::Buffer::DX},
                        std::vector<int32_t>(launch->kernargs.begin(), launch->kernargs.end())));
    return plan;
}

/// An rr label kernel on a batch whose dY or dX passes its i32 tensor bound
/// (direct_label::MAX_TENSOR_BYTES): the weight format once, then one conv launch per
/// batch slice, each over its images as a problem of its own through views of dY and dX
/// (the images are independent, so the slices compute exactly what one launch would).
std::optional<dgrad::Plan> rrBatchSplitPlan(const MatchedProblem& matched,
                                            const direct_label::Instance& instance,
                                            const native::Problem& problem)
{
    const auto& g = matched.geometry;
    const auto perImage = std::max(g.dyImageBytes, g.dxImageBytes);
    if(problem.n < 2 || perImage <= 0 || perImage > direct_label::MAX_TENSOR_BYTES
       || perImage * problem.n <= direct_label::MAX_TENSOR_BYTES)
    {
        return std::nullopt;
    }
    const auto slices = (problem.n + direct_label::MAX_TENSOR_BYTES / perImage - 1)
                        / (direct_label::MAX_TENSOR_BYTES / perImage);
    const auto perSlice = (problem.n + slices - 1) / slices;
    dgrad::Plan plan;
    plan.launched = matched.problem;
    plan.geometry = g;
    std::optional<direct_label::Plan> first;
    for(int64_t n0 = 0; n0 < problem.n; n0 += perSlice)
    {
        auto sub = problem;
        sub.n = std::min(perSlice, problem.n - n0);
        const auto launch = direct_label::dgradPlan(instance, sub);
        if(!launch || !launch->wfmtGrid
           || (first
               && (*first->wfmtGrid != *launch->wfmtGrid || first->wfmtArgs != launch->wfmtArgs
                   || first->workspaceBytes != launch->workspaceBytes)))
        {
            return std::nullopt;
        }
        if(!first)
        {
            first = launch;
            plan.workspaces.push_back({dgrad::Buffer::WS_T, 0, launch->workspaceBytes});
            plan.steps.push_back(
                dgrad::makeStep(dgrad::PlanKernel::TRANSPOSE_RTC,
                                dgrad::Abi::TRANSFORM_RTC,
                                *launch->wfmtGrid,
                                launch->wfmtBlock,
                                {dgrad::Buffer::W, dgrad::Buffer::NONE, dgrad::Buffer::WS_T},
                                {launch->wfmtArgs[0], launch->wfmtArgs[1]}));
        }
        const auto abi = launch->abi == direct_label::Abi::DGRAD ? dgrad::Abi::DIRECT_DGRAD
                                                                 : dgrad::Abi::DIRECT_FWD;
        auto step = dgrad::makeStep(
            dgrad::PlanKernel::SELF,
            abi,
            launch->grid,
            launch->block,
            {dgrad::Buffer::DY, dgrad::Buffer::WS_T, dgrad::Buffer::DX},
            std::vector<int32_t>(launch->kernargs.begin(), launch->kernargs.end()));
        step.views = {dgrad::View{n0 * g.dyImageBytes, sub.n * g.dyImageBytes},
                      std::nullopt,
                      dgrad::View{n0 * g.dxImageBytes, sub.n * g.dxImageBytes}};
        plan.steps.push_back(std::move(step));
    }
    return plan;
}

/// The plan of generic label @p instance on @p matched (direct_label::dgradPlan): one
/// launch (pp: forward ABI over the transposed problem; windowed: the dgrad ABI), dY in,
/// the dgrad's own filter, dX out, all
/// NHWC, so the engine's NCHW transposes stage an NCHW graph's operands as for its own
/// kernels.
std::optional<dgrad::Plan> directLabelPlan(const MatchedProblem& matched,
                                           const direct_label::Instance& instance)
{
    const auto& p = matched.problem;
    const native::Problem problem{p.n,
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
                                  p.groups};
    const auto launch = direct_label::dgradPlan(instance, problem);
    if(!launch)
    {
        return instance.family == direct_label::Family::RR
                   ? rrBatchSplitPlan(matched, instance, problem)
                   : std::nullopt;
    }
    dgrad::Plan plan;
    plan.launched = p;
    plan.geometry = matched.geometry;
    auto weights = dgrad::Buffer::W;
    if(launch->wfmtGrid)
    {
        // rr: the weight format (the "wfmt" launch, marked TRANSPOSE_RTC: a label kernel
        // loads it from its own sources, not as a helper) reads the dgrad's own filter
        // into the formatted weights at workspace offset 0, which the conv reads.
        plan.workspaces.push_back({dgrad::Buffer::WS_T, 0, launch->workspaceBytes});
        plan.steps.push_back(
            dgrad::makeStep(dgrad::PlanKernel::TRANSPOSE_RTC,
                            dgrad::Abi::TRANSFORM_RTC,
                            *launch->wfmtGrid,
                            launch->wfmtBlock,
                            {dgrad::Buffer::W, dgrad::Buffer::NONE, dgrad::Buffer::WS_T},
                            {launch->wfmtArgs[0], launch->wfmtArgs[1]}));
        weights = dgrad::Buffer::WS_T;
    }
    plan.steps.push_back(dgrad::makeStep(
        dgrad::PlanKernel::SELF,
        launch->abi == direct_label::Abi::DGRAD ? dgrad::Abi::DIRECT_DGRAD : dgrad::Abi::DIRECT_FWD,
        launch->grid,
        launch->block,
        {dgrad::Buffer::DY, weights, dgrad::Buffer::DX},
        std::vector<int32_t>(launch->kernargs.begin(), launch->kernargs.end())));
    return plan;
}

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch
/// contract that computes it: the dtype pinned, then the instance's plan, every helper
/// the plan launches present in its pack, and a transpose in its engine for every NCHW
/// operand.
template <const Engine& E>
std::optional<StagedPlan> aotKernelPlan(const MatchedProblem& matched,
                                        const KernelDefinition& kernel)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf<E>(kernel, scratch);
    if(prepared.dtype != dtypeName(matched.dtype)
       || (!prepared.instance && !prepared.flex && !prepared.label))
    {
        return std::nullopt;
    }
    // A forward flex kernel without wt in a single-launch pack (no transpose launch of its
    // own) reads the filter the merged prep launch flips for it: NCHW dY and W, groups 1.
    // A forward tap1d label kernel (the 1-D stride-1 dgrad as the forward over dY) reads
    // the same prep-flipped filter.
    const bool prepFlip
        = (prepared.flex && !prepared.flex->ds && !prepared.flex->wt && kernel.sources.empty())
          || (prepared.label
              && (prepared.label->family == direct_label::Family::TAP1D
                  || prepared.label->family == direct_label::Family::PP_FWD));
    // On an NHWC graph the same filter copy is made from KYXC (one prep launch).
    const bool flipNhwc = prepFlip && matched.layouts[0] == conv_aot::Layout::NHWC
                          && matched.layouts[1] == conv_aot::Layout::NHWC
                          && matched.layouts[2] == conv_aot::Layout::NHWC;
    // The pp forward label serves NHWC graphs only (NCHW graphs keep their candidate set).
    if(prepared.label && prepared.label->family == direct_label::Family::PP_FWD && !flipNhwc)
    {
        return std::nullopt;
    }
    if(prepFlip
       && ((!flipNhwc
            && (matched.layouts[0] != conv_aot::Layout::NCHW
                || matched.layouts[1] != conv_aot::Layout::NCHW))
           || matched.problem.groups != 1
           || !conv_nchw::flipFilterServed(E.name, archiveOf(kernel))))
    {
        return std::nullopt;
    }
    auto plan = prepared.flex    ? flexPlan(matched, *prepared.flex, prepFlip)
                : prepared.label ? directLabelPlan(matched, *prepared.label)
                                 : dgrad::instancePlan(matched.problem, *prepared.instance);
    if(!plan)
    {
        return std::nullopt;
    }
    for(const auto& step : plan->steps)
    {
        if(!prepared.flex && !prepared.label && step.kernel != dgrad::PlanKernel::SELF
           && !findHelper(kernel, prepared.dtype, *prepared.instance->direct, step.kernel))
        {
            return std::nullopt;
        }
    }
    // A flex kernel that stores dX NCHW (onchw) writes the graph's dX in place.
    const auto outNchw = prepared.outNchw;
    if(prepared.flex && prepared.flex->onchw
       && (outNchw == 0 || prepared.flex->splitC != 1
           || matched.layouts[2] != conv_aot::Layout::NCHW || matched.problem.strideH != 1
           || matched.problem.strideW != 1))
    {
        // an NCHW-store flex kernel serves an NCHW dX only (its plan is the forward over dY)
        return std::nullopt;
    }
    auto staging = stagingOf(matched, *plan, outNchw > 0, prepFlip, flipNhwc);
    // An all-NHWC graph stages nothing: skip resolving the archive (filesystem calls) per
    // candidate kernel.
    if(!staging.operands.empty() && !conv_nchw::stagingVariants(E.name, archiveOf(kernel), staging))
    {
        return std::nullopt;
    }
    return StagedPlan{std::move(*plan), std::move(staging)};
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
    // Deterministic fallback only; a trained ranker or BenchmarkPlan replaces it. Only
    // kernels the matcher admitted are scored, so a refusal (and every helper) ranks last.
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
    const auto& prepared = preparedOf<E>(kernel, scratch);
    if(prepared.flex)
    {
        // Flex: unranked here (the trained ranker orders the catalog).
        return -0.25;
    }
    if(!prepared.instance)
    {
        // A generic label kernel: unranked here (the trained ranker orders the catalog).
        return -0.5;
    }
    return dgrad::planScore(
        *prepared.instance, plan->plan, context.deviceProperties.multiProcessorCount);
}

/// @p message prefixed with @p engine's name.
std::string engineMessage(const Engine& engine, std::string_view message)
{
    return std::string(engine.name) + " " + std::string(message);
}

void requireBindings(const Engine& engine, const BoundTokens& bound, const Binding& binding)
{
    if(tryGetBoundInt(bound, engine.dyToken) != std::optional<int64_t>(binding.dy)
       || tryGetBoundInt(bound, engine.wToken) != std::optional<int64_t>(binding.w)
       || tryGetBoundInt(bound, engine.dxToken) != std::optional<int64_t>(binding.dx))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            engineMessage(engine, "dispatch requires this graph matcher's tensor bindings"));
    }
}

using conv_aot::directArguments;

/// The signature of a step's ABI: the 44-argument dgrad implicit-GEMM block (sub_gemm_buf
/// a device pointer, num_sub_gemms last), the 20-argument direct dgrad block, the forward
/// direct block, and the weight transforms' (A*, D*, A_bytes, D_bytes) with, for the
/// runtime-channel ones, p_cpg and p_kpg.
const std::vector<KernelArgument>& stepSignature(dgrad::Abi abi)
{
    static const auto s_implicit = [] {
        auto arguments = directArguments({"dY", "W", "dX", "dY_bytes", "W_bytes", "dX_bytes"},
                                         dgrad::IMPLICIT_GEMM_KERNARG_NAMES);
        arguments.push_back({"sub_gemm_buf", true});
        arguments.push_back({"num_sub_gemms", false});
        return kernelSignature(arguments);
    }();
    static const auto s_directDgrad = kernelSignature(directArguments(
        {"A", "B", "D", "A_bytes", "B_bytes", "D_bytes"}, dgrad::DIRECT_DGRAD_KERNARG_NAMES));
    static const auto s_directFwd = kernelSignature(directArguments(
        {"A", "B", "D", "A_bytes", "B_bytes", "D_bytes"}, dgrad::DIRECT_KERNARG_NAMES));
    static const auto s_transform
        = kernelSignature({{"A", true}, {"D", true}, {"A_bytes", false}, {"D_bytes", false}});
    static const auto s_transformRtc = kernelSignature({{"A", true},
                                                        {"D", true},
                                                        {"A_bytes", false},
                                                        {"D_bytes", false},
                                                        {"p_cpg", false},
                                                        {"p_kpg", false}});
    switch(abi)
    {
    case dgrad::Abi::IMPLICIT:
        return s_implicit;
    case dgrad::Abi::DIRECT_DGRAD:
        return s_directDgrad;
    case dgrad::Abi::DIRECT_FWD:
        return s_directFwd;
    case dgrad::Abi::TRANSFORM:
        return s_transform;
    case dgrad::Abi::TRANSFORM_RTC:
    default:
        return s_transformRtc;
    }
}

IngestorKernelCode loadKernel(const compilation::KpackKernelLoader& loader,
                              const MatchContext& context,
                              const KernelDefinition& kernel,
                              const dgrad::Step& step)
{
    return conv_aot::loadStepKernel(loader, context, kernel, step, stepSignature(step.abi));
}

/// One step of a prepared plan: its loaded kernel and the step it runs.
struct PreparedStep
{
    IngestorKernelCode code;
    dgrad::Step step;
};

namespace table_upload = hkp_conv_dgrad_table_upload;

/// The signature of ConvDgradTableUpload (ConvDgradTableUploadContract.hpp): the
/// destination, the word count and one chunk by value.
const std::vector<KernelArgument>& tableUploadSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, "destination"},
        {"by_value", static_cast<uint32_t>(sizeof(int32_t)), 8, "words"},
        {"by_value", static_cast<uint32_t>(sizeof(table_upload::Chunk)), 12, "chunk"}};
    return s_signature;
}

IngestorKernelCode loadTableUpload(const compilation::KpackKernelLoader& loader,
                                   const MatchContext& context,
                                   const KernelDefinition& kernel)
{
    auto code = buildIngestorKernelCode(loader, context, kernel, tableUploadSignature());
    code.setBlockSize(static_cast<unsigned int>(table_upload::BLOCK_THREADS), 1, 1);
    code.setGridSize(1, 1, 1);
    code.setSharedMemBytes(0);
    return code;
}

/// One launch of the table-upload kernel: @c words words of @c chunk written at
/// @c offset bytes into the SUB_GEMM region.
struct TableChunk
{
    int64_t offset;
    int32_t words;
    table_upload::Chunk chunk;
};

/// The plan's SUB_GEMM region as table-upload launches: every implicit step's record table
/// at its tableOffset, cut into chunks the kernel takes by value. The region lives in the
/// caller's workspace and launch() writes it there on the launch stream, ahead of the
/// steps: a provider allocates nothing outside the caller's buffers, a device allocation
/// or a blocking copy at plan build or destroy would invalidate another thread's
/// global-mode stream capture, and a copy from host memory at launch waits on the host for
/// the stream's earlier work. Empty when no step is implicit GEMM.
std::vector<TableChunk> tableChunks(const dgrad::Plan& plan)
{
    const auto region = plan.workspace(dgrad::Buffer::SUB_GEMM);
    if(!region)
    {
        return {};
    }
    std::vector<int32_t> image(static_cast<size_t>(region->bytes) / sizeof(int32_t));
    for(const auto& step : plan.steps)
    {
        if(step.abi == dgrad::Abi::IMPLICIT)
        {
            std::copy(step.table.begin(),
                      step.table.end(),
                      image.begin()
                          + static_cast<std::ptrdiff_t>(step.tableOffset)
                                / static_cast<std::ptrdiff_t>(sizeof(int32_t)));
        }
    }
    std::vector<TableChunk> chunks;
    for(size_t first = 0; first < image.size(); first += table_upload::CHUNK_WORDS)
    {
        const auto words
            = std::min(image.size() - first, static_cast<size_t>(table_upload::CHUNK_WORDS));
        TableChunk chunk{
            static_cast<int64_t>(first * sizeof(int32_t)), static_cast<int32_t>(words), {}};
        std::copy_n(image.begin() + static_cast<std::ptrdiff_t>(first), words, chunk.chunk.words);
        chunks.push_back(chunk);
    }
    return chunks;
}

/// The plan's record tables in a device buffer the plan owns: the tables depend on the
/// problem's shape alone, so they are written once at plan build and read by every launch,
/// which then needs no upload kernel. The buffer is allocated with this thread's capture
/// mode relaxed and filled by an asynchronous copy on a private non-blocking stream: a
/// synchronous copy runs on the legacy stream, which would depend on (and so invalidate)
/// another thread's global-mode stream capture. A
/// failed allocation or copy leaves the table empty and launch() falls back to writing the
/// tables into the caller's workspace.
class DeviceTable
{
public:
    DeviceTable(const std::vector<TableChunk>& chunks, int64_t bytes)
    {
        if(chunks.empty() || bytes <= 0 || hipGetDevice(&_device) != hipSuccess)
        {
            return;
        }
        std::vector<int32_t> image(static_cast<size_t>(bytes) / sizeof(int32_t), 0);
        for(const auto& chunk : chunks)
        {
            std::copy_n(chunk.chunk.words,
                        chunk.words,
                        image.begin()
                            + static_cast<std::ptrdiff_t>(chunk.offset)
                                  / static_cast<std::ptrdiff_t>(sizeof(int32_t)));
        }
        hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
        (void)hipThreadExchangeStreamCaptureMode(&mode);
        void* device = nullptr;
        hipStream_t copyStream = nullptr;
        if(hipMalloc(&device, static_cast<size_t>(bytes)) == hipSuccess)
        {
            const bool copied
                = hipStreamCreateWithFlags(&copyStream, hipStreamNonBlocking) == hipSuccess
                  && hipMemcpyAsync(device,
                                    image.data(),
                                    static_cast<size_t>(bytes),
                                    hipMemcpyHostToDevice,
                                    copyStream)
                         == hipSuccess
                  && hipStreamSynchronize(copyStream) == hipSuccess;
            if(copyStream != nullptr)
            {
                (void)hipStreamDestroy(copyStream);
            }
            if(copied)
            {
                _ptr = device;
            }
            else
            {
                (void)hipFree(device);
            }
        }
        (void)hipThreadExchangeStreamCaptureMode(&mode);
    }
    ~DeviceTable()
    {
        if(_ptr != nullptr)
        {
            hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
            (void)hipThreadExchangeStreamCaptureMode(&mode);
            (void)hipFree(_ptr);
            (void)hipThreadExchangeStreamCaptureMode(&mode);
        }
    }
    DeviceTable(const DeviceTable&) = delete;
    DeviceTable& operator=(const DeviceTable&) = delete;

    /// The table's device address, or nullptr when it is absent or the current device is
    /// not the one it was built on.
    char* get() const
    {
        int device = -1;
        if(_ptr == nullptr || hipGetDevice(&device) != hipSuccess || device != _device)
        {
            return nullptr;
        }
        return static_cast<char*>(_ptr);
    }

private:
    void* _ptr = nullptr;
    int _device = -1;
};

class PreparedConvDgrad : public PreparedDispatch
{
public:
    PreparedConvDgrad(Binding binding,
                      std::array<int64_t, 3> bytes,
                      std::vector<PreparedStep> steps,
                      std::vector<dgrad::Workspace> workspaces,
                      std::optional<IngestorKernelCode> tableUpload,
                      std::vector<TableChunk> tables,
                      bool zeroDx,
                      conv_nchw::Staging staging,
                      std::vector<conv_nchw::PreparedTranspose> transposes)
        : _binding(binding)
        , _bytes(bytes)
        , _steps(std::move(steps))
        , _workspaces(std::move(workspaces))
        , _tableUpload(std::move(tableUpload))
        , _tables(std::move(tables))
        , _zeroDx(zeroDx)
        , _staging(std::move(staging))
        , _transposes(std::move(transposes))
    {
    }

    const Binding& binding() const
    {
        return _binding;
    }
    /// dY, W, dX storage sizes in bytes.
    const std::array<int64_t, 3>& bytes() const
    {
        return _bytes;
    }
    const std::vector<PreparedStep>& steps() const
    {
        return _steps;
    }
    /// The plan's regions of the caller's workspace, SUB_GEMM among them.
    const std::vector<dgrad::Workspace>& workspaces() const
    {
        return _workspaces;
    }
    /// The loaded table-upload kernel, present exactly when tables() is not empty.
    const std::optional<IngestorKernelCode>& tableUpload() const
    {
        return _tableUpload;
    }
    /// The SUB_GEMM region's launches (tableChunks), empty when no step is implicit GEMM.
    const std::vector<TableChunk>& tables() const
    {
        return _tables;
    }
    bool zeroDx() const
    {
        return _zeroDx;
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
    /// The inputs' transposes, the dX zero fill and the table as one launch, when merged.
    const std::optional<conv_nchw::PreparedPrep>& prep() const
    {
        return _prep;
    }
    void setPrep(std::optional<conv_nchw::PreparedPrep> prep)
    {
        _prep = std::move(prep);
    }
    /// A flex split-C plan's fold and dX's transpose as one launch, when fused (the plan's
    /// last step, the fold, is then not launched).
    const std::optional<conv_nchw::PreparedTail>& tail() const
    {
        return _tail;
    }
    void setTail(std::optional<conv_nchw::PreparedTail> tail)
    {
        _tail = std::move(tail);
    }
    /// Builds the plan-owned table buffer (see DeviceTable) for a plan whose table is not
    /// written by the merged prep launch.
    void buildDeviceTable()
    {
        if(_tables.empty() || (_prep && _prep->plan.tableTask >= 0))
        {
            return;
        }
        for(const auto& region : _workspaces)
        {
            if(region.name == dgrad::Buffer::SUB_GEMM)
            {
                _deviceTable = std::make_shared<DeviceTable>(_tables, region.bytes);
            }
        }
    }
    const DeviceTable* deviceTable() const
    {
        return _deviceTable.get();
    }

private:
    Binding _binding;
    std::array<int64_t, 3> _bytes;
    // Holds every program/module and kernel view; owns no MatchContext data.
    std::vector<PreparedStep> _steps;
    std::vector<dgrad::Workspace> _workspaces;
    std::optional<IngestorKernelCode> _tableUpload;
    std::vector<TableChunk> _tables;
    std::shared_ptr<DeviceTable> _deviceTable;
    bool _zeroDx;
    conv_nchw::Staging _staging;
    std::vector<conv_nchw::PreparedTranspose> _transposes;
    std::optional<conv_nchw::PreparedPrep> _prep;
    std::optional<conv_nchw::PreparedTail> _tail;
};

/// Implicit-GEMM kernel launches this plugin has made, over the process: one per batch
/// slice. Read by tests only (convDgradAotImplicitLaunchCountForTesting).
std::atomic<int64_t>& implicitLaunchCount()
{
    static std::atomic<int64_t> s_count{0};
    return s_count;
}

/// The launches of an rr label kernel's `sources` (convolution_direct_label.RR_LAUNCHES).
constexpr const char* LABEL_RR_WFMT_LAUNCH = "wfmt";
constexpr const char* LABEL_RR_CONV_LAUNCH = "conv";

/// The launches of a flex kernel's `sources` (make_conv_flex_kdp.py): none for a single
/// launch, else transpose (no wt), conv and reduce (split-C).
constexpr const char* FLEX_TRANSPOSE_LAUNCH = "transpose";
constexpr const char* FLEX_CONV_LAUNCH = "conv";
constexpr const char* FLEX_REDUCE_LAUNCH = "reduce";

std::set<std::string> flexLaunchNames(const dgrad::Plan& plan)
{
    std::set<std::string> names;
    for(const auto& step : plan.steps)
    {
        if(step.kernel == dgrad::PlanKernel::FLEX_TRANSPOSE)
        {
            names.insert(FLEX_TRANSPOSE_LAUNCH);
        }
        else if(step.kernel == dgrad::PlanKernel::FLEX_REDUCE)
        {
            names.insert(FLEX_REDUCE_LAUNCH);
        }
    }
    if(!names.empty())
    {
        names.insert(FLEX_CONV_LAUNCH);
    }
    return names;
}

template <const Engine& E>
class ConvDgradDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    /// @p launchNames: the launches every kernel of a pack this handler dispatches declares
    /// (empty for single-launch packs; "wfmt" and "conv" for the rr label packs; the flex
    /// packs' plan launches).
    explicit ConvDgradDispatchHandler(const compilation::KpackKernelLoader& loader,
                                      std::set<std::string> launchNames = {})
        : _loader(loader)
        , _launchNames(std::move(launchNames))
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _launchNames;
    }

    /// The plan's caller workspace: implicit GEMM's record tables (SUB_GEMM), the MFMA
    /// pipelines' transposed (and reorganized) weights, then the NHWC copies of the
    /// graph's NCHW operands; none for the single-kernel direct pipelines on NHWC. A
    /// kernel the graph does not admit needs none: prepare() refuses it.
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
        // A flex kernel launches through the handler of exactly its plan's launches, a
        // two-launch label kernel (rr) through the handler of its "wfmt" and "conv"
        // launches, every other kernel through the single-launch handler.
        const bool rrLabel = prepared.label && !kernel.sources.empty();
        if(prepared.flex ? flexLaunchNames(*plan) != _launchNames
           : rrLabel
               ? _launchNames != std::set<std::string>{LABEL_RR_WFMT_LAUNCH, LABEL_RR_CONV_LAUNCH}
               : !_launchNames.empty())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E, "kernel dispatched by a handler of other launches"));
        }
        // Read before the loop below moves each step (and its table) away.
        auto tables = tableChunks(*plan);
        std::optional<IngestorKernelCode> tableUpload;
        if(!tables.empty())
        {
            const auto helper = findTableUpload(kernel);
            if(!helper)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E,
                                  "implicit-GEMM instance has no table-upload kernel in its "
                                  "engine"));
            }
            tableUpload = loadTableUpload(_loader, context, *helper);
        }
        // This pack ships prebuilt code objects only; aotKernelPlan already refused every
        // other source kind. Each step loads its own kernel under its ABI's signature.
        std::vector<PreparedStep> steps;
        for(auto& step : plan->steps)
        {
            if(prepared.flex)
            {
                // A flex plan's own launches: `sources` of a multi-launch pack.
                const char* name
                    = step.kernel == dgrad::PlanKernel::FLEX_TRANSPOSE ? FLEX_TRANSPOSE_LAUNCH
                      : step.kernel == dgrad::PlanKernel::FLEX_REDUCE  ? FLEX_REDUCE_LAUNCH
                                                                       : FLEX_CONV_LAUNCH;
                const auto definition = _launchNames.empty() ? KernelDefinition(kernel)
                                                             : launchKernelDefinition(kernel, name);
                steps.push_back({loadKernel(_loader, context, definition, step), std::move(step)});
                continue;
            }
            if(prepared.label && !kernel.sources.empty())
            {
                // A two-launch label kernel (rr): both launches come from its own sources.
                const auto* launchName = step.kernel == dgrad::PlanKernel::SELF
                                             ? LABEL_RR_CONV_LAUNCH
                                             : LABEL_RR_WFMT_LAUNCH;
                steps.push_back(
                    {loadKernel(_loader, context, launchKernelDefinition(kernel, launchName), step),
                     std::move(step)});
                continue;
            }
            if(step.kernel == dgrad::PlanKernel::SELF)
            {
                steps.push_back({loadKernel(_loader, context, kernel, step), std::move(step)});
                continue;
            }
            const auto helper
                = findHelper(kernel, prepared.dtype, *prepared.instance->direct, step.kernel);
            if(!helper)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E, "MFMA instance has no weight-transform helper in its pack"));
            }
            steps.push_back({loadKernel(_loader, context, *helper, step), std::move(step)});
        }
        auto transposes = conv_nchw::prepareTransposes(
            _loader, context, E.name, archiveOf(kernel), staged->staging);
        // The input transposes, the dX zero fill and a one-chunk table as one launch; a
        // longer table keeps its own launches.
        std::vector<int32_t> tableWords;
        if(tables.size() == 1 && tables.front().offset == 0)
        {
            const auto& chunk = tables.front();
            tableWords.assign(chunk.chunk.words, chunk.chunk.words + chunk.words);
        }
        const int64_t zeroBytes = plan->zeroDx ? matched->geometry.tensorBytes[2] : 0;
        auto prep = conv_nchw::preparePrep(
            _loader, context, E.name, archiveOf(kernel), staged->staging, zeroBytes, tableWords);
        if(!prep && !tableWords.empty())
        {
            prep = conv_nchw::preparePrep(
                _loader, context, E.name, archiveOf(kernel), staged->staging, zeroBytes, {});
        }
        // A flex split-C plan on a staged dX: its fold of the slabs, the cast and dX's
        // transpose as one launch.
        std::optional<conv_nchw::PreparedTail> tail;
        if(prepared.flex && !steps.empty()
           && steps.back().step.kernel == dgrad::PlanKernel::FLEX_REDUCE
           && steps.back().step.buffers[0] == dgrad::Buffer::WS_SPLIT
           && steps.back().step.buffers[2] == dgrad::Buffer::DX && !steps.back().step.views[0]
           && !steps.back().step.views[2])
        {
            const auto* dxStaged = staged->staging.find(2);
            const dgrad::Workspace* split = nullptr;
            for(const auto& entry : plan->workspaces)
            {
                if(entry.name == dgrad::Buffer::WS_SPLIT)
                {
                    split = &entry;
                }
            }
            if(dxStaged != nullptr && !dxStaged->input && split != nullptr)
            {
                const auto& t = dxStaged->transpose;
                const int64_t elems = t.batch * t.rows * t.cols;
                if(elems > 0 && split->bytes % (elems * 4) == 0 && split->bytes / (elems * 4) >= 1)
                {
                    tail = conv_nchw::prepareTail(_loader,
                                                  context,
                                                  E.name,
                                                  archiveOf(kernel),
                                                  staged->staging,
                                                  {split->bytes / (elems * 4),
                                                   elems,
                                                   std::numeric_limits<int32_t>::max(),
                                                   0,
                                                   t.rows * t.cols,
                                                   prepared.dtype == "bf16"});
                }
            }
        }
        // A flipped filter copy has no launch of its own: the merged prep makes it.
        const bool flipStaged = std::any_of(staged->staging.operands.begin(),
                                            staged->staging.operands.end(),
                                            [](const auto& operand) { return operand.flip; });
        if(flipStaged && !prep)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E, "the flipped filter copy needs the merged prep launch"));
        }
        auto dgradPrepared = std::make_unique<PreparedConvDgrad>(matched->binding,
                                                                 matched->geometry.tensorBytes,
                                                                 std::move(steps),
                                                                 std::move(plan->workspaces),
                                                                 std::move(tableUpload),
                                                                 std::move(tables),
                                                                 plan->zeroDx,
                                                                 std::move(staged->staging),
                                                                 std::move(transposes));
        dgradPrepared->setPrep(std::move(prep));
        dgradPrepared->setTail(std::move(tail));
        dgradPrepared->buildDeviceTable();
        return dgradPrepared;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& dgradPrepared = dynamic_cast<const PreparedConvDgrad&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, engineMessage(E, "requires device buffers"));
        }
        const auto& binding = dgradPrepared.binding();
        void* dy
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers).ptr;
        void* w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers).ptr;
        void* dx
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dx, deviceBuffers, numDeviceBuffers).ptr;
        for(const auto* ptr : {dy, w, dx})
        {
            if(ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E, "requires non-null device pointers aligned to 16 bytes"));
            }
        }
        const auto& bytes = dgradPrepared.bytes();
        const std::array<uintptr_t, 3> addresses{reinterpret_cast<uintptr_t>(dy),
                                                 reinterpret_cast<uintptr_t>(w),
                                                 reinterpret_cast<uintptr_t>(dx)};
        if(!dgrad::bufferRangesDoNotOverlap(addresses, bytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E,
                              "requires nonoverlapping gradient, filter, and input-gradient "
                              "storage"));
        }
        const auto& workspaces = dgradPrepared.workspaces();
        const auto& staging = dgradPrepared.staging();
        if((!workspaces.empty() || !staging.operands.empty())
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E, "requires a workspace aligned to 16 bytes"));
        }
        // The whole workspace (the plan's regions, then the NHWC copies) against the graph's
        // tensors: the steps below see only the copies, so they cannot tell that an input
        // transpose would write over an NCHW input not read yet, or that a record table
        // would land in a tensor.
        if(!conv_aot::workspaceOverlapsNoTensor(
               addresses, bytes, reinterpret_cast<uintptr_t>(workspace), staging.workspaceBytes))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E,
                              "requires a workspace that overlaps no gradient, filter, or "
                              "input-gradient tensor"));
        }
        // Each buffer a step can bind, with its size: the graph tensors (or their NHWC
        // copies) and the regions of the caller's workspace.
        const std::array<void*, 3> tensors{dy, w, dx};
        const auto operands = conv_nchw::kernelOperands(staging, tensors, workspace);
        const auto region = [&](dgrad::Buffer name) -> std::pair<char*, int64_t> {
            switch(name)
            {
            case dgrad::Buffer::DY:
                return {static_cast<char*>(operands[0]), bytes[0]};
            case dgrad::Buffer::W:
                return {static_cast<char*>(operands[1]), bytes[1]};
            case dgrad::Buffer::DX:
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
        // Every step below goes on the launch stream, so the plan stays stream-ordered.
        const auto stream = handle.getStream();
        // The NCHW inputs into their NHWC copies, ahead of every step that reads them; with
        // the dX zero fill and the table in the same launch where they merged.
        const auto& merged = dgradPrepared.prep();
        const bool zeroMerged = merged && merged->plan.zeroTask >= 0;
        const bool tableMerged = merged && merged->plan.tableTask >= 0;
        if(merged)
        {
            conv_nchw::launchPrep(*merged,
                                  stream,
                                  tensors,
                                  workspace,
                                  zeroMerged ? operands[2] : nullptr,
                                  tableMerged ? region(dgrad::Buffer::SUB_GEMM).first : nullptr);
        }
        else
        {
            conv_nchw::launchInputTransposes(
                dgradPrepared.transposes(), stream, tensors, workspace);
        }
        if(dgradPrepared.zeroDx() && !zeroMerged)
        {
            // The records leave some dX rows or columns unwritten (a strided problem whose
            // filter misses a residue): _dx_fully_written.
            checkHip(hipMemsetAsync(operands[2], 0, static_cast<size_t>(bytes[2]), stream),
                     "dX zero-fill");
        }
        // Every launch writes the record tables: the caller may reuse its workspace for
        // anything between launches. Each chunk reaches the device as kernel arguments,
        // which the launch copies, so nothing here waits on the host and a graph captured
        // from this launch holds no reference to host memory.
        char* tables = nullptr;
        if(const auto& chunks = dgradPrepared.tables(); !chunks.empty() && tableMerged)
        {
            tables = region(dgrad::Buffer::SUB_GEMM).first;
        }
        else if(!chunks.empty() && dgradPrepared.deviceTable() != nullptr
                && dgradPrepared.deviceTable()->get() != nullptr)
        {
            // The plan's own copy of the tables: no upload launch.
            tables = dgradPrepared.deviceTable()->get();
        }
        else if(!chunks.empty())
        {
            tables = region(dgrad::Buffer::SUB_GEMM).first;
            const auto& upload = dgradPrepared.tableUpload()->kernelForStream(stream);
            for(const auto& chunk : chunks)
            {
                void* destination = tables + chunk.offset;
                std::array<void*, 3> params{static_cast<void*>(&destination),
                                            const_cast<int32_t*>(&chunk.words),
                                            const_cast<table_upload::Chunk*>(&chunk.chunk)};
                upload.launchWithParams(stream, params.data());
            }
        }
        const auto& tail = dgradPrepared.tail();
        const auto& allSteps = dgradPrepared.steps();
        const size_t launchedSteps = allSteps.size() - (tail ? 1 : 0);
        for(size_t stepIndex = 0; stepIndex < launchedSteps; ++stepIndex)
        {
            const auto& [code, step] = allSteps[stepIndex];
            // The step's record table, uploaded above.
            void* table = step.abi == dgrad::Abi::IMPLICIT ? tables + step.tableOffset : nullptr;
            // The operands, each through the step's view of it where it has one.
            std::array<void*, 3> pointers{};
            std::array<int32_t, 3> sizes{};
            for(size_t i = 0; i < step.buffers.size(); ++i)
            {
                if(step.buffers[i] == dgrad::Buffer::NONE)
                {
                    continue;
                }
                auto [base, size] = region(step.buffers[i]);
                if(const auto& view = step.views[i])
                {
                    base += view->offset;
                    size = view->bytes;
                }
                pointers[i] = base;
                sizes[i] = static_cast<int32_t>(size);
            }
            std::vector<void*> params;
            if(step.abi == dgrad::Abi::TRANSFORM || step.abi == dgrad::Abi::TRANSFORM_RTC)
            {
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(pointers.data() + 2),
                          static_cast<void*>(sizes.data()),
                          static_cast<void*>(sizes.data() + 2)};
            }
            else
            {
                params = {static_cast<void*>(pointers.data()),
                          static_cast<void*>(pointers.data() + 1),
                          static_cast<void*>(pointers.data() + 2),
                          static_cast<void*>(sizes.data()),
                          static_cast<void*>(sizes.data() + 1),
                          static_cast<void*>(sizes.data() + 2)};
            }
            // Every value but num_sub_gemms, which follows the table pointer.
            const auto plain
                = step.abi == dgrad::Abi::IMPLICIT ? step.values.size() - 1 : step.values.size();
            for(size_t i = 0; i < plain; ++i)
            {
                params.push_back(const_cast<int32_t*>(&step.values[i]));
            }
            if(step.abi == dgrad::Abi::IMPLICIT)
            {
                params.push_back(static_cast<void*>(&table));
                params.push_back(const_cast<int32_t*>(&step.values.back()));
            }
            code.kernelForStream(stream).launchWithParams(stream, params.data());
            if(step.abi == dgrad::Abi::IMPLICIT)
            {
                implicitLaunchCount().fetch_add(1, std::memory_order_relaxed);
            }
        }
        if(tail)
        {
            // The split-C fold and cast, stored straight into the NCHW dX.
            conv_nchw::launchTail(*tail, stream, region(dgrad::Buffer::WS_SPLIT).first, tensors);
            return;
        }
        // An NCHW dX out of its NHWC copy, after the last step wrote it.
        conv_nchw::launchOutputTransposes(dgradPrepared.transposes(), stream, tensors, workspace);
    }

private:
    const compilation::KpackKernelLoader& _loader;
    std::set<std::string> _launchNames;
};

/// The engine's kpack loader, shared by its dispatch handlers.
template <const Engine& E>
const compilation::KpackKernelLoader& kpackLoader()
{
    // The registries retain non-owning pointers; both dependencies live for the process,
    // including across provider handle destruction and recreation.
    static const compilation::KpackKernelLoader s_loader(E.moduleCache());
    return s_loader;
}

template <const Engine& E>
const ConvDgradDispatchHandler<E>& dispatchHandler()
{
    static const ConvDgradDispatchHandler<E> s_handler(kpackLoader<E>());
    return s_handler;
}

/// The flex packs' handlers (Engine::flexRtcDispatchSymbol, flexSplitCDispatchSymbol): a
/// flex dgrad kernel without wt (its filter transpose, then the conv) and a split-C flex
/// kernel (the conv, then the fold).
template <const Engine& E>
const ConvDgradDispatchHandler<E>& flexRtcDispatchHandler()
{
    static const ConvDgradDispatchHandler<E> s_handler(kpackLoader<E>(),
                                                       {FLEX_TRANSPOSE_LAUNCH, FLEX_CONV_LAUNCH});
    return s_handler;
}

template <const Engine& E>
const ConvDgradDispatchHandler<E>& flexSplitCDispatchHandler()
{
    static const ConvDgradDispatchHandler<E> s_handler(kpackLoader<E>(),
                                                       {FLEX_CONV_LAUNCH, FLEX_REDUCE_LAUNCH});
    return s_handler;
}

/// The rr label packs' handler (Engine::labelRrDispatchSymbol): the weight format, then
/// the conv, both from the kernel's own sources.
template <const Engine& E>
const ConvDgradDispatchHandler<E>& labelRrDispatchHandler()
{
    static const ConvDgradDispatchHandler<E> s_handler(
        kpackLoader<E>(), {LABEL_RR_WFMT_LAUNCH, LABEL_RR_CONV_LAUNCH});
    return s_handler;
}

/// The candidate filter: on the gfx950 engine, the cold-dominance refusal
/// (conv_cold_refusal) for NHWC 3x3 stride-1 dilation-1 problems; every other serving
/// instance is a candidate and the ranker chooses.
template <const Engine& E>
std::vector<bool> aotCandidateFilter(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const std::vector<const KernelDefinition*>& candidates)
{
    std::vector<bool> keep(candidates.size(), true);
    if constexpr(&E == &GFX950_ENGINE)
    {
        if(const auto matched = matchedFromBound(E, context, bound))
        {
            const auto& p = matched->problem;
            const bool nhwc = matched->layouts[0] == conv_aot::Layout::NHWC
                              && matched->layouts[1] == conv_aot::Layout::NHWC
                              && matched->layouts[2] == conv_aot::Layout::NHWC;
            conv_cold_refusal::apply(nhwc && p.y == 3 && p.x == 3 && p.strideH == 1
                                         && p.strideW == 1 && p.dilationH == 1 && p.dilationW == 1,
                                     candidates,
                                     keep);
        }
    }
    return keep;
}

template <const Engine& E>
void registerSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(E.graphMatcherSymbol), &graphMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotKernelMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotCandidateFilter<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotPrepare<E>);
    scope.add(std::string(E.scoreSymbol), &aotScore<E>);
    scope.add(std::string(E.dispatchSymbol), &dispatchHandler<E>());
    if(!E.flexRtcDispatchSymbol.empty())
    {
        scope.add(std::string(E.flexRtcDispatchSymbol), &flexRtcDispatchHandler<E>());
    }
    if(!E.flexSplitCDispatchSymbol.empty())
    {
        scope.add(std::string(E.flexSplitCDispatchSymbol), &flexSplitCDispatchHandler<E>());
    }
    if(!E.labelRrDispatchSymbol.empty())
    {
        scope.add(std::string(E.labelRrDispatchSymbol), &labelRrDispatchHandler<E>());
    }
}

} // namespace

compilation::KpackModuleCache& gfx950ConvDgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx942ConvDgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx1250ConvDgradAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx950ConvDgradAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX950_ENGINE>(scope);
}

void registerGfx942ConvDgradAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX942_ENGINE>(scope);
}

void registerGfx1250ConvDgradAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX1250_ENGINE>(scope);
}

void resetGfx950ConvDgradAotModuleCache()
{
    gfx950ConvDgradAotKpackModuleCache().clear();
}

void resetGfx942ConvDgradAotModuleCache()
{
    gfx942ConvDgradAotKpackModuleCache().clear();
}

void resetGfx1250ConvDgradAotModuleCache()
{
    gfx1250ConvDgradAotKpackModuleCache().clear();
}

void setConvDgradAotBatchChunkByteLimitForTesting(int64_t limit)
{
    dgrad::batchChunkByteLimitForTesting() = limit;
}

int64_t convDgradAotImplicitLaunchCountForTesting()
{
    return implicitLaunchCount().load(std::memory_order_relaxed);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
