// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/hip_mlops_engine/HipMlopsKernelCompiler.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/descriptors/hip/conv_depthwise_generic/kernels/ConvDepthwiseGenericArgs.h"
#include "engines/kernel_ingestor_engine/packs/ConvDepthwiseGenericDetail.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file ConvDepthwiseGenericNative.cpp
 * @brief The native half of CONV_DEPTHWISE_GENERIC_FWD: graph matching, kernel matching, the
 *        variant score and dispatch of a general-shape 2D depthwise forward kernel.
 *
 * The kernel (descriptors/hip/conv_depthwise_generic/kernels) comes from the MIOpen solver
 * ConvGenericDepthwiseFwd2D (ROCm/rocm-libraries#13683). It has two variants. The direct
 * variant reads the input through the cache. The lds variant stages an input tile in LDS. The
 * launch rules (makeGenericConfig) and the variant heuristic (genericPrefersLds) are the
 * solver's, so the default ranking picks what the solver's HeuristicInit picks. Autotune can
 * still time both.
 *
 * The kernel bakes the filter, stride, dilation and outputs per thread into the binary, so
 * HIPRTC compiles it once per geometry.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace conv_depthwise_generic::detail;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.conv_depthwise_generic_fwd.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.conv_depthwise_generic.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.conv_depthwise_generic.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.conv_depthwise_generic.dispatch";

// Tokens the graph match binds.
constexpr std::string_view IN_TOKEN = "conv_depthwise_generic.in.uid";
constexpr std::string_view FILTER_TOKEN = "conv_depthwise_generic.filter.uid";
constexpr std::string_view OUT_TOKEN = "conv_depthwise_generic.out.uid";
constexpr std::string_view DTYPE_TOKEN = "conv_depthwise_generic.dtype";
constexpr std::string_view DIRECTION_TOKEN = "conv_depthwise_generic.direction";
constexpr std::string_view FLOPS_TOKEN = "conv_depthwise_generic.flops";

/// x, w and y are all rank 4 (NCHW, C1HW, NCHW) with two spatial axes.
constexpr size_t SUPPORTED_RANK = 4;
constexpr size_t SUPPORTED_SPATIAL_RANK = 2;

/// The problem the graph describes: geometry, element type and operand uids.
struct DepthwiseProblem
{
    DepthwiseArgs args;
    data_objects::DataType dataType = data_objects::DataType::HALF;
    int64_t inUid = 0;
    int64_t filterUid = 0;
    int64_t outUid = 0;
};

// ---------------------------------------------------------------------------
// Graph parsing
// ---------------------------------------------------------------------------

const data_objects::TensorAttributes* findTensor(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

/// The node this engine's matchers read, or nullptr if the graph is not a single
/// conv-forward node.
const data_objects::ConvolutionFwdAttributes* convFwdNode(const MatchContext& context)
{
    if(context.graph.nodeCount() != 1)
    {
        return nullptr;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::ConvolutionFwdAttributes)
    {
        return nullptr;
    }
    return &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
}

/// True when @p tensor is rank 4, holds packed row-major strides for its own dims, is real
/// device data and is HALF or BFLOAT16. The kernel takes no stride arguments, so a tensor
/// ordered NCHW but not contiguous would be read at the wrong offsets.
bool isSupportedOperand(const data_objects::TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != SUPPORTED_RANK
       || strides->size() != dims->size())
    {
        return false;
    }

    int64_t expectedStride = 1;
    for(size_t i = dims->size(); i-- > 0;)
    {
        const auto axis = static_cast<flatbuffers::uoffset_t>(i);
        const auto extent = dims->Get(axis);
        if(extent < 1 || extent > INT_LIMIT || strides->Get(axis) != expectedStride)
        {
            return false;
        }
        const auto next = pack_features::checkedMultiply(expectedStride, extent);
        if(!next.has_value())
        {
            return false;
        }
        expectedStride = *next;
    }

    // A pass-by-value scalar can also take a rank-4 shape. Its variant-pack slot holds a host
    // pointer, so the kernel cannot read it.
    if(tensor.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor))
    {
        return false;
    }

    const auto dataType = tensor.data_type();
    return dataType == data_objects::DataType::HALF || dataType == data_objects::DataType::BFLOAT16;
}

/// The two entries of @p values, or nullopt unless it holds exactly two values that fit int.
std::optional<std::pair<int, int>> spatialPair(const flatbuffers::Vector<int64_t>* values)
{
    if(values == nullptr || values->size() != SUPPORTED_SPATIAL_RANK)
    {
        return std::nullopt;
    }
    const auto first = values->Get(0);
    const auto second = values->Get(1);
    if(first < std::numeric_limits<int32_t>::min() || first > INT_LIMIT
       || second < std::numeric_limits<int32_t>::min() || second > INT_LIMIT)
    {
        return std::nullopt;
    }
    return std::make_pair(static_cast<int>(first), static_cast<int>(second));
}

/// The output extent of one spatial axis, or nullopt when the filter does not fit the
/// padded input.
std::optional<int64_t>
    outputExtent(int64_t in, int64_t pad, int64_t dilation, int64_t filter, int64_t stride)
{
    const int64_t span = in + 2 * pad - dilation * (filter - 1) - 1;
    if(span < 0)
    {
        return std::nullopt;
    }
    return span / stride + 1;
}

/// The 2D depthwise forward convolution the graph describes: a single cross-correlation
/// node, packed NCHW x and y, a C1HW filter with one filter per channel, symmetric padding,
/// one element type. nullopt for anything else.
std::optional<DepthwiseProblem> parseDepthwiseProblem(const MatchContext& context)
{
    const auto* attributes = convFwdNode(context);
    if(attributes == nullptr
       || attributes->conv_mode() != data_objects::ConvMode::CROSS_CORRELATION)
    {
        return std::nullopt;
    }

    const auto stride = spatialPair(attributes->stride());
    const auto dilation = spatialPair(attributes->dilation());
    const auto prePadding = spatialPair(attributes->pre_padding());
    const auto postPadding = spatialPair(attributes->post_padding());
    if(!stride.has_value() || !dilation.has_value() || !prePadding.has_value()
       || !postPadding.has_value() || *prePadding != *postPadding)
    {
        return std::nullopt;
    }

    const auto* x = findTensor(context, attributes->x_tensor_uid());
    const auto* w = findTensor(context, attributes->w_tensor_uid());
    const auto* y = findTensor(context, attributes->y_tensor_uid());
    if(x == nullptr || w == nullptr || y == nullptr || !isSupportedOperand(*x)
       || !isSupportedOperand(*w) || !isSupportedOperand(*y))
    {
        return std::nullopt;
    }
    if(x->data_type() != w->data_type() || x->data_type() != y->data_type())
    {
        return std::nullopt;
    }

    const auto* xDims = x->dims();
    const auto* wDims = w->dims();
    const auto* yDims = y->dims();

    DepthwiseProblem problem;
    auto& a = problem.args;
    // isSupportedOperand bounded every extent to [1, INT32_MAX].
    a.n = static_cast<int>(xDims->Get(0));
    a.c = static_cast<int>(xDims->Get(1));
    a.hi = static_cast<int>(xDims->Get(2));
    a.wi = static_cast<int>(xDims->Get(3));
    a.kh = static_cast<int>(wDims->Get(2));
    a.kw = static_cast<int>(wDims->Get(3));
    a.sh = stride->first;
    a.sw = stride->second;
    a.dh = dilation->first;
    a.dw = dilation->second;
    a.ph = prePadding->first;
    a.pw = prePadding->second;

    // One filter per channel: w is C x 1 x KH x KW. A channel multiplier or a grouped
    // convolution with more than one channel per group is a different kernel.
    if(wDims->Get(0) != a.c || wDims->Get(1) != 1)
    {
        return std::nullopt;
    }
    if(a.sh < 1 || a.sw < 1 || a.dh < 1 || a.dw < 1 || a.ph < 0 || a.pw < 0)
    {
        return std::nullopt;
    }

    const auto ho = outputExtent(a.hi, a.ph, a.dh, a.kh, a.sh);
    const auto wo = outputExtent(a.wi, a.pw, a.dw, a.kw, a.sw);
    if(!ho.has_value() || !wo.has_value() || *ho > INT_LIMIT || *wo > INT_LIMIT)
    {
        return std::nullopt;
    }
    a.ho = static_cast<int>(*ho);
    a.wo = static_cast<int>(*wo);

    // The kernel writes every output of the shape it computes, so y must be exactly that
    // shape.
    if(yDims->Get(0) != a.n || yDims->Get(1) != a.c || yDims->Get(2) != a.ho
       || yDims->Get(3) != a.wo)
    {
        return std::nullopt;
    }

    problem.dataType = x->data_type();
    problem.inUid = attributes->x_tensor_uid();
    problem.filterUid = attributes->w_tensor_uid();
    problem.outUid = attributes->y_tensor_uid();
    return problem;
}

// ---------------------------------------------------------------------------
// Device and problem gate (the launch rules are in ConvDepthwiseGenericDetail.hpp)
// ---------------------------------------------------------------------------

bool isGfx950(const std::string& arch)
{
    return arch == "gfx950" || arch.rfind("gfx950:", 0) == 0;
}

/// The depthwise convolution @p context's graph describes, when this engine serves it on this
/// device and at least one variant can launch it.
std::optional<DepthwiseProblem> problemFor(const MatchContext& context)
{
    if(!isGfx950(context.deviceProperties.gcnArchName))
    {
        return std::nullopt;
    }
    auto problem = parseDepthwiseProblem(context);
    if(!problem.has_value() || !shapeSupported(problem->args))
    {
        return std::nullopt;
    }
    if(!makeGenericConfig(problem->args, false).has_value()
       && !makeGenericConfig(problem->args, true).has_value())
    {
        return std::nullopt;
    }
    return problem;
}

// ---------------------------------------------------------------------------
// Matching and scoring
// ---------------------------------------------------------------------------

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto problem = problemFor(context);
    if(!problem.has_value())
    {
        return std::nullopt;
    }
    const auto& a = problem->args;
    BoundTokens bound;
    bound[std::string(IN_TOKEN)] = problem->inUid;
    bound[std::string(FILTER_TOKEN)] = problem->filterUid;
    bound[std::string(OUT_TOKEN)] = problem->outUid;
    bound[std::string(DTYPE_TOKEN)]
        = std::string(data_objects::EnumNameDataType(problem->dataType));
    bound[std::string(DIRECTION_TOKEN)] = std::string("FWD");
    // Two flops per multiply-accumulate, one per filter tap of every output element.
    const auto flops = pack_features::checkedProduct({2, a.n, a.c, a.ho, a.wo, a.kh, a.kw});
    if(flops.has_value())
    {
        bound[std::string(FLOPS_TOKEN)] = *flops;
    }
    return bound;
}

std::optional<bool> useLdsOf(const KernelDefinition& kernel)
{
    const auto variant = kernel.tryGetMetadata("variant");
    const auto* name = variant.has_value() ? std::get_if<std::string>(&*variant) : nullptr;
    if(name == nullptr)
    {
        return std::nullopt;
    }
    if(*name == "direct")
    {
        return false;
    }
    if(*name == "lds")
    {
        return true;
    }
    return std::nullopt;
}

/// The launch @p kernel runs @p problem with, or nullopt when the kernel does not serve it or
/// its metadata is malformed.
std::optional<GenericConfig> launchOf(const KernelDefinition& kernel,
                                      const DepthwiseProblem& problem)
{
    try
    {
        const auto useLds = useLdsOf(kernel);
        if(!useLds.has_value()
           || kernel.getStringMetadata("dtype") != data_objects::EnumNameDataType(problem.dataType)
           || kernel.getStringMetadata("direction") != "FWD")
        {
            return std::nullopt;
        }
        return makeGenericConfig(problem.args, *useLds);
    }
    catch(const std::out_of_range&)
    {
        return std::nullopt;
    }
    catch(const std::invalid_argument&)
    {
        return std::nullopt;
    }
}

/// Kernel-scoped applicability: the kernel's dtype and direction match, and its variant can
/// launch the problem.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto problem = problemFor(context);
    return problem.has_value() && launchOf(kernel, *problem).has_value();
}

/// 1 for the variant the solver's heuristic picks, 0 for the other.
double variantScore(const MatchContext& context,
                    const BoundTokens& /*bound*/,
                    const KernelDefinition& kernel)
{
    const auto problem = problemFor(context);
    const auto useLds = useLdsOf(kernel);
    if(!problem.has_value() || !useLds.has_value())
    {
        return 0.0;
    }
    return isPreferredVariant(problem->args, *useLds) ? 1.0 : 0.0;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

std::string elementTypeFor(const std::string& dtype)
{
    if(dtype == "HALF")
    {
        return "_Float16";
    }
    if(dtype == "BFLOAT16")
    {
        return "__bf16";
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "conv_depthwise_generic kernel declares unsupported dtype '" + dtype + "'");
}

/// The argument the kernel takes. Only consulted for a prebuilt kernel.
const std::vector<KernelArgument>& kernelSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"by_value", static_cast<uint32_t>(sizeof(ConvDepthwiseGenericArgs)), 0, ""}};
    return s_signature;
}

class PreparedConvDepthwiseGeneric : public IngestorPreparedDispatch
{
public:
    PreparedConvDepthwiseGeneric(IngestorKernelCode code,
                                 ConvDepthwiseGenericArgs args,
                                 int64_t inUid,
                                 int64_t filterUid,
                                 int64_t outUid)
        : _code(std::move(code))
        , _args(args)
        , _inUid(inUid)
        , _filterUid(filterUid)
        , _outUid(outUid)
    {
    }

    const IngestorKernelCode& kernelCode() const override
    {
        return _code;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    ConvDepthwiseGenericArgs argsFor(const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                     uint32_t numDeviceBuffers) const
    {
        ConvDepthwiseGenericArgs args = _args;
        args.in = hipdnn_plugin_sdk::findDeviceBuffer(_inUid, deviceBuffers, numDeviceBuffers).ptr;
        args.filter
            = hipdnn_plugin_sdk::findDeviceBuffer(_filterUid, deviceBuffers, numDeviceBuffers).ptr;
        args.out
            = hipdnn_plugin_sdk::findDeviceBuffer(_outUid, deviceBuffers, numDeviceBuffers).ptr;
        return args;
    }

private:
    IngestorKernelCode _code;
    ConvDepthwiseGenericArgs _args;
    int64_t _inUid;
    int64_t _filterUid;
    int64_t _outUid;
};

class ConvDepthwiseGenericDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    ConvDepthwiseGenericDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                        const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto problem = problemFor(context);
        const auto launch
            = problem.has_value() ? launchOf(kernel, *problem) : std::optional<GenericConfig>{};
        const auto in = tryGetBoundInt(bound, IN_TOKEN);
        const auto filter = tryGetBoundInt(bound, FILTER_TOKEN);
        const auto out = tryGetBoundInt(bound, OUT_TOKEN);
        if(!launch.has_value() || !in.has_value() || !filter.has_value() || !out.has_value()
           || *in != problem->inUid || *filter != problem->filterUid || *out != problem->outUid)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "conv_depthwise_generic dispatch was given a graph or config its matchers did not "
                "admit");
        }
        const auto& a = problem->args;

        compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        options.add("IO_DTYPE", elementTypeFor(kernel.getStringMetadata("dtype")));
        options.add("DW_FY", a.kh);
        options.add("DW_FX", a.kw);
        options.add("DW_SH", a.sh);
        options.add("DW_SW", a.sw);
        options.add("DW_DH", a.dh);
        options.add("DW_DW", a.dw);
        options.add("DW_VO", launch->vo);
        options.add("DW_USE_LDS", launch->useLds ? 1 : 0);
        if(launch->useLds)
        {
            options.add("DW_LDS_FLOATS", LDS_FLOATS);
        }

        ConvDepthwiseGenericArgs args{};
        args.channels = a.c;
        args.planes = static_cast<int>(int64_t{a.n} * a.c);
        args.inH = a.hi;
        args.inW = a.wi;
        args.outH = a.ho;
        args.outW = a.wo;
        args.padH = a.ph;
        args.padW = a.pw;
        if(launch->useLds)
        {
            args.tileH = launch->tileH;
            args.tileW = launch->tileW;
            args.tilePlanes = launch->tilePlanes;
            args.ldsPitch = launch->ldsPitch;
            args.tilesW = launch->tilesW;
            args.tilesH = launch->tilesH;
        }
        else
        {
            args.strips = launch->strips;
        }

        auto code = buildIngestorKernelCode(
            _kernelCompiler, _kpackLoader, context, kernel, options, kernelSignature());
        code.setBlockSize(static_cast<unsigned int>(BLOCK_SIZE), 1, 1);
        code.setGridSize(static_cast<unsigned int>(launch->grid), 1, 1);
        return std::make_unique<PreparedConvDepthwiseGeneric>(
            std::move(code), args, problem->inUid, problem->filterUid, problem->outUid);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& dispatch = dynamic_cast<const PreparedConvDepthwiseGeneric&>(prepared);
        const auto args = dispatch.argsFor(deviceBuffers, numDeviceBuffers);
        const auto& runnable = dispatch.kernelForStream(handle.getStream());
        runnable.launch(handle.getStream(), args);
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

compilation::KpackModuleCache& convDepthwiseGenericKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

const ConvDepthwiseGenericDispatchHandler& convDepthwiseGenericDispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        convDepthwiseGenericKpackModuleCache());
    static const ConvDepthwiseGenericDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                       s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void registerConvDepthwiseGenericSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &variantScore);
    scope.add(std::string(DISPATCH_SYMBOL), &convDepthwiseGenericDispatchHandler());
}

void resetConvDepthwiseGenericModuleCache()
{
    convDepthwiseGenericKpackModuleCache().clear();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
