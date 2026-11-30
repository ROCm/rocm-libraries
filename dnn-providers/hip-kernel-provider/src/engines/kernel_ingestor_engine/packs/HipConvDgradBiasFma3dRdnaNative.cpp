// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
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
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvRdnaCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvRdnaDgradFma.hpp"
#include "engines/kernel_ingestor_engine/packs/HipConvDgradBiasFma3dRdnaLaunchValues.hpp"

/**
 * @file HipConvDgradBiasFma3dRdnaNative.cpp
 * @brief The native half of `hipkernel:hip_conv_dgrad_bias_fma_3d_rdna`
 *        (descriptors/hip/conv_dgrad_bias_fma_3d_rdna/): matching, scoring, dispatch, and the
 *        function that registers them.
 *
 * The engine serves a two-node graph on the gfx11 and gfx12 RDNA targets: a 3-D conv_dgrad
 * node whose virtual output feeds a pointwise ADD with a bias of one value per dx channel, the
 * form a biased transposed convolution (ConvTranspose3d) takes in hipDNN. It runs the
 * backward-data FMA implicit-GEMM kernel of `hip_conv_dgrad_fma_3d_rdna`
 * (ConvRdnaDgradFma.hpp) built with its bias epilogue, so the conv_dgrad result is never
 * stored: the bias is added in fp32 and the sum rounded once. The convolution itself is served
 * under the same rules, and with the same variant, as the unfused engine.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

using conv_rdna::ConvProblem;
namespace dgrad_fma = conv_rdna::dgrad_fma;

// The contract with hip_conv_dgrad_bias_fma_3d_rdna.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.hip_conv_dgrad_bias_fma_3d_rdna.dispatch";

// The names of the saved launch values (HipConvDgradBiasFma3dRdnaLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1 = HIP_CONV_DGRAD_BIAS_FMA_3D_RDNA_DISPATCH_SYMBOL_V1;
constexpr std::string_view DY_UID_VALUE = "dy.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view B_UID_VALUE = "b.uid";
constexpr std::string_view DX_UID_VALUE = "dx.uid";

// bindConvFeatures binds the forward view: x is the stored dx (the ADD output), y is dy.
constexpr std::string_view TOKEN_PREFIX = "conv_dgrad_bias_fma_3d";
constexpr std::string_view DX_TOKEN = "conv_dgrad_bias_fma_3d.x.uid";
constexpr std::string_view W_TOKEN = "conv_dgrad_bias_fma_3d.w.uid";
constexpr std::string_view B_TOKEN = "conv_dgrad_bias_fma_3d.b.uid";
constexpr std::string_view DY_TOKEN = "conv_dgrad_bias_fma_3d.y.uid";

constexpr int SPATIAL_RANK = 3;

using BiasBinding = HipConvDgradBiasFma3dRdnaBinding;
using LaunchInputs = HipConvDgradBiasFma3dRdnaLaunchInputs;

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The conv_dgrad node, the tensors the kernel reads and writes, and the problem.
struct MatchedDgradBias
{
    const data_objects::ConvolutionBwdAttributes* conv = nullptr;
    const data_objects::TensorAttributes* dy = nullptr;
    const data_objects::TensorAttributes* w = nullptr;
    const data_objects::TensorAttributes* b = nullptr;
    /// The output of the ADD: what the kernel stores.
    const data_objects::TensorAttributes* dx = nullptr;
    int64_t bUid = 0;
    int64_t dxUid = 0;
    ConvProblem problem;
};

bool sameDims(const data_objects::TensorAttributes& a, const data_objects::TensorAttributes& b)
{
    const auto* aDims = a.dims();
    const auto* bDims = b.dims();
    if(aDims == nullptr || bDims == nullptr || aDims->size() != bDims->size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < aDims->size(); ++i)
    {
        if(aDims->Get(i) != bDims->Get(i))
        {
            return false;
        }
    }
    return true;
}

/// A device tensor of @p problem's dtype holding one value per dx channel: dims (1, C, 1, 1, 1),
/// the channels contiguous. In the forward view the dx channels are `c`.
bool isChannelBias(const data_objects::TensorAttributes& bias, const ConvProblem& problem)
{
    constexpr flatbuffers::uoffset_t RANK = SPATIAL_RANK + 2;
    if(bias.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&bias)
       || bias.data_type() != problem.dtype)
    {
        return false;
    }
    const auto* dims = bias.dims();
    const auto* strides = bias.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != RANK || strides->size() != RANK)
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < RANK; ++i)
    {
        if(dims->Get(i) != (i == 1 ? int64_t{problem.c} : 1))
        {
            return false;
        }
    }
    return strides->Get(1) == 1;
}

std::optional<MatchedDgradBias> matchDgradBias(const MatchContext& context)
{
    if(context.graph.nodeCount() != 2)
    {
        return std::nullopt;
    }
    const data_objects::ConvolutionBwdAttributes* conv = nullptr;
    const data_objects::PointwiseAttributes* add = nullptr;
    for(uint32_t i = 0; i < 2; ++i)
    {
        const auto& node = context.graph.getNodeWrapper(i);
        // The kernel accumulates in fp32, so a convolution that asks for another compute type
        // (half, int32, double) is declined rather than computed at a different precision.
        if(node.attributesType() == data_objects::NodeAttributes::ConvolutionBwdAttributes
           && node.computeDataType() == data_objects::DataType::FLOAT)
        {
            conv = &node.attributesAs<data_objects::ConvolutionBwdAttributes>();
        }
        else if(node.attributesType() == data_objects::NodeAttributes::PointwiseAttributes)
        {
            add = &node.attributesAs<data_objects::PointwiseAttributes>();
        }
    }
    if(conv == nullptr || add == nullptr || add->operation() != data_objects::PointwiseMode::ADD
       || !add->in_1_tensor_uid().has_value() || add->in_2_tensor_uid().has_value())
    {
        return std::nullopt;
    }

    // One ADD operand is the conv_dgrad output, the other the bias, in either order.
    const int64_t dgradOutUid = conv->dx_tensor_uid();
    const int64_t in0 = add->in_0_tensor_uid();
    const int64_t in1 = *add->in_1_tensor_uid();
    if((in0 == dgradOutUid) == (in1 == dgradOutUid))
    {
        return std::nullopt;
    }

    MatchedDgradBias matched;
    matched.conv = conv;
    matched.bUid = in0 == dgradOutUid ? in1 : in0;
    matched.dxUid = add->out_0_tensor_uid();
    matched.dy = conv_rdna::findTensor(context, conv->dy_tensor_uid());
    matched.w = conv_rdna::findTensor(context, conv->w_tensor_uid());
    matched.b = conv_rdna::findTensor(context, matched.bUid);
    matched.dx = conv_rdna::findTensor(context, matched.dxUid);
    const auto* dgradOut = conv_rdna::findTensor(context, dgradOutUid);
    if(matched.dy == nullptr || matched.w == nullptr || matched.b == nullptr
       || matched.dx == nullptr || dgradOut == nullptr)
    {
        return std::nullopt;
    }

    // The conv_dgrad output only feeds the ADD: virtual, the shape of the ADD output, and
    // either fp32 or the data dtype (the kernel keeps it in fp32 either way).
    if(!dgradOut->virtual_() || !sameDims(*dgradOut, *matched.dx)
       || (dgradOut->data_type() != data_objects::DataType::FLOAT
           && dgradOut->data_type() != matched.dx->data_type()))
    {
        return std::nullopt;
    }

    // The convolution as the kernel runs it, in the forward view, with the ADD output as its
    // stored dx.
    const conv_rdna::ConvAttributes attributes{conv->conv_mode(),
                                               conv->stride(),
                                               conv->dilation(),
                                               conv->pre_padding(),
                                               conv->post_padding()};
    const auto problem = conv_rdna::convProblem(*matched.dx, *matched.w, *matched.dy, attributes);
    if(!problem || problem->spatialRank != SPATIAL_RANK || !dgrad_fma::serves(*problem)
       || !isChannelBias(*matched.b, *problem))
    {
        return std::nullopt;
    }
    matched.problem = *problem;
    return matched;
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchDgradBias(context);
    if(!matched)
    {
        return std::nullopt;
    }

    BoundTokens bound;
    conv_rdna::bindConvFeatures(bound,
                                TOKEN_PREFIX,
                                matched->problem,
                                matched->dxUid,
                                matched->conv->w_tensor_uid(),
                                matched->conv->dy_tensor_uid(),
                                *matched->dx,
                                *matched->w,
                                *matched->dy);
    bound[std::string(B_TOKEN)] = matched->bUid;
    return bound;
}

/// The variant dgrad_fma::isVariantOf picks for the graph's problem; every kernel of this
/// engine carries the bias epilogue.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchDgradBias(context);
    return matched && dgrad_fma::isVariantOf(kernel, matched->problem);
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

BiasBinding biasBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_dgrad_bias_fma_3d_rdna dispatch is missing bound token '"
                    + std::string(token) + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    return {read(DY_TOKEN), read(W_TOKEN), read(B_TOKEN), read(DX_TOKEN)};
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedHipConvDgradBiasFma3dRdna : public IngestorPreparedDispatch
{
public:
    PreparedHipConvDgradBiasFma3dRdna(IngestorKernelCode code, LaunchInputs launch)
        : _code(std::move(code))
        , _launch(launch)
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

    const LaunchInputs& launch() const
    {
        return _launch;
    }

private:
    IngestorKernelCode _code;
    LaunchInputs _launch;
};

/// Applies the launch geometry to @p code and builds the prepared dispatch. A plan built from
/// a graph and a plan restored from a saved payload both come through here.
std::unique_ptr<PreparedDispatch> makePrepared(IngestorKernelCode code, const LaunchInputs& launch)
{
    // Both grid dimensions were bounded by dgrad_fma::serves or by readLaunchInputs.
    code.setBlockSize(dgrad_fma::BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(dgrad_fma::gridXBlocks(launch.problem)),
                     static_cast<unsigned int>(dgrad_fma::gridY(launch.problem)),
                     1);
    return std::make_unique<PreparedHipConvDgradBiasFma3dRdna>(std::move(code), launch);
}

/// @see hipConvDgradBiasFma3dRdnaLaunchValues
MetadataValues launchValues(const BiasBinding& binding, const ConvProblem& problem)
{
    MetadataValues values{{std::string(DY_UID_VALUE), binding.dy},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(B_UID_VALUE), binding.b},
                          {std::string(DX_UID_VALUE), binding.dx}};
    dgrad_fma::addProblemLaunchValues(values, problem);
    return values;
}

/// @see readHipConvDgradBiasFma3dRdnaLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{DY_UID_VALUE, W_UID_VALUE, B_UID_VALUE, DX_UID_VALUE};
    const auto problemNames = dgrad_fma::problemLaunchValueNames(SPATIAL_RANK);
    names.insert(names.end(), problemNames.begin(), problemNames.end());
    requireOnlyLaunchValues(inputs, names);

    LaunchInputs launch;
    launch.binding.dy = requireLaunchInt(inputs, DY_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.b = requireLaunchInt(inputs, B_UID_VALUE);
    launch.binding.dx = requireLaunchInt(inputs, DX_UID_VALUE);
    launch.problem = dgrad_fma::readProblemLaunchValues(inputs, SPATIAL_RANK);
    return launch;
}

class HipConvDgradBiasFma3dRdnaDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    HipConvDgradBiasFma3dRdnaDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                             const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// dy and the weights are read in place, and the conv_dgrad result is never stored.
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
        LaunchInputs launch;
        launch.binding = biasBinding(bound);
        const auto matched = matchDgradBias(context);
        if(!matched)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "hip_conv_dgrad_bias_fma_3d_rdna prepare() got a graph its matcher does not "
                "admit");
        }
        launch.problem = matched->problem;

        // Same defines as the UKD's build, for a kernel compiled at run time.
        compilation::KernelCompileOptions options(matched->dx,
                                                  context.deviceProperties.gcnArchName);
        dgrad_fma::addCompileOptions(options, launch.problem, /*hasBias=*/true);

        auto code = buildIngestorKernelCode(_kernelCompiler,
                                            _kpackLoader,
                                            context,
                                            kernel,
                                            options,
                                            dgrad_fma::kernelSignature(/*hasBias=*/true));
        return makePrepared(std::move(code), launch);
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        auto restored
            = restoreIngestorLaunch<LaunchInputs>(inputs,
                                                  std::move(code),
                                                  dgrad_fma::kernelSignature(/*hasBias=*/true),
                                                  &readLaunchInputs,
                                                  deviceOrdinal);
        return makePrepared(std::move(restored.code), restored.launch);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& dgrad = dynamic_cast<const PreparedHipConvDgradBiasFma3dRdna&>(prepared);
        const auto& launch = dgrad.launch();
        return SavedLaunchInputs{std::string(DISPATCH_SYMBOL_V1),
                                 launchValues(launch.binding, launch.problem)};
    }

    bool supportsSaving() const override
    {
        return true;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& dgrad = dynamic_cast<const PreparedHipConvDgradBiasFma3dRdna&>(prepared);
        const auto& binding = dgrad.launch().binding;

        const auto dy
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dy, deviceBuffers, numDeviceBuffers);
        const auto w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const auto b
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.b, deviceBuffers, numDeviceBuffers);
        const auto dx
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.dx, deviceBuffers, numDeviceBuffers);

        dgrad_fma::launch(dgrad.kernelForStream(handle.getStream()),
                          handle.getStream(),
                          dy.ptr,
                          w.ptr,
                          dx.ptr,
                          b.ptr,
                          /*hasBias=*/true,
                          dgrad.launch().problem);
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

const HipConvDgradBiasFma3dRdnaDispatchHandler& dispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        hipConvDgradBiasFma3dRdnaKpackModuleCache());
    static const HipConvDgradBiasFma3dRdnaDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                            s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

MetadataValues
    hipConvDgradBiasFma3dRdnaLaunchValues(const HipConvDgradBiasFma3dRdnaBinding& binding,
                                          const conv_rdna::ConvProblem& problem)
{
    return launchValues(binding, problem);
}

HipConvDgradBiasFma3dRdnaLaunchInputs
    readHipConvDgradBiasFma3dRdnaLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& hipConvDgradBiasFma3dRdnaKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetHipConvDgradBiasFma3dRdnaModuleCache()
{
    hipConvDgradBiasFma3dRdnaKpackModuleCache().clear();
}

void registerHipConvDgradBiasFma3dRdnaSymbols(
    hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(DISPATCH_SYMBOL_V1), &dispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
