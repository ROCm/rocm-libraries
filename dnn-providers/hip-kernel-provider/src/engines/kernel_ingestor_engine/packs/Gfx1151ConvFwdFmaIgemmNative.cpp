// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFmaIgemm.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFwdFmaIgemmLaunchValues.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

/**
 * @file Gfx1151ConvFwdFmaIgemmNative.cpp
 * @brief The native half of `hipkernel:Gfx1151ConvFwdFmaIgemm`
 *        (descriptors/rocKE/gfx1151_conv_fwd_fma_igemm/): matching, scoring, dispatch, and
 *        the function that registers them.
 *
 * The engine serves a graph of exactly one conv-forward node on gfx1100, gfx1151 and gfx1201
 * with the FMA implicit-GEMM kernel (Gfx1151ConvFmaIgemm.hpp):
 * 1-D, 2-D and 3-D problems, packed NC[D][H]W or N[D][H]WC, FLOAT / HALF / BFLOAT16, any stride,
 * dilation and padding, and, with more than one group, groups of at least 16 output channels.
 * The matcher refuses everything else, so another engine gets the plan.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

using gfx1151_conv::ConvProblem;
namespace fma_igemm = gfx1151_conv::fma_igemm;

// The contract with gfx1151_conv_fwd_fma_igemm.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.gfx1151_conv_fwd_fma_igemm.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.gfx1151_conv_fwd_fma_igemm.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.gfx1151_conv_fwd_fma_igemm.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.gfx1151_conv_fwd_fma_igemm.dispatch";

// The names of the saved launch values (Gfx1151ConvFwdFmaIgemmLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1 = GFX1151_CONV_FWD_FMA_IGEMM_DISPATCH_SYMBOL_V1;
constexpr std::string_view X_UID_VALUE = "x.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view Y_UID_VALUE = "y.uid";

constexpr std::string_view TOKEN_PREFIX = "conv_fwd";
constexpr std::string_view X_TOKEN = "conv_fwd.x.uid";
constexpr std::string_view W_TOKEN = "conv_fwd.w.uid";
constexpr std::string_view Y_TOKEN = "conv_fwd.y.uid";

using ConvBinding = Gfx1151ConvFwdFmaIgemmBinding;
using LaunchInputs = Gfx1151ConvFwdFmaIgemmLaunchInputs;

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The single conv-forward node and the problem it poses, or nullopt for any other graph.
struct MatchedConv
{
    const data_objects::ConvolutionFwdAttributes* attributes = nullptr;
    const data_objects::TensorAttributes* x = nullptr;
    const data_objects::TensorAttributes* w = nullptr;
    const data_objects::TensorAttributes* y = nullptr;
    ConvProblem problem;
};

std::optional<MatchedConv> matchConv(const MatchContext& context)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    // The kernel accumulates in fp32, so a graph that asks for another compute type (half,
    // int32, double) is declined rather than computed at a different precision.
    if(node.attributesType() != data_objects::NodeAttributes::ConvolutionFwdAttributes
       || node.attributes() == nullptr || node.computeDataType() != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }

    MatchedConv matched;
    matched.attributes = &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
    matched.x = gfx1151_conv::findTensor(context, matched.attributes->x_tensor_uid());
    matched.w = gfx1151_conv::findTensor(context, matched.attributes->w_tensor_uid());
    matched.y = gfx1151_conv::findTensor(context, matched.attributes->y_tensor_uid());
    if(matched.x == nullptr || matched.w == nullptr || matched.y == nullptr)
    {
        return std::nullopt;
    }

    const gfx1151_conv::ConvAttributes attributes{matched.attributes->conv_mode(),
                                                  matched.attributes->stride(),
                                                  matched.attributes->dilation(),
                                                  matched.attributes->pre_padding(),
                                                  matched.attributes->post_padding()};
    const auto problem = gfx1151_conv::convProblem(*matched.x, *matched.w, *matched.y, attributes);
    if(!problem)
    {
        return std::nullopt;
    }
    matched.problem = *problem;
    return matched;
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchConv(context);
    // Every family the engine ships must decline for the graph to be declined; fma_igemm is
    // the only one so far.
    if(!matched
       || !fma_igemm::serves(matched->problem, context.deviceProperties.multiProcessorCount))
    {
        return std::nullopt;
    }

    BoundTokens bound;
    gfx1151_conv::bindConvFeatures(bound,
                                   TOKEN_PREFIX,
                                   matched->problem,
                                   matched->attributes->x_tensor_uid(),
                                   matched->attributes->w_tensor_uid(),
                                   matched->attributes->y_tensor_uid(),
                                   *matched->x,
                                   *matched->w,
                                   *matched->y);
    return bound;
}

/// The variant of the graph's problem (fma_igemm::isVariantOf).
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchConv(context);
    if(!matched)
    {
        return false;
    }
    return fma_igemm::isVariantOf(
        kernel, matched->problem, context.deviceProperties.multiProcessorCount);
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

ConvBinding convBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "gfx1151_conv_fwd_fma_igemm dispatch is missing bound token '" + std::string(token)
                    + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    return {read(X_TOKEN), read(W_TOKEN), read(Y_TOKEN)};
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedGfx1151ConvFwdFmaIgemm : public IngestorPreparedDispatch
{
public:
    PreparedGfx1151ConvFwdFmaIgemm(IngestorKernelCode code,
                                   ConvBinding binding,
                                   ConvProblem problem,
                                   int64_t tileN)
        : _code(std::move(code))
        , _binding(binding)
        , _problem(problem)
        , _tileN(tileN)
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

    const ConvBinding& binding() const
    {
        return _binding;
    }

    const ConvProblem& problem() const
    {
        return _problem;
    }

    /// The channel tile of the kernel, which the grid is sized for.
    int64_t tileN() const
    {
        return _tileN;
    }

private:
    IngestorKernelCode _code;
    ConvBinding _binding;
    ConvProblem _problem;
    int64_t _tileN;
};

/// Applies the launch geometry to @p code and builds the prepared dispatch. A plan built from
/// a graph and a plan restored from a saved payload both come through here.
std::unique_ptr<PreparedDispatch> makePrepared(IngestorKernelCode code,
                                               const ConvBinding& binding,
                                               const ConvProblem& problem,
                                               int64_t tileN)
{
    // Both grid dimensions were bounded by fma_igemm::serves or by readLaunchInputs.
    code.setBlockSize(fma_igemm::BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(fma_igemm::gridXBlocks(problem)),
                     static_cast<unsigned int>(fma_igemm::gridY(problem, tileN)),
                     1);
    return std::make_unique<PreparedGfx1151ConvFwdFmaIgemm>(
        std::move(code), binding, problem, tileN);
}

/// @see gfx1151ConvFwdFmaIgemmLaunchValues
MetadataValues launchValues(const ConvBinding& binding, const ConvProblem& problem, int64_t tileN)
{
    MetadataValues values{{std::string(X_UID_VALUE), binding.x},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(Y_UID_VALUE), binding.y}};
    fma_igemm::addProblemLaunchValues(values, problem, tileN);
    return values;
}

/// @see readGfx1151ConvFwdFmaIgemmLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{X_UID_VALUE, W_UID_VALUE, Y_UID_VALUE};
    const auto problemNames = fma_igemm::problemLaunchValueNames();
    names.insert(names.end(), problemNames.begin(), problemNames.end());
    requireOnlyLaunchValues(inputs, names);

    LaunchInputs launch;
    launch.binding.x = requireLaunchInt(inputs, X_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.y = requireLaunchInt(inputs, Y_UID_VALUE);
    const auto saved = fma_igemm::readProblemLaunchValues(inputs);
    launch.problem = saved.problem;
    launch.tileN = saved.tileN;
    return launch;
}

class Gfx1151ConvFwdFmaIgemmDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    explicit Gfx1151ConvFwdFmaIgemmDispatchHandler(
        const compilation::KpackKernelLoader& kpackLoader)
        : _kpackLoader(kpackLoader)
    {
    }

    /// Channels-first weights are read in place (K x C x taps) and channels-last ones
    /// are K x taps x C already, so nothing is transposed.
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
        const auto binding = convBinding(bound);
        const auto matched = matchConv(context);
        const int64_t multiprocessors = context.deviceProperties.multiProcessorCount;
        if(!matched || !fma_igemm::serves(matched->problem, multiprocessors))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "gfx1151_conv_fwd_fma_igemm prepare() got a graph its matcher does not admit");
        }
        const auto& problem = matched->problem;

        auto code = buildIngestorKernelCode(
            _kpackLoader, context, kernel, fma_igemm::kernelSignature(/*hasBias=*/false));
        return makePrepared(
            std::move(code), binding, problem, fma_igemm::tileN(problem, multiprocessors));
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        auto restored
            = restoreIngestorLaunch<LaunchInputs>(inputs,
                                                  std::move(code),
                                                  fma_igemm::kernelSignature(/*hasBias=*/false),
                                                  &readLaunchInputs,
                                                  deviceOrdinal);
        return makePrepared(std::move(restored.code),
                            restored.launch.binding,
                            restored.launch.problem,
                            restored.launch.tileN);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& conv = dynamic_cast<const PreparedGfx1151ConvFwdFmaIgemm&>(prepared);
        return SavedLaunchInputs{std::string(DISPATCH_SYMBOL_V1),
                                 launchValues(conv.binding(), conv.problem(), conv.tileN())};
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
        const auto& conv = dynamic_cast<const PreparedGfx1151ConvFwdFmaIgemm&>(prepared);
        const auto& binding = conv.binding();

        const auto x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers);
        const auto w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const auto y
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);

        fma_igemm::launch(conv.kernelForStream(handle.getStream()),
                          handle.getStream(),
                          x.ptr,
                          w.ptr,
                          y.ptr,
                          nullptr,
                          /*hasBias=*/false,
                          conv.problem());
    }

private:
    const compilation::KpackKernelLoader& _kpackLoader;
};

const Gfx1151ConvFwdFmaIgemmDispatchHandler& dispatchHandler()
{
    static const compilation::KpackKernelLoader s_kpackLoader(
        gfx1151ConvFwdFmaIgemmKpackModuleCache());
    static const Gfx1151ConvFwdFmaIgemmDispatchHandler s_dispatchHandler(s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

MetadataValues gfx1151ConvFwdFmaIgemmLaunchValues(const Gfx1151ConvFwdFmaIgemmBinding& binding,
                                                  const gfx1151_conv::ConvProblem& problem,
                                                  int64_t tileN)
{
    return launchValues(binding, problem, tileN);
}

Gfx1151ConvFwdFmaIgemmLaunchInputs
    readGfx1151ConvFwdFmaIgemmLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& gfx1151ConvFwdFmaIgemmKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetGfx1151ConvFwdFmaIgemmModuleCache()
{
    gfx1151ConvFwdFmaIgemmKpackModuleCache().clear();
}

void registerGfx1151ConvFwdFmaIgemmSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(DISPATCH_SYMBOL_V1), &dispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
