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
#include "engines/kernel_ingestor_engine/packs/ConvFmaIgemm.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFmaIgemmCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFmaIgemmFusedEpilogue.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvFwdBiasActFmaIgemmLaunchValues.hpp"

/**
 * @file ConvFwdBiasActFmaIgemmNative.cpp
 * @brief The native half of `hipkernel:ConvFwdBiasActFmaIgemm`
 *        (descriptors/rocKE/conv_fwd_bias_act_fma_igemm/): matching, scoring,
 *        dispatch, and the function that registers them.
 *
 * The engine serves, on gfx1100, gfx1151 and gfx1201, a conv-forward node whose virtual
 * output feeds a pointwise ADD with a per-output-channel bias, whose virtual output feeds a
 * forward activation; or, without the bias, a conv-forward node whose virtual output feeds the
 * activation directly. It runs the FMA implicit-GEMM kernel of
 * `conv_fwd_fma_igemm` (ConvFmaIgemm.hpp) built with its bias and activation
 * epilogues, so neither intermediate is stored: the bias is added and the activation applied
 * in fp32, and the result rounded once. The convolution itself is served under the same rules
 * as the unfused engine.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

using conv_fma_igemm::Activation;
using conv_fma_igemm::ConvProblem;

// The contract with conv_fwd_bias_act_fma_igemm.*.json.
constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.conv_fwd_bias_act_fma_igemm.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.conv_fwd_bias_act_fma_igemm.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.conv_fwd_bias_act_fma_igemm.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.conv_fwd_bias_act_fma_igemm.dispatch";

// The names of the saved launch values (ConvFwdBiasActFmaIgemmLaunchValues.hpp).
constexpr std::string_view DISPATCH_SYMBOL_V1 = CONV_FWD_BIAS_ACT_FMA_IGEMM_DISPATCH_SYMBOL_V1;
constexpr std::string_view X_UID_VALUE = "x.uid";
constexpr std::string_view W_UID_VALUE = "w.uid";
constexpr std::string_view Y_UID_VALUE = "y.uid";

constexpr std::string_view TOKEN_PREFIX = "conv_fwd_bias_act";
constexpr std::string_view X_TOKEN = "conv_fwd_bias_act.x.uid";
constexpr std::string_view W_TOKEN = "conv_fwd_bias_act.w.uid";
constexpr std::string_view B_TOKEN = "conv_fwd_bias_act.b.uid";
constexpr std::string_view Y_TOKEN = "conv_fwd_bias_act.y.uid";

using BiasActBinding = ConvFwdBiasActFmaIgemmBinding;
using LaunchInputs = ConvFwdBiasActFmaIgemmLaunchInputs;

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// conv -> [ADD(bias) ->] activation (ConvFmaIgemmFusedEpilogue.hpp); graphMatches and kernelMatches
/// add the rules under which the FMA implicit-GEMM kernel serves the convolution.
std::optional<conv_fma_igemm::ConvEpilogueMatch> matchConvBiasAct(const MatchContext& context)
{
    return conv_fma_igemm::matchConvBiasActivation(context);
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchConvBiasAct(context);
    if(!matched
       || !conv_fma_igemm::serves(matched->problem, context.deviceProperties.multiProcessorCount))
    {
        return std::nullopt;
    }

    BoundTokens bound;
    conv_fma_igemm::bindConvFeatures(bound,
                                     TOKEN_PREFIX,
                                     matched->problem,
                                     matched->conv->x_tensor_uid(),
                                     matched->conv->w_tensor_uid(),
                                     matched->yUid,
                                     *matched->x,
                                     *matched->w,
                                     *matched->y);
    if(matched->bUid)
    {
        bound[std::string(B_TOKEN)] = *matched->bUid;
    }
    return bound;
}

/// The variant of the graph's problem (conv_fma_igemm::isVariantOf); every kernel of this engine
/// carries the bias and activation epilogues.
bool kernelMatches(const MatchContext& context,
                   const BoundTokens& /*bound*/,
                   const KernelDefinition& kernel)
{
    const auto matched = matchConvBiasAct(context);
    return matched
           && conv_fma_igemm::isVariantOf(
               kernel, matched->problem, context.deviceProperties.multiProcessorCount);
}

/// The kernel matcher leaves a single candidate to rank.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

BiasActBinding biasActBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "conv_fwd_bias_act_fma_igemm dispatch is missing bound token '" + std::string(token)
                    + "', or it does not hold a tensor uid");
        }
        return *value;
    };
    BiasActBinding binding;
    binding.x = read(X_TOKEN);
    binding.w = read(W_TOKEN);
    // No bias token for a graph without a bias.
    binding.b = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, B_TOKEN);
    binding.y = read(Y_TOKEN);
    return binding;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

class PreparedConvFwdBiasActFmaIgemm : public IngestorPreparedDispatch
{
public:
    PreparedConvFwdBiasActFmaIgemm(IngestorKernelCode code,
                                   BiasActBinding binding,
                                   ConvProblem problem,
                                   int64_t tileN,
                                   Activation activation)
        : _code(std::move(code))
        , _binding(binding)
        , _problem(problem)
        , _tileN(tileN)
        , _activation(activation)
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

    const BiasActBinding& binding() const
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

    const Activation& activation() const
    {
        return _activation;
    }

private:
    IngestorKernelCode _code;
    BiasActBinding _binding;
    ConvProblem _problem;
    int64_t _tileN;
    Activation _activation;
};

/// Applies the launch geometry to @p code and builds the prepared dispatch. A plan built from
/// a graph and a plan restored from a saved payload both come through here.
std::unique_ptr<PreparedDispatch> makePrepared(IngestorKernelCode code,
                                               const BiasActBinding& binding,
                                               const ConvProblem& problem,
                                               int64_t tileN,
                                               const Activation& activation)
{
    // Both grid dimensions were bounded by conv_fma_igemm::serves or by readLaunchInputs.
    code.setBlockSize(conv_fma_igemm::BLOCK_SIZE, 1, 1);
    code.setGridSize(static_cast<unsigned int>(conv_fma_igemm::gridXBlocks(problem)),
                     static_cast<unsigned int>(conv_fma_igemm::gridY(problem, tileN)),
                     1);
    return std::make_unique<PreparedConvFwdBiasActFmaIgemm>(
        std::move(code), binding, problem, tileN, activation);
}

/// @see convFwdBiasActFmaIgemmLaunchValues
MetadataValues launchValues(const BiasActBinding& binding,
                            const ConvProblem& problem,
                            int64_t tileN,
                            const Activation& activation)
{
    MetadataValues values{{std::string(X_UID_VALUE), binding.x},
                          {std::string(W_UID_VALUE), binding.w},
                          {std::string(Y_UID_VALUE), binding.y}};
    conv_fma_igemm::addEpilogueLaunchValues(values, binding.b, activation);
    conv_fma_igemm::addProblemLaunchValues(values, problem, tileN);
    return values;
}

/// @see readConvFwdBiasActFmaIgemmLaunchInputs
LaunchInputs readLaunchInputs(const SavedLaunchInputs& inputs)
{
    requireLaunchContract(inputs, DISPATCH_SYMBOL_V1);
    std::vector<std::string_view> names{X_UID_VALUE, W_UID_VALUE, Y_UID_VALUE};
    const auto epilogueNames = conv_fma_igemm::epilogueLaunchValueNames();
    names.insert(names.end(), epilogueNames.begin(), epilogueNames.end());
    const auto problemNames = conv_fma_igemm::problemLaunchValueNames();
    names.insert(names.end(), problemNames.begin(), problemNames.end());
    requireOnlyLaunchValues(inputs, names);

    LaunchInputs launch;
    launch.binding.x = requireLaunchInt(inputs, X_UID_VALUE);
    launch.binding.w = requireLaunchInt(inputs, W_UID_VALUE);
    launch.binding.y = requireLaunchInt(inputs, Y_UID_VALUE);
    const auto saved = conv_fma_igemm::readProblemLaunchValues(inputs);
    launch.problem = saved.problem;
    launch.tileN = saved.tileN;
    const auto epilogue = conv_fma_igemm::readEpilogueLaunchValues(inputs);
    launch.binding.b = epilogue.bUid;
    launch.activation = epilogue.activation;
    return launch;
}

class ConvFwdBiasActFmaIgemmDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    explicit ConvFwdBiasActFmaIgemmDispatchHandler(
        const compilation::KpackKernelLoader& kpackLoader)
        : _kpackLoader(kpackLoader)
    {
    }

    /// The weights are read in place and no intermediate is stored.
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
        const auto binding = biasActBinding(bound);
        const auto matched = matchConvBiasAct(context);
        const int64_t multiprocessors = context.deviceProperties.multiProcessorCount;
        if(!matched || !conv_fma_igemm::serves(matched->problem, multiprocessors))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "conv_fwd_bias_act_fma_igemm prepare() got a graph its matcher does not "
                "admit");
        }
        const auto& problem = matched->problem;

        auto code = buildIngestorKernelCode(
            _kpackLoader,
            context,
            kernel,
            conv_fma_igemm::kernelSignature(/*hasBias=*/true, /*hasActivation=*/true));
        return makePrepared(std::move(code),
                            binding,
                            problem,
                            conv_fma_igemm::tileN(problem, multiprocessors),
                            matched->activation);
    }

    std::unique_ptr<PreparedDispatch> restoreLaunch(const SavedLaunchInputs& inputs,
                                                    SavedKernelCode code,
                                                    int deviceOrdinal) const override
    {
        auto restored = restoreIngestorLaunch<LaunchInputs>(
            inputs,
            std::move(code),
            conv_fma_igemm::kernelSignature(/*hasBias=*/true, /*hasActivation=*/true),
            &readLaunchInputs,
            deviceOrdinal);
        return makePrepared(std::move(restored.code),
                            restored.launch.binding,
                            restored.launch.problem,
                            restored.launch.tileN,
                            restored.launch.activation);
    }

    std::optional<SavedLaunchInputs>
        saveLaunchInputs(const PreparedDispatch& prepared) const override
    {
        const auto& conv = dynamic_cast<const PreparedConvFwdBiasActFmaIgemm&>(prepared);
        return SavedLaunchInputs{
            std::string(DISPATCH_SYMBOL_V1),
            launchValues(conv.binding(), conv.problem(), conv.tileN(), conv.activation())};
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
        const auto& conv = dynamic_cast<const PreparedConvFwdBiasActFmaIgemm&>(prepared);
        const auto& binding = conv.binding();

        const auto x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers);
        const auto w
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.w, deviceBuffers, numDeviceBuffers);
        const void* b = nullptr;
        if(binding.b)
        {
            b = hipdnn_plugin_sdk::findDeviceBuffer(*binding.b, deviceBuffers, numDeviceBuffers)
                    .ptr;
        }
        const auto y
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);

        conv_fma_igemm::launch(conv.kernelForStream(handle.getStream()),
                               handle.getStream(),
                               x.ptr,
                               w.ptr,
                               y.ptr,
                               b,
                               binding.b.has_value(),
                               conv.problem(),
                               &conv.activation());
    }

private:
    const compilation::KpackKernelLoader& _kpackLoader;
};

const ConvFwdBiasActFmaIgemmDispatchHandler& dispatchHandler()
{
    static const compilation::KpackKernelLoader s_kpackLoader(
        convFwdBiasActFmaIgemmKpackModuleCache());
    static const ConvFwdBiasActFmaIgemmDispatchHandler s_dispatchHandler(s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

MetadataValues convFwdBiasActFmaIgemmLaunchValues(const ConvFwdBiasActFmaIgemmBinding& binding,
                                                  const conv_fma_igemm::ConvProblem& problem,
                                                  int64_t tileN,
                                                  const conv_fma_igemm::Activation& activation)
{
    return launchValues(binding, problem, tileN, activation);
}

ConvFwdBiasActFmaIgemmLaunchInputs
    readConvFwdBiasActFmaIgemmLaunchInputs(const SavedLaunchInputs& inputs)
{
    return readLaunchInputs(inputs);
}

compilation::KpackModuleCache& convFwdBiasActFmaIgemmKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetConvFwdBiasActFmaIgemmModuleCache()
{
    convFwdBiasActFmaIgemmKpackModuleCache().clear();
}

void registerConvFwdBiasActFmaIgemmSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
    scope.add(std::string(DISPATCH_SYMBOL_V1), &dispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
