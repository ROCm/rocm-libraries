// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/hip_mlops_engine/HipMlopsKernelCompiler.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormCommon.hpp"

/**
 * @file RockeLayernormFwdInferenceNative.cpp
 * @brief hipkernel:RockeLayernormFwdInference: matching, scoring, dispatch, and registration
 *        for the rocke `layernorm2d` (dynamic=True, save_mean_invstd=False) forward kernel.
 *
 * Serves `LayernormAttributes` graphs whose `forward_phase` is NOT_SET or INFERENCE and that
 * carry neither `mean_tensor_uid` nor `inv_variance_tensor_uid` -- the companion engine
 * hipkernel:RockeLayernormFwdTraining (not yet implemented) serves TRAINING with both
 * statistics. Splitting by phase keeps each engine's UHD model over one feature/knob space
 * instead of mixing phases in one ranker (see the plan's §0 rationale).
 *
 * Like every other rocke-kind pack in this directory (Gfx950ConvFwdNative.cpp, the attention
 * packs), this file never touches rocke or comgr at runtime: the kernel this pack selects is
 * built ahead of time by rocke's `build_layernorm2d(LayerNorm2DSpec(dynamic=True,
 * save_mean_invstd=False))`, via the `(spec, *, arch)` wrapper
 * `build_rocke_layernorm_fwd_inference` (rocke/platform/python/rocke/instances/common/
 * layernorm2d.py), and packed into the per-arch `hip_kernel_provider_<arch>.kpack` alongside
 * this engine's KMD metadata. This file can only decline a graph the packaged kernel was not
 * built for -- it cannot change what the kernel computes.
 *
 * The offline catalog lives at `descriptors/rocKE/rocke_layernorm_fwd_inference/artifacts/
 * rocke_layernorm_fwd_inference_gfx950.kdp.json` (120 instances: dtype x block_size x vec x
 * fast_reduce x cheap_reduce, see the plan's §3.2 sizing). `descriptor-packaging/tools/
 * hkp_pack.py` compiles that KDP through rocke + comgr into a `.kpack` archive; this has been
 * run end-to-end against this descriptor tree with a real hipcc/comgr toolchain, and the
 * compiled kernels' recorded argument `signature` matches
 * `rockeLayernormFwdInferenceKernelSignature()` below exactly. In a production build this
 * compilation step is driven by `HkpPackaging.cmake`'s `hkp_wire_pack_target()` /
 * `hkp_add_packaging()`, which globs this engine's `SOURCE_ROOT` and produces the `.kpack`
 * that ships with the provider -- the `.kpack` itself is a build artifact and is never
 * committed to git.
 *
 * Epsilon is not baked: it is the kernel's trailing argument, so one kernel object serves
 * every epsilon a graph asks for, fixed in the graph or supplied at execute.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

using namespace rocke_layernorm;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.rocke_layernorm_fwd_inference.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.rocke_layernorm_fwd_inference.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.rocke_layernorm_fwd_inference.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.rocke_layernorm_fwd_inference.dispatch";

// Kernel metadata fields, declared by this pack's KMD.
constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view BLOCK_THREADS_FIELD = "block_threads";

constexpr std::string_view X_TOKEN = "rocke_layernorm_fwd_inference.x.uid";
constexpr std::string_view SCALE_TOKEN = "rocke_layernorm_fwd_inference.scale.uid";
constexpr std::string_view BIAS_TOKEN = "rocke_layernorm_fwd_inference.bias.uid";
constexpr std::string_view EPSILON_TOKEN = "rocke_layernorm_fwd_inference.epsilon.uid";
constexpr std::string_view Y_TOKEN = "rocke_layernorm_fwd_inference.y.uid";
constexpr std::string_view ROWS_TOKEN = "rocke_layernorm_fwd_inference.rows";
constexpr std::string_view COLUMNS_TOKEN = "rocke_layernorm_fwd_inference.columns";

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The tensor uids a matched graph binds, in the rocke kernel's argument order.
struct RockeLayernormFwdInferenceBinding
{
    int64_t x = 0;
    int64_t scale = 0;
    int64_t bias = 0;
    int64_t epsilon = 0;
    int64_t y = 0;
};

/// The node this pack's matchers read, or nullptr if the graph isn't a single LayerNorm node.
const data_objects::LayernormAttributes* layernormNode(const MatchContext& context)
{
    if(context.graph.nodeCount() != 1 || context.graph.getGraph().is_override_shape_enabled())
    {
        return nullptr;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::LayernormAttributes)
    {
        return nullptr;
    }
    return &node.attributesAs<data_objects::LayernormAttributes>();
}

/// The epsilon operand, or nullopt when it cannot be classified at all.
std::optional<hipdnn_plugin_sdk::ScalarOperand> epsilonOperand(const MatchContext& context,
                                                               int64_t uid)
{
    try
    {
        return hipdnn_plugin_sdk::makeScalarOperand(context.graph.getTensorMap(), uid, "epsilon");
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return std::nullopt;
    }
}

/// An epsilon the kernel computes with: a finite, non-negative f32.
bool isUsableEpsilon(double epsilon)
{
    return std::isfinite(epsilon) && epsilon >= 0.0
           && epsilon <= static_cast<double>(std::numeric_limits<float>::max());
}

/**
 * @brief Graph-scoped applicability: is this a single LayerNorm node, in INFERENCE or
 *        NOT_SET phase with no saved statistics, over packed operands the dynamic rocke
 *        kernel actually computes?
 */
std::optional<BoundTokens> rockeLayernormFwdInferenceGraphMatches(const MatchContext& context)
{
    const auto* attributesPtr = layernormNode(context);
    if(attributesPtr == nullptr)
    {
        return std::nullopt;
    }
    const auto& attributes = *attributesPtr;

    // This engine serves inference only: TRAINING, or either saved statistic, goes to the
    // companion training engine. The phase is an allow-list, so a value the schema adds
    // later declines rather than being taken for inference.
    const auto phase = attributes.forward_phase();
    if(phase == data_objects::NormFwdPhase::TRAINING || attributes.mean_tensor_uid().has_value()
       || attributes.inv_variance_tensor_uid().has_value()
       || (phase != data_objects::NormFwdPhase::NOT_SET
           && phase != data_objects::NormFwdPhase::INFERENCE))
    {
        return std::nullopt;
    }

    const auto computeType = context.graph.getNodeWrapper(0).computeDataType();
    if(computeType != data_objects::DataType::UNSET && computeType != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }

    const auto* x = findTensor(context, attributes.x_tensor_uid());
    const auto* scale = findTensor(context, attributes.scale_tensor_uid());
    const auto* bias = findTensor(context, attributes.bias_tensor_uid());
    const auto* y = findTensor(context, attributes.y_tensor_uid());
    if(x == nullptr || scale == nullptr || bias == nullptr || y == nullptr)
    {
        return std::nullopt;
    }

    if(!isDeviceOperand(*x) || !isDeviceOperand(*scale) || !isDeviceOperand(*bias)
       || !isDeviceOperand(*y))
    {
        return std::nullopt;
    }
    if(!declaresVectorAlignment(*x) || !declaresVectorAlignment(*scale)
       || !declaresVectorAlignment(*bias) || !declaresVectorAlignment(*y))
    {
        return std::nullopt;
    }

    // x and y in one supported dtype (f16/bf16, plan §1.3 option A -- fp32 is declined, not
    // approximated); gamma and beta in that same dtype (rocke's layernorm2d reads Gamma/Beta
    // in the I/O dtype, no mixed-precision affine lane yet -- plan §1.2).
    if(!isSupportedDataType(x->data_type()) || scale->data_type() != x->data_type()
       || bias->data_type() != x->data_type() || y->data_type() != x->data_type())
    {
        return std::nullopt;
    }

    if(!hasUsableShape(*x, 2) || !hasUsableShape(*y, 2) || !hasUsableShape(*scale, 1)
       || !hasUsableShape(*bias, 1))
    {
        return std::nullopt;
    }
    if(!sameShape(*x, *y) || !isPackedRowMajor(*x) || !isPackedRowMajor(*y))
    {
        return std::nullopt;
    }

    const auto split = explicitNormalizedSplit(*x, attributes.normalized_dim_count());
    if(!split.has_value() || !affineMatchesSplit(*x, *scale, *split)
       || !affineMatchesSplit(*x, *bias, *split))
    {
        return std::nullopt;
    }
    const auto rows = split->rows;
    const auto columns = split->columns;

    // Every element of x and y within the kernel's int32 M/N arguments and 32-bit byte
    // offsets of one buffer view.
    const auto bytes = elementBytes(x->data_type());
    if(columns > MAX_OPERAND_BYTES / bytes || rows > MAX_OPERAND_BYTES / (bytes * columns))
    {
        return std::nullopt;
    }

    // Epsilon is one scalar: a tensor of more than one element would be read as its first.
    const auto* epsilonTensor = findTensor(context, attributes.epsilon_tensor_uid());
    if(epsilonTensor == nullptr || epsilonTensor->dims() == nullptr)
    {
        return std::nullopt;
    }
    for(const auto extent : *epsilonTensor->dims())
    {
        if(extent != 1)
        {
            return std::nullopt;
        }
    }
    const auto epsilon = epsilonOperand(context, attributes.epsilon_tensor_uid());
    if(!epsilon.has_value())
    {
        return std::nullopt;
    }
    if(!epsilon->isRuntimeUserSupplied
       && !isUsableEpsilon(hipdnn_plugin_sdk::toDouble(epsilon->bakedDefault)))
    {
        return std::nullopt;
    }

    BoundTokens bound;
    bound[std::string(X_TOKEN)] = attributes.x_tensor_uid();
    bound[std::string(SCALE_TOKEN)] = attributes.scale_tensor_uid();
    bound[std::string(BIAS_TOKEN)] = attributes.bias_tensor_uid();
    bound[std::string(EPSILON_TOKEN)] = attributes.epsilon_tensor_uid();
    bound[std::string(Y_TOKEN)] = attributes.y_tensor_uid();
    bound[std::string(ROWS_TOKEN)] = rows;
    bound[std::string(COLUMNS_TOKEN)] = columns;
    return bound;
}

/**
 * @brief Kernel-scoped applicability: dtype only. Every kernel this engine packs is the
 *        dynamic (AOT-generic) rocke build, so a single kernel per dtype serves every width;
 *        there is no specialized/generic split to arbitrate here (contrast flyDSL rmsnorm's
 *        N-sentinel tiering -- plan §1.5 tracks static hot-width kernels as a stage-2 catalog
 *        growth, which would need this function extended with an N field then).
 */
bool rockeLayernormFwdInferenceKernelMatches(const MatchContext& context,
                                             const BoundTokens& /*bound*/,
                                             const KernelDefinition& kernel)
{
    const auto* attributes = layernormNode(context);
    if(attributes == nullptr)
    {
        return false;
    }
    const auto* x = findTensor(context, attributes->x_tensor_uid());
    if(x == nullptr)
    {
        return false;
    }
    const auto dtype = kernelDataTypeName(x->data_type());
    return dtype.has_value() && kernel.getStringMetadata(std::string(DTYPE_FIELD)) == *dtype;
}

/// Ranks the survivors. Until a catalog holds more than one serving kernel per dtype (plan
/// §1.5), every candidate ties; the descriptor's own `priority` breaks it deterministically.
double rockeLayernormFwdInferenceScore(const MatchContext& /*context*/,
                                       const BoundTokens& /*bound*/,
                                       const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

/// Re-reads the operand bindings a match established.
RockeLayernormFwdInferenceBinding rockeLayernormFwdInferenceBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = hipdnn_plugin_sdk::ingestor::tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "rocke_layernorm_fwd_inference dispatch is missing bound token '"
                    + std::string(token) + "', or it does not hold an integer");
        }
        return *value;
    };
    return {read(X_TOKEN), read(SCALE_TOKEN), read(BIAS_TOKEN), read(EPSILON_TOKEN), read(Y_TOKEN)};
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// The compiled kernel plus everything read from the graph, resolved once.
class PreparedRockeLayernormFwdInference : public PreparedDispatch
{
public:
    PreparedRockeLayernormFwdInference(IngestorKernelCode code,
                                       RockeLayernormFwdInferenceBinding binding,
                                       hipdnn_plugin_sdk::ScalarOperand epsilon,
                                       int32_t rows,
                                       int32_t columns)
        : _code(std::move(code))
        , _binding(binding)
        , _epsilon(epsilon)
        , _rows(rows)
        , _columns(columns)
    {
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const RockeLayernormFwdInferenceBinding& binding() const
    {
        return _binding;
    }

    const hipdnn_plugin_sdk::ScalarOperand& epsilon() const
    {
        return _epsilon;
    }

    int32_t rows() const
    {
        return _rows;
    }

    int32_t columns() const
    {
        return _columns;
    }

private:
    IngestorKernelCode _code;
    RockeLayernormFwdInferenceBinding _binding;
    hipdnn_plugin_sdk::ScalarOperand _epsilon;
    int32_t _rows;
    int32_t _columns;
};

/**
 * @brief The argument list this pack launches with, mirroring `layernorm2d`'s flat kernarg
 *        ABI (rocke/library/kernels/common/manifest_runner/simple_ops.py,
 *        `struct.pack("<QQQQiif", X, Gamma, Beta, Y, M, N, eps)`): four pointers, then M and
 *        N as bare i32 and epsilon as a bare f32 -- unlike flyDSL rmsnorm's descriptor-struct
 *        ABI, rocke's dynamic layernorm2d kernel takes the row/column counts directly, no
 *        Desc2D/Desc1D wrapping.
 *
 * Names are load-bearing (see Gfx950ConvFwdNative.cpp's convFwdKernelSignature comment):
 * they must match the parameter names rocke's `build_layernorm2d` gave the kernel, which
 * `hkp_pack` records from the `KernelDef` at pack time.
 */
const std::vector<KernelArgument>& rockeLayernormFwdInferenceKernelSignature()
{
    constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
    constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));
    constexpr auto F32_BYTES = static_cast<uint32_t>(sizeof(float));
    static const std::vector<KernelArgument> s_signature{
        {"global_buffer", POINTER_BYTES, 0, "X"},
        {"global_buffer", POINTER_BYTES, 0, "Gamma"},
        {"global_buffer", POINTER_BYTES, 0, "Beta"},
        {"global_buffer", POINTER_BYTES, 0, "Y"},
        {"by_value", I32_BYTES, 0, "M"},
        {"by_value", I32_BYTES, 0, "N"},
        {"by_value", F32_BYTES, 0, "eps"},
    };
    return s_signature;
}

/**
 * @brief The native dispatch behind this pack's UDD: sizes and launches rocke's dynamic
 *        layernorm2d forward kernel. Everything graph/kernel-derived resolves once at
 *        prepare(); execute() only resolves buffers and launches.
 */
class RockeLayernormFwdInferenceDispatchHandler
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    RockeLayernormFwdInferenceDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                              const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// One block per row; the dynamic kernel reduces entirely in registers and LDS.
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
        const auto binding = rockeLayernormFwdInferenceBinding(bound);
        const auto& xTensor = requireTensor(context, binding.x);
        const auto* attributes = layernormNode(context);
        if(attributes == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "rocke_layernorm_fwd_inference: prepare() given a graph its matcher would "
                "decline");
        }
        const auto split = explicitNormalizedSplit(xTensor, attributes->normalized_dim_count());
        if(!split.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "rocke_layernorm_fwd_inference: prepare() given a graph its matcher would "
                "decline");
        }
        const auto rows = split->rows;
        const auto columns = split->columns;

        const auto blockThreads
            = static_cast<unsigned int>(kernel.getIntMetadata(std::string(BLOCK_THREADS_FIELD)));

        // Built from the arch alone: layernorm operands are rank-2 rows with no channel
        // axis, so there is no layout to derive from a tensor.
        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        auto code = buildIngestorKernelCode(_kernelCompiler,
                                            _kpackLoader,
                                            context,
                                            kernel,
                                            options,
                                            rockeLayernormFwdInferenceKernelSignature());

        // One block per row: the grid is the row count, the block the kernel's own width.
        code.setBlockSize(blockThreads, 1, 1);
        code.setGridSize(static_cast<unsigned int>(rows), 1, 1);

        return std::make_unique<PreparedRockeLayernormFwdInference>(
            std::move(code),
            binding,
            hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), binding.epsilon, "epsilon"),
            static_cast<int32_t>(rows),
            static_cast<int32_t>(columns));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& preparedLn
            = dynamic_cast<const PreparedRockeLayernormFwdInference&>(prepared);
        const auto& binding = preparedLn.binding();

        const auto epsilon = hipdnn_plugin_sdk::toDouble(hipdnn_plugin_sdk::resolveScalarOperand(
            preparedLn.epsilon(), deviceBuffers, numDeviceBuffers));
        if(!isUsableEpsilon(epsilon))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                "rocke_layernorm_fwd_inference needs a finite, non-negative f32 epsilon; this "
                "execution supplied "
                    + std::to_string(epsilon));
        }

        const auto x
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.x, deviceBuffers, numDeviceBuffers);
        const auto scale
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.scale, deviceBuffers, numDeviceBuffers);
        const auto bias
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.bias, deviceBuffers, numDeviceBuffers);
        const auto y
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.y, deviceBuffers, numDeviceBuffers);

        preparedLn.kernelForStream(handle.getStream())
            .launch(handle.getStream(),
                    x.ptr,
                    scale.ptr,
                    bias.ptr,
                    y.ptr,
                    preparedLn.rows(),
                    preparedLn.columns(),
                    static_cast<float>(epsilon));
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

} // namespace

static compilation::KpackModuleCache& rockeLayernormFwdInferenceKpackModuleCache()
{
    // Process-lifetime, and this pack's own: a cache key is (archive, toc_key, arch).
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetRockeLayernormFwdInferenceModuleCache()
{
    rockeLayernormFwdInferenceKpackModuleCache().clear();
}

namespace
{

const RockeLayernormFwdInferenceDispatchHandler& rockeLayernormFwdInferenceDispatchHandler()
{
    static const HipMlopsKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(
        rockeLayernormFwdInferenceKpackModuleCache());
    static const RockeLayernormFwdInferenceDispatchHandler s_dispatchHandler(s_kernelCompiler,
                                                                            s_kpackLoader);
    return s_dispatchHandler;
}

} // namespace

void registerRockeLayernormFwdInferenceSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &rockeLayernormFwdInferenceGraphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &rockeLayernormFwdInferenceKernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &rockeLayernormFwdInferenceScore);
    scope.add(std::string(DISPATCH_SYMBOL), &rockeLayernormFwdInferenceDispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
