// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/layernorm_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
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
#include "engines/kernel_ingestor_engine/packs/RockeLayernormCommon.hpp"

/**
 * @file RockeLayernormBwdNative.cpp
 * @brief hipkernel:RockeLayernormBwd: matching, dispatch, and registration for the rocke
 *        `layernorm2d_bwd` kernels (rocke/platform/python/rocke/instances/common/
 *        layernorm2d_bwd.py), the same three-kernel split MIOpen's LayernormBackward launches.
 *
 * Serves `LayernormBackwardAttributes` graphs that carry the forward's saved mean and inverse
 * variance (the kernels read them; a graph that would recompute them is declined). The
 * statistics are both f32 or both in x's dtype, and the catalog carries a kernel of each
 * (`stats_f32`).
 *
 * The engine is slotted (RFC 0021): the two slots are tuned and selected independently, since
 * they run back to back and share no on-chip state.
 *
 *   - `dx`: one launch, `dx`. One CTA per row; reads dy, x, gamma, mean, rstd and writes dx.
 *   - `dwdb`: two launches, `dwdb` and `dwdb_reduce` (the kernel's `sources`). `dwdb` reduces
 *     over rows into dscale and dbias; with a runtime row-split count P > 1 it writes f32
 *     partials to the slot's workspace and `dwdb_reduce` folds them. P is chosen here, at
 *     prepare, from the row count and the device's compute units (`defaultRowSplits`, the
 *     C++ twin of rocke's `default_row_splits`), so it is fixed for a plan and dscale/dbias
 *     are deterministic: no atomics.
 *
 * Like every rocke-kind pack here, this file never touches rocke or comgr at runtime: the
 * kernels are built ahead of time by rocke's `build_rocke_layernorm_bwd` and packed into the
 * per-arch `hip_kernel_provider_<arch>.kpack` beside this engine's KMD metadata. It can only
 * decline a graph the packaged kernels were not built for -- not change what they compute.
 *
 * The epsilon of `LayernormBackwardAttributes` is ignored: the saved inverse variance
 * already folds it in.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

using namespace rocke_layernorm;

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.rocke_layernorm_bwd.graph_match";
constexpr std::string_view DX_KERNEL_MATCHER_SYMBOL
    = "hipkernel.rocke_layernorm_bwd.dx.kernel_match";
constexpr std::string_view DWDB_KERNEL_MATCHER_SYMBOL
    = "hipkernel.rocke_layernorm_bwd.dwdb.kernel_match";
constexpr std::string_view DX_DISPATCH_SYMBOL = "hipkernel.rocke_layernorm_bwd.dx.dispatch";
constexpr std::string_view DWDB_DISPATCH_SYMBOL = "hipkernel.rocke_layernorm_bwd.dwdb.dispatch";

// Kernel metadata fields, declared by the slots' KMDs.
constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view STATS_F32_FIELD = "stats_f32";
constexpr std::string_view BLOCK_THREADS_FIELD = "block_threads";
constexpr std::string_view VEC_FIELD = "vec";

// The `dwdb` slot's launches: the keys of its kernels' `sources`.
constexpr std::string_view DWDB_LAUNCH = "dwdb";
constexpr std::string_view REDUCE_LAUNCH = "dwdb_reduce";

constexpr std::string_view DY_TOKEN = "rocke_layernorm_bwd.dy.uid";
constexpr std::string_view X_TOKEN = "rocke_layernorm_bwd.x.uid";
constexpr std::string_view SCALE_TOKEN = "rocke_layernorm_bwd.scale.uid";
constexpr std::string_view MEAN_TOKEN = "rocke_layernorm_bwd.mean.uid";
constexpr std::string_view INV_VARIANCE_TOKEN = "rocke_layernorm_bwd.inv_variance.uid";
constexpr std::string_view DX_TOKEN = "rocke_layernorm_bwd.dx.uid";
constexpr std::string_view DSCALE_TOKEN = "rocke_layernorm_bwd.dscale.uid";
constexpr std::string_view DBIAS_TOKEN = "rocke_layernorm_bwd.dbias.uid";
constexpr std::string_view ROWS_TOKEN = "rocke_layernorm_bwd.rows";
constexpr std::string_view COLUMNS_TOKEN = "rocke_layernorm_bwd.columns";

/// Used when the device reports no CU count (FlydslRmsNormBwdNative.cpp's fallback).
constexpr int64_t FALLBACK_COMPUTE_UNITS = 64;

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The tensor uids a matched graph binds.
struct RockeLayernormBwdBinding
{
    int64_t dy = 0;
    int64_t x = 0;
    int64_t scale = 0;
    int64_t mean = 0;
    int64_t invVariance = 0;
    int64_t dx = 0;
    int64_t dscale = 0;
    int64_t dbias = 0;
};

/// The node this pack's matchers read, or nullptr if the graph isn't a single LayerNorm
/// backward node.
const data_objects::LayernormBackwardAttributes* layernormBackwardNode(const MatchContext& context)
{
    if(context.graph.nodeCount() != 1 || context.graph.getGraph().is_override_shape_enabled())
    {
        return nullptr;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::LayernormBackwardAttributes)
    {
        return nullptr;
    }
    return &node.attributesAs<data_objects::LayernormBackwardAttributes>();
}

/**
 * @brief Graph-scoped applicability: is this a single LayerNorm backward node over packed
 *        f16/bf16 operands, reading the forward's saved per-row statistics, that the rocke
 *        kernels actually compute?
 */
std::optional<BoundTokens> rockeLayernormBwdGraphMatches(const MatchContext& context)
{
    const auto* attributesPtr = layernormBackwardNode(context);
    if(attributesPtr == nullptr)
    {
        return std::nullopt;
    }
    const auto& attributes = *attributesPtr;

    // The kernels read the saved statistics: a backward that recomputes them from x has no
    // kernel here.
    if(!attributes.mean_tensor_uid().has_value()
       || !attributes.inv_variance_tensor_uid().has_value())
    {
        return std::nullopt;
    }

    const auto computeType = context.graph.getNodeWrapper(0).computeDataType();
    if(computeType != data_objects::DataType::UNSET && computeType != data_objects::DataType::FLOAT)
    {
        return std::nullopt;
    }

    const auto* dy = findTensor(context, attributes.dy_tensor_uid());
    const auto* x = findTensor(context, attributes.x_tensor_uid());
    const auto* scale = findTensor(context, attributes.scale_tensor_uid());
    const auto* dx = findTensor(context, attributes.dx_tensor_uid());
    const auto* dscale = findTensor(context, attributes.dscale_tensor_uid());
    const auto* dbias = findTensor(context, attributes.dbias_tensor_uid());
    const auto* mean = findTensor(context, *attributes.mean_tensor_uid());
    const auto* invVariance = findTensor(context, *attributes.inv_variance_tensor_uid());
    if(dy == nullptr || x == nullptr || scale == nullptr || dx == nullptr || dscale == nullptr
       || dbias == nullptr || mean == nullptr || invVariance == nullptr)
    {
        return std::nullopt;
    }

    for(const auto* tensor : {dy, x, scale, dx, dscale, dbias, mean, invVariance})
    {
        if(!isDeviceOperand(*tensor))
        {
            return std::nullopt;
        }
    }
    // The kernels load dy, x and gamma, and store dx, dgamma and dbeta, as 16-byte vectors;
    // the statistics are read as scalars.
    for(const auto* tensor : {dy, x, scale, dx, dscale, dbias})
    {
        if(!declaresVectorAlignment(*tensor))
        {
            return std::nullopt;
        }
    }

    // Every operand but the statistics in one supported dtype (f16/bf16; fp32 is declined,
    // not approximated): the kernels read gamma and write dgamma/dbeta in the I/O dtype.
    const auto dtype = x->data_type();
    if(!isSupportedDataType(dtype) || dy->data_type() != dtype || scale->data_type() != dtype
       || dx->data_type() != dtype || dscale->data_type() != dtype || dbias->data_type() != dtype)
    {
        return std::nullopt;
    }

    if(!hasUsableShape(*x, 2) || !hasUsableShape(*dy, 2) || !hasUsableShape(*dx, 2)
       || !hasUsableShape(*scale, 1) || !hasUsableShape(*dscale, 1) || !hasUsableShape(*dbias, 1)
       || !hasUsableShape(*mean, 1) || !hasUsableShape(*invVariance, 1))
    {
        return std::nullopt;
    }
    if(!sameShape(*x, *dy) || !sameShape(*x, *dx) || !isPackedRowMajor(*x) || !isPackedRowMajor(*dy)
       || !isPackedRowMajor(*dx))
    {
        return std::nullopt;
    }

    const auto split = explicitNormalizedSplit(*x, attributes.normalized_dim_count());
    if(!split.has_value() || !affineMatchesSplit(*x, *scale, *split)
       || !affineMatchesSplit(*x, *dscale, *split) || !affineMatchesSplit(*x, *dbias, *split))
    {
        return std::nullopt;
    }
    const auto rows = split->rows;
    const auto columns = split->columns;

    // The statistics are both f32 or both in x's dtype (the catalog has a kernel for each),
    // one per row, shaped as the forward saved them.
    const auto statsType = mean->data_type();
    if((statsType != data_objects::DataType::FLOAT && statsType != dtype)
       || invVariance->data_type() != statsType || !statsMatchSplit(*x, *mean, *split)
       || !statsMatchSplit(*x, *invVariance, *split))
    {
        return std::nullopt;
    }

    // Every element of x, dy and dx within the kernels' int32 M/N arguments and 32-bit byte
    // offsets of one buffer view.
    const auto bytes = elementBytes(dtype);
    if(columns > MAX_OPERAND_BYTES / bytes || rows > MAX_OPERAND_BYTES / (bytes * columns))
    {
        return std::nullopt;
    }

    BoundTokens bound;
    bound[std::string(DY_TOKEN)] = attributes.dy_tensor_uid();
    bound[std::string(X_TOKEN)] = attributes.x_tensor_uid();
    bound[std::string(SCALE_TOKEN)] = attributes.scale_tensor_uid();
    bound[std::string(MEAN_TOKEN)] = *attributes.mean_tensor_uid();
    bound[std::string(INV_VARIANCE_TOKEN)] = *attributes.inv_variance_tensor_uid();
    bound[std::string(DX_TOKEN)] = attributes.dx_tensor_uid();
    bound[std::string(DSCALE_TOKEN)] = attributes.dscale_tensor_uid();
    bound[std::string(DBIAS_TOKEN)] = attributes.dbias_tensor_uid();
    bound[std::string(ROWS_TOKEN)] = rows;
    bound[std::string(COLUMNS_TOKEN)] = columns;
    return bound;
}

/// Whether the matched graph saves its statistics in f32 (else in x's dtype); only called on a
/// graph the graph matcher accepted.
bool graphSavesF32Statistics(const MatchContext& context,
                             const data_objects::LayernormBackwardAttributes& attributes)
{
    const auto* mean = attributes.mean_tensor_uid().has_value()
                           ? findTensor(context, *attributes.mean_tensor_uid())
                           : nullptr;
    return mean != nullptr && mean->data_type() == data_objects::DataType::FLOAT;
}

/// The kernel checks both slots share: x's dtype and the statistics' dtype.
bool kernelMatchesDtypes(const MatchContext& context, const KernelDefinition& kernel)
{
    const auto* attributes = layernormBackwardNode(context);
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
    return dtype.has_value() && kernel.getStringMetadata(std::string(DTYPE_FIELD)) == *dtype
           && kernel.getIntMetadata(std::string(STATS_F32_FIELD))
                  == (graphSavesF32Statistics(context, *attributes) ? 1 : 0);
}

/// `dx` slot: every kernel is the dynamic (AOT-generic) build, so dtype and statistics dtype
/// are all there is to match; the kernel's masked tail serves any row width.
bool rockeLayernormBwdDxKernelMatches(const MatchContext& context,
                                      const BoundTokens& /*bound*/,
                                      const KernelDefinition& kernel)
{
    return kernelMatchesDtypes(context, kernel);
}

/// `dwdb` slot: also the width. The kernel loads `vec` consecutive columns at a time and has no
/// masked tail, so it serves a width only when `vec` divides it.
bool rockeLayernormBwdDwdbKernelMatches(const MatchContext& context,
                                        const BoundTokens& bound,
                                        const KernelDefinition& kernel)
{
    const auto columns = tryGetBoundInt(bound, COLUMNS_TOKEN);
    const auto vec = kernel.getIntMetadata(std::string(VEC_FIELD));
    return columns.has_value() && vec > 0 && *columns % vec == 0
           && kernelMatchesDtypes(context, kernel);
}

/// Re-reads the operand bindings a match established.
RockeLayernormBwdBinding rockeLayernormBwdBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "rocke_layernorm_bwd dispatch is missing bound token '" + std::string(token)
                    + "', or it does not hold an integer");
        }
        return *value;
    };
    return {read(DY_TOKEN),
            read(X_TOKEN),
            read(SCALE_TOKEN),
            read(MEAN_TOKEN),
            read(INV_VARIANCE_TOKEN),
            read(DX_TOKEN),
            read(DSCALE_TOKEN),
            read(DBIAS_TOKEN)};
}

/// The (rows, columns) of the matched graph's x, from the bound tokens.
struct Problem
{
    int64_t rows = 0;
    int64_t columns = 0;
};

Problem problemOf(const BoundTokens& bound)
{
    const auto rows = tryGetBoundInt(bound, ROWS_TOKEN);
    const auto columns = tryGetBoundInt(bound, COLUMNS_TOKEN);
    if(!rows.has_value() || !columns.has_value() || *rows <= 0 || *columns <= 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "rocke_layernorm_bwd dispatch is missing the bound rows/columns, or they are not "
            "positive");
    }
    return {*rows, *columns};
}

// ---------------------------------------------------------------------------
// Launch geometry
// ---------------------------------------------------------------------------

int64_t ceilDiv(int64_t numerator, int64_t denominator)
{
    return (numerator + denominator - 1) / denominator;
}

/// The runtime row-split count P of the `dwdb` launch: the C++ twin of rocke's
/// `layernorm2d_bwd.default_row_splits`. Enough CTAs to give every CU about four (MIOpen's
/// `get_reqd_work_item_cnt` target), but no more splits than sqrt(rows) (MIOpen's
/// `get_parallelism_size` cap), so each CTA still walks a row slice long enough to amortise its
/// partial write and the workspace stays small next to dY / X. Powers of two only; shrunk
/// further when the f32 partials would overflow the 32-bit offsets the kernels index them by.
int64_t defaultRowSplits(
    int64_t rows, int64_t columns, int64_t blockThreads, int64_t vec, int64_t computeUnits)
{
    const int64_t columnCtas = std::max<int64_t>(1, ceilDiv(columns, blockThreads * vec));
    const int64_t target = std::max<int64_t>(1, 4 * computeUnits / columnCtas);
    int64_t splits = 1;
    while(splits * 2 <= target && (splits * 2) * (splits * 2) <= rows
          && (splits * 2) * 2 * columns * 4 <= MAX_OPERAND_BYTES)
    {
        splits *= 2;
    }
    return splits;
}

/// Bytes of the f32 `WS[P][2][N]` partials buffer; 0 when P == 1 (the kernel writes dscale and
/// dbias directly).
int64_t workspaceBytesFor(int64_t splits, int64_t columns)
{
    return splits <= 1 ? 0 : splits * 2 * columns * 4;
}

int64_t computeUnitsOf(const MatchContext& context)
{
    const auto units = static_cast<int64_t>(context.deviceProperties.multiProcessorCount);
    return units > 0 ? units : FALLBACK_COMPUTE_UNITS;
}

/// The `dwdb` slot's knobs and the P they imply for the matched graph.
struct DwdbGeometry
{
    unsigned int blockThreads = 0;
    int64_t vec = 0;
    int64_t splits = 1;
};

DwdbGeometry dwdbGeometry(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel)
{
    const auto problem = problemOf(bound);
    const auto blockThreads = kernel.getIntMetadata(std::string(BLOCK_THREADS_FIELD));
    const auto vec = kernel.getIntMetadata(std::string(VEC_FIELD));
    return {static_cast<unsigned int>(blockThreads),
            vec,
            defaultRowSplits(
                problem.rows, problem.columns, blockThreads, vec, computeUnitsOf(context))};
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));

/**
 * @brief The argument lists this pack launches with, mirroring `layernorm2d_bwd_signature`
 *        (rocke/platform/python/rocke/instances/common/layernorm2d_bwd.py): flat kernargs,
 *        pointers then bare i32s. The statistics are pointers whichever dtype they hold, so
 *        the list is the same for both `stats_f32` lanes.
 *
 * Names are load-bearing (see Gfx950ConvFwdNative.cpp's convFwdKernelSignature comment): they
 * must match the parameter names rocke gave the kernel, which `hkp_pack` records.
 */
const std::vector<KernelArgument>& dxSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"global_buffer", POINTER_BYTES, 0, "DY"},
        {"global_buffer", POINTER_BYTES, 0, "X"},
        {"global_buffer", POINTER_BYTES, 0, "Gamma"},
        {"global_buffer", POINTER_BYTES, 0, "Mean"},
        {"global_buffer", POINTER_BYTES, 0, "Rstd"},
        {"global_buffer", POINTER_BYTES, 0, "DX"},
        {"by_value", I32_BYTES, 0, "M"},
        {"by_value", I32_BYTES, 0, "N"},
    };
    return s_signature;
}

const std::vector<KernelArgument>& dwdbSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"global_buffer", POINTER_BYTES, 0, "DY"},
        {"global_buffer", POINTER_BYTES, 0, "X"},
        {"global_buffer", POINTER_BYTES, 0, "Mean"},
        {"global_buffer", POINTER_BYTES, 0, "Rstd"},
        {"global_buffer", POINTER_BYTES, 0, "DW"},
        {"global_buffer", POINTER_BYTES, 0, "DB"},
        {"global_buffer", POINTER_BYTES, 0, "WS"},
        {"by_value", I32_BYTES, 0, "M"},
        {"by_value", I32_BYTES, 0, "N"},
        {"by_value", I32_BYTES, 0, "P"},
    };
    return s_signature;
}

const std::vector<KernelArgument>& reduceSignature()
{
    static const std::vector<KernelArgument> s_signature{
        {"global_buffer", POINTER_BYTES, 0, "WS"},
        {"global_buffer", POINTER_BYTES, 0, "DW"},
        {"global_buffer", POINTER_BYTES, 0, "DB"},
        {"by_value", I32_BYTES, 0, "N"},
        {"by_value", I32_BYTES, 0, "P"},
    };
    return s_signature;
}

/// The `dx` slot's compiled kernel plus everything read from the graph, resolved once.
class PreparedRockeLayernormBwdDx : public PreparedDispatch
{
public:
    PreparedRockeLayernormBwdDx(IngestorKernelCode code,
                                RockeLayernormBwdBinding binding,
                                int32_t rows,
                                int32_t columns)
        : _code(std::move(code))
        , _binding(binding)
        , _rows(rows)
        , _columns(columns)
    {
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const RockeLayernormBwdBinding& binding() const
    {
        return _binding;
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
    RockeLayernormBwdBinding _binding;
    int32_t _rows;
    int32_t _columns;
};

/// The `dwdb` slot's two compiled kernels, resolved once.
class PreparedRockeLayernormBwdDwdb : public PreparedDispatch
{
public:
    PreparedRockeLayernormBwdDwdb(IngestorKernelCode dwdb,
                                  IngestorKernelCode reduce,
                                  RockeLayernormBwdBinding binding,
                                  int32_t rows,
                                  int32_t columns,
                                  int32_t splits)
        : _dwdb(std::move(dwdb))
        , _reduce(std::move(reduce))
        , _binding(binding)
        , _rows(rows)
        , _columns(columns)
        , _splits(splits)
    {
    }

    compilation::IRunnableKernel& dwdbForStream(hipStream_t stream) const
    {
        return _dwdb.kernelForStream(stream);
    }

    compilation::IRunnableKernel& reduceForStream(hipStream_t stream) const
    {
        return _reduce.kernelForStream(stream);
    }

    const RockeLayernormBwdBinding& binding() const
    {
        return _binding;
    }

    int32_t rows() const
    {
        return _rows;
    }

    int32_t columns() const
    {
        return _columns;
    }

    int32_t splits() const
    {
        return _splits;
    }

private:
    IngestorKernelCode _dwdb;
    IngestorKernelCode _reduce;
    RockeLayernormBwdBinding _binding;
    int32_t _rows;
    int32_t _columns;
    int32_t _splits;
};

void requireGraphMatchedPrepare(const MatchContext& context, const BoundTokens& bound)
{
    if(layernormBackwardNode(context) == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "rocke_layernorm_bwd: prepare() given a graph its matcher would decline");
    }
    // Rows and columns are bound; reading them here fails early on a missing binding.
    static_cast<void>(problemOf(bound));
}

/// The `dx` slot: sizes and launches rocke's dynamic `layernorm2d_bwd` dx kernel, one CTA per
/// row. Everything graph/kernel-derived resolves once at prepare(); launch() only resolves
/// buffers and launches.
class RockeLayernormBwdDxDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit RockeLayernormBwdDxDispatchHandler(const compilation::KpackKernelLoader& kpackLoader)
        : _kpackLoader(kpackLoader)
    {
    }

    /// The kernel reduces each row in registers and LDS: no workspace.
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
        const auto binding = rockeLayernormBwdBinding(bound);
        requireGraphMatchedPrepare(context, bound);
        const auto problem = problemOf(bound);

        auto code = buildIngestorKernelCode(_kpackLoader, context, kernel, dxSignature());
        // One block per row: the grid is the row count, the block the kernel's own width.
        code.setBlockSize(
            static_cast<unsigned int>(kernel.getIntMetadata(std::string(BLOCK_THREADS_FIELD))),
            1,
            1);
        code.setGridSize(static_cast<unsigned int>(problem.rows), 1, 1);

        return std::make_unique<PreparedRockeLayernormBwdDx>(std::move(code),
                                                             binding,
                                                             static_cast<int32_t>(problem.rows),
                                                             static_cast<int32_t>(problem.columns));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& state = dynamic_cast<const PreparedRockeLayernormBwdDx&>(prepared);
        const auto& binding = state.binding();
        const auto find = [&](int64_t uid) {
            return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
        };

        state.kernelForStream(handle.getStream())
            .launch(handle.getStream(),
                    find(binding.dy),
                    find(binding.x),
                    find(binding.scale),
                    find(binding.mean),
                    find(binding.invVariance),
                    find(binding.dx),
                    state.rows(),
                    state.columns());
    }

private:
    const compilation::KpackKernelLoader& _kpackLoader;
};

/// The `dwdb` slot: launches `dwdb` on (ceil(N / (block*vec)), P) and, when P > 1, folds its
/// f32 partials with `dwdb_reduce`.
class RockeLayernormBwdDwdbDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit RockeLayernormBwdDwdbDispatchHandler(const compilation::KpackKernelLoader& kpackLoader)
        : _kpackLoader(kpackLoader)
    {
    }

    std::set<std::string> launchNames() const override
    {
        return {std::string(DWDB_LAUNCH), std::string(REDUCE_LAUNCH)};
    }

    /// The f32 partials `WS[P][2][N]`; none when P == 1. This slot's scratch only: the engine
    /// has no shared region.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto geometry = dwdbGeometry(context, bound, kernel);
        return static_cast<size_t>(workspaceBytesFor(geometry.splits, problemOf(bound).columns));
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto binding = rockeLayernormBwdBinding(bound);
        requireGraphMatchedPrepare(context, bound);
        const auto problem = problemOf(bound);
        const auto geometry = dwdbGeometry(context, bound, kernel);
        const int64_t perCta = static_cast<int64_t>(geometry.blockThreads) * geometry.vec;

        // Both launches are resolved before either archive load, so a descriptor disagreeing
        // with this pack on a launch's argument list fails on the host, whatever the state of
        // the code object.
        const auto dwdbKernel = launchKernelDefinition(kernel, std::string(DWDB_LAUNCH));
        const auto reduceKernel = launchKernelDefinition(kernel, std::string(REDUCE_LAUNCH));
        requireSignatureMatch(reduceKernel.source.signature,
                              reduceSignature(),
                              reduceKernel.source.symbol,
                              hipdnn_plugin_sdk::ingestor::describeDescriptor(
                                  "kernel", kernel.name, kernel.kernelId));

        auto dwdb = buildIngestorKernelCode(_kpackLoader, context, dwdbKernel, dwdbSignature());
        dwdb.setBlockSize(geometry.blockThreads, 1, 1);
        dwdb.setGridSize(static_cast<unsigned int>(ceilDiv(problem.columns, perCta)),
                         static_cast<unsigned int>(geometry.splits),
                         1);
        // The reduce kernel resolves out of its own code object, or the dwdb one's when they
        // share a module.
        auto reduce
            = buildIngestorKernelCode(_kpackLoader, context, reduceKernel, reduceSignature());
        reduce.setBlockSize(geometry.blockThreads, 1, 1);
        reduce.setGridSize(static_cast<unsigned int>(ceilDiv(2 * problem.columns, perCta)), 1, 1);

        return std::make_unique<PreparedRockeLayernormBwdDwdb>(
            std::move(dwdb),
            std::move(reduce),
            binding,
            static_cast<int32_t>(problem.rows),
            static_cast<int32_t>(problem.columns),
            static_cast<int32_t>(geometry.splits));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& state = dynamic_cast<const PreparedRockeLayernormBwdDwdb&>(prepared);
        const auto& binding = state.binding();
        const auto find = [&](int64_t uid) {
            return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
        };
        if(state.splits() > 1 && workspace == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "rocke_layernorm_bwd needs its workspace for " + std::to_string(state.splits())
                    + " row splits and was given none");
        }

        void* dscale = find(binding.dscale);
        void* dbias = find(binding.dbias);
        const auto stream = handle.getStream();
        state.dwdbForStream(stream).launch(stream,
                                           find(binding.dy),
                                           find(binding.x),
                                           find(binding.mean),
                                           find(binding.invVariance),
                                           dscale,
                                           dbias,
                                           workspace,
                                           state.rows(),
                                           state.columns(),
                                           state.splits());
        if(state.splits() > 1)
        {
            state.reduceForStream(stream).launch(
                stream, workspace, dscale, dbias, state.columns(), state.splits());
        }
    }

private:
    const compilation::KpackKernelLoader& _kpackLoader;
};

} // namespace

static compilation::KpackModuleCache& rockeLayernormBwdKpackModuleCache()
{
    // Process-lifetime, and this pack's own: a cache key is (archive, toc_key, arch).
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetRockeLayernormBwdModuleCache()
{
    rockeLayernormBwdKpackModuleCache().clear();
}

namespace
{

const compilation::KpackKernelLoader& rockeLayernormBwdKpackLoader()
{
    static const compilation::KpackKernelLoader s_loader(rockeLayernormBwdKpackModuleCache());
    return s_loader;
}

const RockeLayernormBwdDxDispatchHandler& rockeLayernormBwdDxDispatchHandler()
{
    static const RockeLayernormBwdDxDispatchHandler s_handler(rockeLayernormBwdKpackLoader());
    return s_handler;
}

const RockeLayernormBwdDwdbDispatchHandler& rockeLayernormBwdDwdbDispatchHandler()
{
    static const RockeLayernormBwdDwdbDispatchHandler s_handler(rockeLayernormBwdKpackLoader());
    return s_handler;
}

} // namespace

void registerRockeLayernormBwdSymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &rockeLayernormBwdGraphMatches);
    scope.add(std::string(DX_KERNEL_MATCHER_SYMBOL), &rockeLayernormBwdDxKernelMatches);
    scope.add(std::string(DWDB_KERNEL_MATCHER_SYMBOL), &rockeLayernormBwdDwdbKernelMatches);
    scope.add(std::string(DX_DISPATCH_SYMBOL), &rockeLayernormBwdDxDispatchHandler());
    scope.add(std::string(DWDB_DISPATCH_SYMBOL), &rockeLayernormBwdDwdbDispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
