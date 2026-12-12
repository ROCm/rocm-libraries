// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose: a future edit that puts this file back on
// an ungated source list then yields an empty translation unit rather than a pack that
// names a kpack archive nothing staged.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Common.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250LocalSchedule.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaHeadPad.hpp"

#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Materialized.hpp"
#endif
#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
#include "engines/gfx1250_sdpa_engine/GroupedBackwardLaunch.hpp"
#endif

/**
 * @file FlydslSdpaGfx1250Native.cpp
 * @brief Concrete gfx1250 forward attention, using the canonical RDNA47 ABI.
 *
 * The broad gfx1250 WMMA/Float32 family owns its objects and compiler 0.5.0
 * artifacts. Graph binding, varlen, dropout, head padding and scalar semantics
 * are shared with the existing RDNA family; no gfx12-generic object is reused.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;

namespace
{

using namespace flydsl_sdpa_rdna;

std::optional<BoundTokens> flydslSdpaGfx1250GraphMatches(const MatchContext& context)
{
#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
    auto bound = flydsl_sdpa_gfx1250::graphMatches(context, true, true);
#else
    auto bound = flydsl_sdpa_gfx1250::graphMatches(context, true, false);
#endif
    if(!bound.has_value()
       || !flydsl_sdpa_gfx1250::gfx1250PackedVarlenSupported(context,
                                                             flydslSdpaRdnaBinding(*bound)))
    {
        return std::nullopt;
    }
    return bound;
}

struct CuSeqLenWorkspaceLayout
{
    size_t offsetQ = 0;
    size_t offsetKv = 0;
    size_t totalBytes = 0;
};

CuSeqLenWorkspaceLayout cuSeqLenWorkspaceLayout(const FlydslSdpaRdnaBinding& binding,
                                                int64_t batch,
                                                bool hasSeedWorkspace)
{
    constexpr size_t ALIGN = 256;
    const auto alignUp = [](size_t value, size_t alignment) -> size_t {
        return (value + alignment - 1) / alignment * alignment;
    };
    CuSeqLenWorkspaceLayout layout;
    size_t offset = hasSeedWorkspace ? SEED_WORKSPACE_BYTES : 0;
    const size_t perSideBytes = alignUp(static_cast<size_t>(batch) * sizeof(int32_t), ALIGN);
    if(binding.queryCumulative && binding.seqLenQ != NO_SEQ_LEN)
    {
        offset = alignUp(offset, ALIGN);
        layout.offsetQ = offset;
        offset += perSideBytes;
    }
    if(binding.keyCumulative && binding.seqLenKv != NO_SEQ_LEN)
    {
        offset = alignUp(offset, ALIGN);
        layout.offsetKv = offset;
        offset += perSideBytes;
    }
    layout.totalBytes = offset;
    return layout;
}

// The contract with the installed descriptor files, which restate these same strings.
constexpr std::string_view GRAPH_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_gfx1250.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "hipkernel.flydsl_sdpa_gfx1250.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.flydsl_sdpa_gfx1250.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_gfx1250.dispatch";

/// A candidate's launch tile, or nullopt when its metadata describes none the kernel can
/// have been built with.
struct SdpaTile
{
    int64_t blockM = 0;
    int64_t blockN = 0;
    int64_t dvSplit = 1;
    /// Waves per 16 query rows: 2 for an hd_pair object, else 1.
    int64_t wavesPerRowTile = 1;
};

std::optional<SdpaTile> candidateTile(const KernelDefinition& kernel)
{
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    const auto blockN = integerMetadata(kernel, BLOCK_N_FIELD);
    const auto dvSplit = integerMetadata(kernel, DV_SPLIT_FIELD);
    const auto hdPair = integerMetadata(kernel, HD_PAIR_FIELD);
    if(!blockM.has_value() || !blockN.has_value() || !dvSplit.has_value() || *blockM <= 0
       || *blockM % WAVE_ROWS != 0 || *blockN <= 0 || *blockN % KV_SUB_TILE != 0 || *dvSplit <= 0
       || !hdPair.has_value() || (*hdPair != 0 && *hdPair != 1))
    {
        return std::nullopt;
    }
    return SdpaTile{*blockM, *blockN, *dvSplit, *hdPair == 1 ? 2 : 1};
}

std::optional<BiasStrides> candidateBiasStrides(const MatchContext& context,
                                                int64_t biasUid,
                                                const KernelDefinition& kernel,
                                                const SdpaProblem& problem,
                                                const SdpaTile& tile)
{
    if(biasUid == NO_BIAS)
    {
        return ZERO_BIAS_STRIDES;
    }
    const auto* bias = findTensor(context, biasUid);
    if(bias == nullptr)
    {
        return std::nullopt;
    }
    // This is the entry point the loader actually resolves, not a property
    // inferred from the arch or ABI (both are identical in legacy packs).
    const bool rebases = kernel.source.kind == KernelSourceKind::KPACK
                         && kernel.source.symbol == "flash_attn_func_gfx1250_query_tile_bias_v1";
    return servableBiasStrides(*bias,
                               problem.batch,
                               problem.numHeads,
                               problem.seqLenQ,
                               problem.seqLenKv,
                               problem.dataType,
                               rebases ? BiasAccess::QUERY_TILE_SCALAR
                                       : BiasAccess::PREDICATED_SCALAR,
                               tile.blockM);
}

int64_t candidateThreads(const SdpaTile& tile)
{
    return tile.blockM / WAVE_ROWS * tile.wavesPerRowTile * WAVE_SIZE;
}

/// The workgroup count `batch_x_qtiles_x_heads_x_dv_split`, or nullopt past int32 / uint32 threads.
std::optional<int64_t> candidateGrid(const SdpaProblem& problem, const SdpaTile& tile)
{
    const auto queryTiles = (problem.seqLenQ + tile.blockM - 1) / tile.blockM;
    const auto grid = checkedProduct({problem.batch, queryTiles, problem.numHeads, tile.dvSplit});
    if(!grid.has_value() || *grid > INT32_LIMIT || !launchAxisFits(*grid, candidateThreads(tile)))
    {
        return std::nullopt;
    }
    return grid;
}

bool hasProfile(const KernelDefinition& kernel, flydsl_sdpa_local_schedule::Profile profile)
{
    namespace local = flydsl_sdpa_local_schedule;
    const auto* value = local::shapeOf(kernel);
    const auto* shape = value != nullptr ? std::get_if<std::vector<int64_t>>(value) : nullptr;
    return shape != nullptr && shape->size() == 5 && shape->back() == static_cast<int64_t>(profile);
}

bool materializedProfile(const KernelDefinition& kernel)
{
    using flydsl_sdpa_local_schedule::Profile;
    return hasProfile(kernel, Profile::FWD_FP32_MATERIALIZED_BSHD)
           || hasProfile(kernel, Profile::FWD_FP32_MATERIALIZED_SPLIT_BSHD);
}

#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
std::array<int64_t, 5> materializedUids(const FlydslSdpaRdnaBinding& binding)
{
    return {binding.q, binding.k, binding.v, binding.o, binding.stats};
}

materialized_sdpa::Shape materializedShape(const MatchContext& context,
                                           const FlydslSdpaRdnaBinding& binding,
                                           const SdpaProblem& problem,
                                           const KernelDefinition& kernel)
{
    materialized_sdpa::Shape shape{};
    shape.seqQ = static_cast<int32_t>(problem.seqLenQ);
    shape.heads = static_cast<int32_t>(problem.numHeads);
    shape.kvHeads = static_cast<int32_t>(problem.numKvHeads);
    shape.width = static_cast<int32_t>(problem.headDim);
    shape.causal = binding.rightBound == 0;
    shape.splitQueries
        = hasProfile(kernel, flydsl_sdpa_local_schedule::Profile::FWD_FP32_MATERIALIZED_SPLIT_BSHD);
    shape.cols = static_cast<int32_t>(shape.causal ? std::min(problem.seqLenQ, problem.seqLenKv)
                                                   : problem.seqLenKv);
    const auto bits = static_cast<int32_t>(binding.scale);
    std::memcpy(&shape.scale, &bits, sizeof(shape.scale));
    const auto uids = materializedUids(binding);
    for(size_t i = 0; i < uids.size(); ++i)
    {
        const auto* strides = requireTensor(context, uids[i]).strides();
        shape.seqStrides[i] = strides->Get(SEQ_AXIS);
        shape.headStrides[i] = strides->Get(HEAD_AXIS);
    }
    return shape;
}

struct PreparedMaterialized final : PreparedDispatch
{
    PreparedMaterialized(IngestorKernelCode code,
                         const materialized_sdpa::Shape& shape,
                         int device,
                         FlydslSdpaRdnaBinding bound,
                         std::array<int64_t, 5> buffers)
        : plan(std::move(code), shape, device)
        , binding(bound)
        , uids(buffers)
    {
    }
    materialized_sdpa::Plan plan;
    FlydslSdpaRdnaBinding binding;
    std::array<int64_t, 5> uids;
};
#endif

bool matchesWideTransport(const FlydslSdpaRdnaBinding& binding, const SdpaProblem& p)
{
    const bool bf16 = p.dataType == data_objects::DataType::BFLOAT16;
    const bool f16 = p.dataType == data_objects::DataType::HALF;
    const bool small = (bf16 || f16) && p.headDim == 64 && p.headDimV == 64;
    const bool mixed = (bf16 || f16) && p.headDim == 192 && p.headDimV == 128;
    const bool large = bf16 && p.headDim == 256 && p.headDimV == 256;
    return (small || mixed || large) && p.seqLenQ >= 512 && binding.rightBound >= 0
           && binding.bias == NO_BIAS && binding.sink == NO_SINK && !binding.dropsOut();
}

bool isDirectOdd(const KernelDefinition& kernel)
{
    return integerMetadata(kernel, "direct_odd") == 1;
}

bool matchesDirectFp32Wmma(const MatchContext& context,
                           const FlydslSdpaRdnaBinding& binding,
                           const KernelDefinition& kernel)
{
    const auto& q = requireTensor(context, binding.q);
    const auto& k = requireTensor(context, binding.k);
    const auto& v = requireTensor(context, binding.v);
    const auto& o = requireTensor(context, binding.o);
    auto p = problemFor(q, k);
    p.numVHeads = v.dims()->Get(HEAD_AXIS);
    p.headDimV = v.dims()->Get(HEAD_DIM_AXIS);
    const auto tile = candidateTile(kernel);
    const bool exactFp32Wmma
        = p.headDim == p.headDimV && p.numKvHeads == p.numVHeads
          && (p.headDim == 16 || p.headDim == 32 || p.headDim == 64 || p.headDim == 128);
    if(p.dataType != data_objects::DataType::FLOAT || binding.rightBound != UNBOUNDED
       || p.headDim < 1 || p.headDim > 256 || p.headDimV < 1 || p.headDimV > 256
       || std::max(p.headDim, p.headDimV) <= 64 || exactFp32Wmma || p.numKvHeads <= 0
       || p.numHeads % p.numKvHeads != 0 || p.numVHeads <= 0 || p.numHeads % p.numVHeads != 0
       || !tile || tile->blockM != 64 || tile->blockN != 64 || tile->dvSplit != 2
       || tile->wavesPerRowTile != 1 || integerMetadata(kernel, CAUSAL_FIELD) != 0
       || integerMetadata(kernel, HEAD_DIM_FIELD) != GENERIC_HEAD_DIM
       || integerMetadata(kernel, HEAD_DIM_V_FIELD) != GENERIC_HEAD_DIM
       || integerMetadata(kernel, HEAD_DIM_MAX_FIELD) != 256
       || integerMetadata(kernel, V_MASK_FIELD) != 1 || integerMetadata(kernel, HAS_BIAS_FIELD) != 0
       || integerMetadata(kernel, HAS_DROPOUT_FIELD) != 0
       || integerMetadata(kernel, HAS_SINK_FIELD) != 0
       || flydsl_sdpa::stringMetadata(kernel, "dtype") != "f32")
    {
        return false;
    }
    const auto validTensor
        = [&](const data_objects::TensorAttributes& t, int64_t heads, int64_t seq, int64_t width) {
              const std::array<int64_t, 4> dims{p.batch, heads, seq, width};
              if(t.data_type() != p.dataType || !t.dims() || !t.strides()
                 || t.dims()->size() != dims.size() || t.strides()->size() != dims.size()
                 || !std::equal(t.dims()->begin(), t.dims()->end(), dims.begin(), dims.end())
                 || t.strides()->Get(HEAD_DIM_AXIS) != 1 || !declaresAlignment(t, VECTOR_BYTES))
              {
                  return false;
              }
              for(const auto axis : {BATCH_AXIS, HEAD_AXIS, SEQ_AXIS})
              {
                  if(dims[static_cast<size_t>(axis)] > 1 && t.strides()->Get(axis) <= 0)
                  {
                      return false;
                  }
              }
              return flydsl_sdpa_gfx1250::tensorSpanFits(t);
          };
    return validTensor(q, p.numHeads, p.seqLenQ, p.headDim)
           && validTensor(o, p.numHeads, p.seqLenQ, p.headDimV)
           && validTensor(k, p.numKvHeads, p.seqLenKv, p.headDim)
           && validTensor(v, p.numVHeads, p.seqLenKv, p.headDimV)
           && candidateGrid(p, *tile).has_value();
}

bool matchesDirectOdd(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    // The head-pad graph matcher already checked the attributes and bound the
    // original UIDs. Only the dimensions and strides of Q/K/V/O were padded.
    const auto binding = flydslSdpaRdnaBinding(bound);
    if(binding.packed() || binding.padded() || binding.dropsOut() || binding.bias != NO_BIAS
       || binding.sink != NO_SINK || binding.alignBottomRight != 0 || binding.leftBound != UNBOUNDED
       || (binding.rightBound != UNBOUNDED && binding.rightBound != 0)
       || binding.scaleSource != ScaleSource::BAKED)
    {
        return false;
    }
    const auto fp32Wmma = integerMetadata(kernel, "fp32_wmma").value_or(0);
    if(fp32Wmma != 0)
    {
        return fp32Wmma == 1 && matchesDirectFp32Wmma(context, binding, kernel);
    }
    if(binding.stats == NO_STATS)
    {
        return false;
    }
    const auto p = problemFor(requireTensor(context, binding.q), requireTensor(context, binding.k));
    const auto width = p.headDim;
    const bool causal = binding.rightBound == 0;
    const bool bf16 = p.dataType == data_objects::DataType::BFLOAT16;
    const bool half = p.dataType == data_objects::DataType::HALF;
    const auto tile = candidateTile(kernel);
    const bool square = p.batch == 4 && p.numHeads == 6 && p.numKvHeads == 6 && p.seqLenQ == 2048
                        && p.seqLenKv == 2048;
    const bool wide = width == 203 && half && !causal && p.batch == 4 && p.numHeads == 16
                      && p.numKvHeads == 8 && p.seqLenQ == 2048 && p.seqLenKv == 579;
    int64_t expectedHeadDimMax = 64;
    if(wide)
    {
        expectedHeadDimMax = 256;
    }
    else if(width == 111)
    {
        expectedHeadDimMax = 128;
    }
    if(!(wide || (square && ((width == 59 && half && !causal) || (width == 111 && bf16 && causal))))
       || !tile || tile->blockM != 32 || tile->blockN != 32 || tile->dvSplit != (wide ? 2 : 1)
       || tile->wavesPerRowTile != (width == 59 ? 1 : 2)
       || integerMetadata(kernel, CAUSAL_FIELD) != static_cast<int64_t>(causal)
       || integerMetadata(kernel, HEAD_DIM_FIELD) != GENERIC_HEAD_DIM
       || integerMetadata(kernel, HEAD_DIM_V_FIELD) != GENERIC_HEAD_DIM
       || integerMetadata(kernel, HEAD_DIM_MAX_FIELD) != expectedHeadDimMax
       || integerMetadata(kernel, V_MASK_FIELD) != 1
       || flydsl_sdpa::stringMetadata(kernel, "dtype") != (bf16 ? "bf16" : "f16"))
    {
        return false;
    }
    const auto packed = [&](int64_t uid, int64_t heads, int64_t seq) {
        const auto& t = requireTensor(context, uid);
        const std::array<int64_t, 4> dims{p.batch, heads, seq, width};
        const std::array<int64_t, 4> strides
            = wide ? std::array<int64_t, 4>{heads * seq * width, seq * width, width, 1}
                   : std::array<int64_t, 4>{heads * seq * width, width, heads * width, 1};
        return t.data_type() == p.dataType && t.dims() && t.strides()
               && std::equal(t.dims()->begin(), t.dims()->end(), dims.begin(), dims.end())
               && std::equal(
                   t.strides()->begin(), t.strides()->end(), strides.begin(), strides.end())
               && declaresAlignment(t, VECTOR_BYTES);
    };
    return packed(binding.q, p.numHeads, p.seqLenQ) && packed(binding.o, p.numHeads, p.seqLenQ)
           && packed(binding.k, p.numKvHeads, p.seqLenKv)
           && packed(binding.v, p.numKvHeads, p.seqLenKv) && candidateGrid(p, *tile).has_value();
}

/**
 * @brief Kernel-scoped applicability: does THIS candidate's baked metadata fit the graph?
 *
 * dtype, head_dim (or, for a generic object, its largest), the causal variant, the bias and
 * the sink are baked. Buffer addressing limits also depend on the selected object.
 */
bool flydslSdpaGfx1250KernelMatches(const MatchContext& context,
                                    const BoundTokens& bound,
                                    const KernelDefinition& kernel)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    if(isDirectOdd(kernel))
    {
        return matchesDirectOdd(context, bound, kernel);
    }
    SdpaProblem problem;
    const bool useMaterialized = materializedProfile(kernel);
#ifndef HIPDNN_GFX1250_MATERIALIZED_SDPA
    if(useMaterialized)
    {
        return false;
    }
#endif
    if(!familyMatches(context, bound, kernel, problem, true))
    {
        return false;
    }
    const auto fp32Wmma = integerMetadata(kernel, "fp32_wmma").value_or(0);
    if(fp32Wmma != 0)
    {
        const auto binding = flydslSdpaRdnaBinding(bound);
        if(fp32Wmma != 1 || problem.dataType != data_objects::DataType::FLOAT || binding.padded()
           || binding.packed() || binding.dropsOut() || binding.bias != NO_BIAS
           || binding.sink != NO_SINK || binding.leftBound != UNBOUNDED
           || binding.rightBound != UNBOUNDED || problem.headDim != problem.headDimV
           || problem.numKvHeads != problem.numVHeads)
        {
            return false;
        }
    }
    namespace local = flydsl_sdpa_local_schedule;
    const auto wideTransport = integerMetadata(kernel, "wide_transport").value_or(0);
    if(wideTransport != 0
       && (wideTransport != 1 || integerMetadata(kernel, HEAD_DIM_MAX_FIELD) != problem.headDim
           || !matchesWideTransport(flydslSdpaRdnaBinding(bound), problem)))
    {
        return false;
    }
    if(const auto* shape = local::shapeOf(kernel))
    {
        const auto binding = flydslSdpaRdnaBinding(bound);
        if(problem.headDim != problem.headDimV || binding.padded() || binding.packed()
           || binding.dropsOut() || binding.bias != NO_BIAS || binding.sink != NO_SINK
           || binding.stats == NO_STATS || binding.scaleSource != ScaleSource::BAKED
           || binding.alignBottomRight != 0 || binding.leftBound != UNBOUNDED
           || (binding.rightBound != UNBOUNDED && binding.rightBound != 0))
        {
            return false;
        }
        if(local::matchesShape(*shape, 2048, 2048, 256, false, local::Profile::FWD_BF16_BHSD))
        {
            const auto scaleBits = static_cast<int32_t>(binding.scale);
            float scale = 0.0F;
            std::memcpy(&scale, &scaleBits, sizeof(scale));
            if(binding.rightBound != UNBOUNDED || scale != 0.125F
               || !local::matchesBhsdOperand(context, binding.q, 16, 256)
               || !local::matchesBhsdOperand(context, binding.o, 16, 256)
               || !local::matchesBhsdOperand(context, binding.k, 8, 256)
               || !local::matchesBhsdOperand(context, binding.v, 8, 256)
               || !local::matchesBhsdOperand(
                   context, binding.stats, 16, 1, data_objects::DataType::FLOAT))
            {
                return false;
            }
        }
        else if(local::matchesShape(
                    *shape, 2048, 2048, 128, true, local::Profile::FWD_BF16_CAUSAL_GQA_BSHD))
        {
            const auto scaleBits = static_cast<int32_t>(binding.scale);
            float scale = 0.0F;
            std::memcpy(&scale, &scaleBits, sizeof(scale));
            if(binding.rightBound != 0 || scale != 0.08838834764831845F
               || !local::matchesOperand(context, binding.q, 32, 2048, 128)
               || !local::matchesOperand(context, binding.o, 32, 2048, 128)
               || !local::matchesOperand(context, binding.k, 8, 2048, 128)
               || !local::matchesOperand(context, binding.v, 8, 2048, 128)
               || !local::matchesOperand(
                   context, binding.stats, 32, 2048, 1, data_objects::DataType::FLOAT))
            {
                return false;
            }
        }
        else if(local::matchesShape(*shape,
                                    problem.seqLenQ,
                                    problem.seqLenKv,
                                    problem.headDim,
                                    binding.rightBound == 0,
                                    local::Profile::FWD_FP32_WIDE_BSHD)
                || local::matchesShape(*shape,
                                       problem.seqLenQ,
                                       problem.seqLenKv,
                                       problem.headDim,
                                       binding.rightBound == 0,
                                       local::Profile::FWD_FP32_WIDE_QGROUP32_BSHD)
                || local::matchesShape(*shape,
                                       problem.seqLenQ,
                                       problem.seqLenKv,
                                       problem.headDim,
                                       binding.rightBound == 0,
                                       local::Profile::FWD_FP32_MATERIALIZED_BSHD)
                || local::matchesShape(*shape,
                                       problem.seqLenQ,
                                       problem.seqLenKv,
                                       problem.headDim,
                                       true,
                                       local::Profile::FWD_FP32_MATERIALIZED_SPLIT_BSHD))
        {
            const bool plain = problem.seqLenQ == 17 && problem.seqLenKv == 97
                               && problem.headDim == 264 && binding.rightBound == UNBOUNDED;
            const bool causal = problem.seqLenQ == 257 && problem.seqLenKv == 1025
                                && problem.headDim == 512 && binding.rightBound == 0;
            const bool longKv = useMaterialized && problem.seqLenQ == 65 && problem.seqLenKv == 1024
                                && problem.headDim == 512 && binding.rightBound == UNBOUNDED;
            const bool causalSquare = useMaterialized && problem.seqLenQ == 513
                                      && problem.seqLenKv == 513 && problem.headDim == 480
                                      && binding.rightBound == 0;
            if(hasProfile(kernel, local::Profile::FWD_FP32_MATERIALIZED_SPLIT_BSHD) && !causal
               && !causalSquare)
            {
                return false;
            }
            const auto scaleBits = static_cast<int32_t>(binding.scale);
            float scale = 0.0F;
            std::memcpy(&scale, &scaleBits, sizeof(scale));
            const int64_t heads = plain ? 4 : 8;
            int64_t kvHeads = 2;
            if(plain)
            {
                kvHeads = 1;
            }
            else if(causalSquare)
            {
                kvHeads = 8;
            }
            constexpr auto DTYPE = data_objects::DataType::FLOAT;
            float expectedScale = 0.044194174F;
            if(plain)
            {
                expectedScale = 0.061545744F;
            }
            else if(causalSquare)
            {
                expectedScale = static_cast<float>(1.0 / std::sqrt(480.0));
            }
            if((!plain && !causal && !longKv && !causalSquare) || scale != expectedScale
               || !local::matchesOperand(
                   context, binding.q, heads, problem.seqLenQ, problem.headDim, DTYPE)
               || !local::matchesOperand(
                   context, binding.o, heads, problem.seqLenQ, problem.headDim, DTYPE)
               || !local::matchesOperand(
                   context, binding.k, kvHeads, problem.seqLenKv, problem.headDim, DTYPE)
               || !local::matchesOperand(
                   context, binding.v, kvHeads, problem.seqLenKv, problem.headDim, DTYPE)
               || !local::matchesOperand(context, binding.stats, heads, problem.seqLenQ, 1, DTYPE))
            {
                return false;
            }
#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
            if(useMaterialized)
            {
                try
                {
                    return materialized_sdpa::workspaceBytes(
                               materializedShape(context, binding, problem, kernel),
                               context.deviceId)
                           > 0;
                }
                catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
                {
                    return false; // The fused candidates still serve this graph.
                }
            }
#endif
        }
        else if(!local::matchesShape(*shape,
                                     problem.seqLenQ,
                                     problem.seqLenKv,
                                     problem.headDim,
                                     binding.rightBound == 0)
                || !local::matchesOperand(context, binding.q, 16, problem.seqLenQ, problem.headDim)
                || !local::matchesOperand(context, binding.o, 16, problem.seqLenQ, problem.headDim)
                || !local::matchesOperand(context, binding.k, 4, problem.seqLenKv, problem.headDim)
                || !local::matchesOperand(context, binding.v, 4, problem.seqLenKv, problem.headDim)
                || !local::matchesOperand(
                    context, binding.stats, 16, problem.seqLenQ, 1, data_objects::DataType::FLOAT))
        {
            return false;
        }
    }
    const auto tile = candidateTile(kernel);
    if(!tile.has_value())
    {
        return false;
    }
    const auto bias = tryGetBoundInt(bound, BIAS_TOKEN);
    if(!bias.has_value() || !candidateBiasStrides(context, *bias, kernel, problem, *tile))
    {
        return false;
    }
    const auto headDim = *integerMetadata(kernel, HEAD_DIM_FIELD);
    const auto bakedV = *integerMetadata(kernel, HEAD_DIM_V_FIELD);
    const auto headDimMax = *integerMetadata(kernel, HEAD_DIM_MAX_FIELD);
    if(problem.dataType == data_objects::DataType::BFLOAT16 && headDimMax == 256
       && tile->dvSplit == 1 && integerMetadata(kernel, "q_resident") == 1)
    {
        const auto binding = flydslSdpaRdnaBinding(bound);
        if(problem.headDim != 256 || problem.headDimV != 256 || problem.seqLenQ < 256
           || binding.dropsOut() || binding.bias != NO_BIAS || binding.sink != NO_SINK
           || binding.rightBound < 0)
        {
            return false;
        }
    }
    if(problem.dataType == data_objects::DataType::FLOAT && headDimMax > 256)
    {
        // Only the new runtime-pair tier covers wide FLOAT, and the small
        // tiers still own graphs on which both widths fit within 256.
        const auto binding = flydslSdpaRdnaBinding(bound);
        if(headDimMax != 512 || headDim != GENERIC_HEAD_DIM || bakedV != GENERIC_HEAD_DIM
           || integerMetadata(kernel, V_MASK_FIELD) != 1
           || (problem.headDim <= 256 && problem.headDimV <= 256) || *bias != NO_BIAS
           || binding.dropsOut() || binding.padded() || binding.packed())
        {
            return false;
        }
    }
    // Runtime Q/K with baked V is only the wide 16-bit MLA tier. Narrower
    // pairs already match better-sized tiers; FLOAT has separate VALU rows.
    if(headDim == GENERIC_HEAD_DIM && bakedV != GENERIC_HEAD_DIM
       && (problem.dataType == data_objects::DataType::FLOAT || headDimMax != 1024 || bakedV != 512
           || problem.headDim <= 512))
    {
        return false;
    }
    // The column split must divide the object's head into whole tiles, and the split grid --
    // larger than the graph-scoped bound assumed -- must still fit the launch.
    const auto vTileWidth = bakedV == GENERIC_HEAD_DIM ? headDimMax : bakedV;
    constexpr int64_t COLUMNS_PER_CHUNK = 16;
    const auto columnsPerWaveTile = COLUMNS_PER_CHUNK * tile->wavesPerRowTile;
    return vTileWidth % columnsPerWaveTile == 0
           && (vTileWidth / columnsPerWaveTile) % tile->dvSplit == 0
           && candidateGrid(problem, *tile).has_value();
}

/**
 * @brief Ranks candidates that survived kernelMatches. Higher wins.
 *
 * The descriptor `priority`, unchanged. Several candidates can survive a match: a generic
 * object serves every multiple-of-8 head_dim up to its head_dim_max, so it matches beside
 * the specialized object for that head_dim, and the generic tiers' lower priorities put the
 * specialized one first. Autotune measures every survivor; this order is the fallback.
 */
double flydslSdpaGfx1250Score(const MatchContext& /*context*/,
                              const BoundTokens& /*bound*/,
                              const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/**
 * @brief The argument list this pack launches with, mirroring launch() one for one, and
 *        the `signature` block every one of this pack's UKDs carries.
 *
 * Q, K, V, O, LSE pointers; seq_len_q, seq_len_kv, num_heads, kv_group, right_bound,
 * left_bound, align_bottom_right, flags (i32: bit 0 the LSE output, bit 1 per-batch
 * lengths, bit 2 padded rows filled, bit 3 packed sequences); scale (f32); the (batch, sequence, head)
 * element strides of Q, K, V, O and LSE (i64); then the BIAS pointer and its (batch, head,
 * query, key) element strides (i64), the runtime head_dim (i32, read only by a generic
 * object), the query heads per V head (i32), the SINK pointer and its head stride (i64,
 * read only by a has_sink object), the per-batch query and key length pointers (null for a
 * dense graph) and the packed-sequence offset tables (null unless packed), and the dropout
 * seed and offset1 pointers, offset2 (i64), threshold (i32) and scale (f32), read by a
 * has_dropout object only -- each appended so the arguments before them kept their offsets.
 *
 * Names are empty and offsets zero because neither is compared for this producer -- FlyDSL
 * emits no argument names; see requireSignatureMatch. The semantic names are recorded per
 * object in the `manifest.json` beside it, under `descriptors/FlyDSL/sdpa_rdna/<arch>/`.
 */
const std::vector<KernelArgument>& flydslSdpaGfx1250KernelSignature()
{
    static const KernelArgument s_pointer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const KernelArgument s_i32{"by_value", static_cast<uint32_t>(sizeof(int32_t)), 0, ""};
    static const KernelArgument s_f32{"by_value", static_cast<uint32_t>(sizeof(float)), 0, ""};
    static const KernelArgument s_i64{"by_value", static_cast<uint32_t>(sizeof(int64_t)), 0, ""};
    static const std::vector<KernelArgument> s_signature{
        s_pointer, s_pointer, s_pointer, s_pointer, s_pointer, s_i32,     s_i32,     s_i32,
        s_i32,     s_i32,     s_i32,     s_i32,     s_i32,     s_f32,     s_i64,     s_i64,
        s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_i64,
        s_i64,     s_i64,     s_i64,     s_i64,     s_i64,     s_pointer, s_i64,     s_i64,
        s_i64,     s_i64,     s_i32,     s_i32,     s_pointer, s_i64,     s_pointer, s_pointer,
        s_pointer, s_pointer, s_pointer, s_pointer, s_i64,     s_i32,     s_f32};
    return s_signature;
}

/// The compiled kernel plus everything launch() needs, owning nothing that points back
/// into the MatchContext or BoundTokens it came from.
class PreparedFlydslSdpaGfx1250 : public PreparedDispatch
{
public:
    PreparedFlydslSdpaGfx1250(IngestorKernelCode code,
                              FlydslSdpaRdnaBinding binding,
                              SdpaProblem problem,
                              std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleOperand,
                              std::array<OperandStrides, 5> strides,
                              BiasStrides biasStrides,
                              PhiloxSources philox,
                              std::optional<DropoutMaskLaunch> dropoutMask,
                              int32_t headDimArgument)
        : _code(std::move(code))
        , _binding(binding)
        , _problem(problem)
        , _scaleOperand(scaleOperand)
        , _strides(strides)
        , _biasStrides(biasStrides)
        , _philox(philox)
        , _dropoutMask(std::move(dropoutMask))
        , _headDimArgument(headDimArgument)
    {
    }

    /// The runtime head_dim argument: Q/K's width, and on a pair tier V's width in the upper 16 bits.
    int32_t headDimArgument() const
    {
        return _headDimArgument;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const FlydslSdpaRdnaBinding& binding() const
    {
        return _binding;
    }

    const SdpaProblem& problem() const
    {
        return _problem;
    }

    const std::optional<hipdnn_plugin_sdk::ScalarOperand>& scaleOperand() const
    {
        return _scaleOperand;
    }

    /// Q, K, V, O and the LSE output (zeros when there is none), in that order.
    const std::array<OperandStrides, 5>& strides() const
    {
        return _strides;
    }

    /// The bias's (batch, head, query, key) strides; zeros when there is none.
    const BiasStrides& biasStrides() const
    {
        return _biasStrides;
    }

    /// Where the dropout seed and offset come from.
    const PhiloxSources& philox() const
    {
        return _philox;
    }

    /// The RNG dump's writer, launched after the attention launch; empty without a dump.
    const std::optional<DropoutMaskLaunch>& dropoutMask() const
    {
        return _dropoutMask;
    }

private:
    IngestorKernelCode _code;
    FlydslSdpaRdnaBinding _binding;
    SdpaProblem _problem;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> _scaleOperand;
    std::array<OperandStrides, 5> _strides;
    BiasStrides _biasStrides;
    PhiloxSources _philox;
    std::optional<DropoutMaskLaunch> _dropoutMask;
    int32_t _headDimArgument = 0;
};

/**
 * @brief The native dispatch behind this pack's UDD. Everything graph/kernel-derived
 *        resolves once at prepare(); launch() only resolves buffers and the scale, so
 *        nothing mutates once prepared and concurrent execution is safe.
 */
class FlydslSdpaGfx1250DispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    /// @param kernelCompiler Must outlive this handler; both are process-lifetime. Unused in
    /// practice -- every kernel this pack selects comes from a kpack archive -- but
    /// buildIngestorKernelCode decides that from the kernel's source kind, not from here.
    /// @param kpackLoader Same must-outlive contract.
    FlydslSdpaGfx1250DispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                     const compilation::KpackKernelLoader& kpackLoader)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
    {
    }

    /// The kernel's scratch is LDS and registers; a by-value dropout seed
    /// needs eight workspace bytes for its device read.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& bound,
                          [[maybe_unused]] const KernelDefinition& kernel) const override
    {
#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
        if(materializedProfile(kernel))
        {
            const auto binding = flydslSdpaRdnaBinding(bound);
            const auto problem
                = problemFor(requireTensor(context, binding.q), requireTensor(context, binding.k));
            return materialized_sdpa::workspaceBytes(
                materializedShape(context, binding, problem, kernel), context.deviceId);
        }
#endif
        const auto binding = flydslSdpaRdnaBinding(bound);
        const bool hasSeed = philoxSources(context, binding).seedValue.has_value();
        if((binding.queryCumulative && binding.seqLenQ != NO_SEQ_LEN)
           || (binding.keyCumulative && binding.seqLenKv != NO_SEQ_LEN))
        {
            const int64_t batch = requireTensor(context, binding.q).dims()->Get(BATCH_AXIS);
            return cuSeqLenWorkspaceLayout(binding, batch, hasSeed).totalBytes;
        }
        return hasSeed ? SEED_WORKSPACE_BYTES : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        if(!flydslSdpaGfx1250KernelMatches(context, bound, kernel))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, "flydsl_sdpa_gfx1250: incompatible candidate");
        }
        const auto binding = flydslSdpaRdnaBinding(bound);
#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
        if(materializedProfile(kernel))
        {
            const auto problem
                = problemFor(requireTensor(context, binding.q), requireTensor(context, binding.k));
            const auto shape = materializedShape(context, binding, problem, kernel);
            const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
            auto code = buildIngestorKernelCode(_kernelCompiler,
                                                _kpackLoader,
                                                context,
                                                kernel,
                                                options,
                                                materialized_sdpa::signature());
            return std::make_unique<PreparedMaterialized>(
                std::move(code), shape, context.deviceId, binding, materializedUids(binding));
        }
#endif

        // kernel_match declines a candidate without a usable tile, so this is defence in
        // depth: the grid and block below come from block_m, and there is no tile to
        // substitute that would not launch this object with another's geometry.
        const auto tile = candidateTile(kernel);
        if(!tile.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_gfx1250: kernel '" + toString(kernel.kernelId)
                    + "' declares no usable block_m/block_n tile");
        }

        const auto& q = requireTensor(context, binding.q);
        const auto& k = requireTensor(context, binding.k);
        const auto& v = requireTensor(context, binding.v);
        const auto& o = requireTensor(context, binding.o);
        auto problem = problemFor(q, k);
        problem.numVHeads = v.dims()->Get(HEAD_AXIS);
        problem.headDimV = v.dims()->Get(HEAD_DIM_AXIS);

        // Build defines are ignored on the kpack path, but the signature still wants an
        // options object. Built from the arch alone: the tensor overload classifies a 4-D
        // stride order as NCHW or NHWC and throws for anything else, which attention
        // layouts are.
        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);

        auto code = buildIngestorKernelCode(_kernelCompiler,
                                            _kpackLoader,
                                            context,
                                            kernel,
                                            options,
                                            flydslSdpaGfx1250KernelSignature());

        // `batch_x_qtiles_x_heads_x_dv_split`: one workgroup per (batch, query tile,
        // head, output-column tile), each block_m / 16 waves of 32. kernel_match
        // bounded it.
        const auto gridX = candidateGrid(problem, *tile);
        if(!gridX.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_gfx1250: launch grid exceeds int32 for kernel '"
                    + toString(kernel.kernelId) + "'");
        }
        code.setBlockSize(
            static_cast<unsigned int>(tile->blockM / WAVE_ROWS * tile->wavesPerRowTile * WAVE_SIZE),
            1,
            1);
        code.setGridSize(static_cast<unsigned int>(*gridX), 1, 1);

        std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleOperand;
        if(binding.scaleSource == ScaleSource::TENSOR)
        {
            scaleOperand = hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), binding.scale, "scale");
        }

        const auto biasStrides
            = candidateBiasStrides(context, binding.bias, kernel, problem, *tile);
        if(!biasStrides.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_gfx1250: the bound bias is not one the kernel can read");
        }
        // Packed (THD) sequences: a batch's base is its first
        // token's row times the batch stride, so each operand's batch stride is its sequence
        // stride (the LSE is packed through Q's table alike, as the graph match requires).
        std::array<OperandStrides, 5> strides{
            stridesOf(q),
            stridesOf(k),
            stridesOf(v),
            stridesOf(o),
            binding.stats == NO_STATS ? OperandStrides{}
                                      : stridesOf(requireTensor(context, binding.stats))};
        if(binding.packed())
        {
            for(auto& operand : strides)
            {
                operand.batch = operand.sequence;
            }
        }

        // The RNG dump's writer (FlydslSdpaRngDump.hpp), when the graph names a dump.
        auto dropoutMask = prepareDropoutMask(_kpackLoader,
                                              context,
                                              kernel,
                                              binding.rngDump,
                                              problem.batch,
                                              problem.numHeads,
                                              problem.seqLenQ,
                                              problem.seqLenKv);

#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
        if((binding.queryCumulative && binding.seqLenQ != NO_SEQ_LEN)
           || (binding.keyCumulative && binding.seqLenKv != NO_SEQ_LEN))
        {
            if(const hipError_t status = gfx1250_sdpa_engine::resolveCuSeqLenKernel();
               status != hipSuccess)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    "flydsl_sdpa_gfx1250: failed to resolve cuSeqLenToLengths kernel: "
                        + std::string(hipGetErrorString(status)));
            }
        }
#endif
        return std::make_unique<PreparedFlydslSdpaGfx1250>(std::move(code),
                                                           binding,
                                                           problem,
                                                           scaleOperand,
                                                           strides,
                                                           *biasStrides,
                                                           philoxSources(context, binding),
                                                           std::move(dropoutMask),
                                                           rdnaHeadDimArgument(problem, kernel));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
        if(const auto* materialized = dynamic_cast<const PreparedMaterialized*>(&prepared))
        {
            flydsl_sdpa_gfx1250::validateBuffers(
                materialized->binding, deviceBuffers, numDeviceBuffers, {});
            std::array<void*, 5> buffers{};
            for(size_t i = 0; i < buffers.size(); ++i)
            {
                buffers[i] = hipdnn_plugin_sdk::findDeviceBuffer(
                                 materialized->uids[i], deviceBuffers, numDeviceBuffers)
                                 .ptr;
            }
            materialized->plan.execute(handle.getStream(), buffers, workspace);
            return;
        }
#endif
        const auto& preparedSdpa = dynamic_cast<const PreparedFlydslSdpaGfx1250&>(prepared);
        const auto& binding = preparedSdpa.binding();
        flydsl_sdpa_gfx1250::validateBuffers(
            binding, deviceBuffers, numDeviceBuffers, preparedSdpa.philox());
        const auto& problem = preparedSdpa.problem();
        const float scale = launchScale(
            binding, preparedSdpa.scaleOperand(), deviceBuffers, numDeviceBuffers, false);

        const auto q
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, deviceBuffers, numDeviceBuffers);
        const auto k
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, deviceBuffers, numDeviceBuffers);
        const auto v
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, deviceBuffers, numDeviceBuffers);
        const auto o
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, deviceBuffers, numDeviceBuffers);
        // The kernel writes the LSE output only when flags bit 0 is set, so with no stats tensor
        // the pointer is never dereferenced. The bias and the sink are read only by the
        // has_bias and has_sink objects, which kernel_match pairs with a bound one.
        void* stats = optionalBuffer(binding.stats, deviceBuffers, numDeviceBuffers);
        void* bias = optionalBuffer(binding.bias, deviceBuffers, numDeviceBuffers);
        void* sink = optionalBuffer(binding.sink, deviceBuffers, numDeviceBuffers);
        // The head stride, with bit 32 set for the FLOAT sink.
        const int64_t sinkStride = rdnaSinkStrideArgument(binding.sinkStride, binding.sinkFloat);
        // Each batch's lengths under padding; null (the launch's lengths) for a dense graph.
        // seq_len_kv alone over packed sequences: the query lengths are Q's table one entry on
        // (queryLengthsArgument).
        void* seqLenQ
            = queryLengthsArgument(optionalBuffer(binding.seqLenQ, deviceBuffers, numDeviceBuffers),
                                   binding.seqLenQ,
                                   binding.raggedOffsetQ);
        void* seqLenKv = optionalBuffer(binding.seqLenKv, deviceBuffers, numDeviceBuffers);
#ifdef HIPDNN_GFX1250_SDPA_ALGORITHMS
        if((binding.queryCumulative && binding.seqLenQ != NO_SEQ_LEN)
           || (binding.keyCumulative && binding.seqLenKv != NO_SEQ_LEN))
        {
            const auto wsLayout = cuSeqLenWorkspaceLayout(
                binding, problem.batch, preparedSdpa.philox().seedValue.has_value());
            if(workspace == nullptr)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_gfx1250: null workspace for cu_seq_len conversion");
            }
            auto* wsBytes = static_cast<uint8_t*>(workspace);
            const auto* cuQPtr = binding.queryCumulative
                                     ? static_cast<const int32_t*>(optionalBuffer(
                                           binding.seqLenQ, deviceBuffers, numDeviceBuffers))
                                     : nullptr;
            const auto* cuKvPtr = binding.keyCumulative
                                      ? static_cast<const int32_t*>(optionalBuffer(
                                            binding.seqLenKv, deviceBuffers, numDeviceBuffers))
                                      : nullptr;
            int32_t* wsLenQ = cuQPtr != nullptr
                                  ? reinterpret_cast<int32_t*>(wsBytes + wsLayout.offsetQ)
                                  : nullptr;
            int32_t* wsLenKv = cuKvPtr != nullptr
                                   ? reinterpret_cast<int32_t*>(wsBytes + wsLayout.offsetKv)
                                   : nullptr;
            const hipError_t status = gfx1250_sdpa_engine::cuSeqLenToLengths(
                handle.getStream(), cuQPtr, cuKvPtr, wsLenQ, wsLenKv, problem.batch);
            if(status != hipSuccess)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    "flydsl_sdpa_gfx1250: cuSeqLenToLengths launch failed");
            }
            if(wsLenQ != nullptr)
            {
                seqLenQ = wsLenQ;
            }
            if(wsLenKv != nullptr)
            {
                seqLenKv = wsLenKv;
            }
        }
#endif
        // Each packed sequence's token range; null when not packed.
        void* rowOffQ = optionalBuffer(binding.raggedOffsetQ, deviceBuffers, numDeviceBuffers);
        void* rowOffKv = optionalBuffer(binding.raggedOffsetK, deviceBuffers, numDeviceBuffers);
        // Read by a has_dropout object only.
        const auto dropout = philoxLaunchArgs(binding,
                                              preparedSdpa.philox(),
                                              deviceBuffers,
                                              numDeviceBuffers,
                                              workspace,
                                              handle.getStream());

        const auto& s = preparedSdpa.strides();
        const auto& b = preparedSdpa.biasStrides();

        // Changing this argument list means changing flydslSdpaGfx1250KernelSignature() with it.
        preparedSdpa.kernelForStream(handle.getStream())
            .launch(handle.getStream(),
                    q.ptr,
                    k.ptr,
                    v.ptr,
                    o.ptr,
                    stats,
                    static_cast<int32_t>(problem.seqLenQ),
                    static_cast<int32_t>(problem.seqLenKv),
                    static_cast<int32_t>(problem.numHeads),
                    static_cast<int32_t>(problem.numHeads / problem.numKvHeads),
                    static_cast<int32_t>(binding.rightBound),
                    static_cast<int32_t>(binding.leftBound),
                    static_cast<int32_t>(binding.alignBottomRight),
                    rdnaLaunchFlags(binding),
                    scale,
                    s[0].batch,
                    s[0].sequence,
                    s[0].head,
                    s[1].batch,
                    s[1].sequence,
                    s[1].head,
                    s[2].batch,
                    s[2].sequence,
                    s[2].head,
                    s[3].batch,
                    s[3].sequence,
                    s[3].head,
                    s[4].batch,
                    s[4].sequence,
                    s[4].head,
                    bias,
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    preparedSdpa.headDimArgument(),
                    static_cast<int32_t>(problem.numHeads / problem.numVHeads),
                    sink,
                    sinkStride,
                    seqLenQ,
                    seqLenKv,
                    rowOffQ,
                    rowOffKv,
                    dropout.seed,
                    dropout.offset1,
                    dropout.offset2,
                    dropout.threshold,
                    dropout.scale);
        // The keep mask the launch above applied, on its stream after it.
        if(preparedSdpa.dropoutMask().has_value())
        {
            preparedSdpa.dropoutMask()->launch(handle.getStream(),
                                               deviceBuffers,
                                               numDeviceBuffers,
                                               dropout.seed,
                                               dropout.offset1,
                                               dropout.offset2,
                                               dropout.threshold);
        }
    }

private:
    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
};

} // namespace

static compilation::KpackModuleCache& flydslSdpaGfx1250KpackModuleCache()
{
    // Process-lifetime, and this pack's own: a cache key is (archive, toc_key, arch), so a
    // cache shared with another pack would answer that pack's lookups too -- including the
    // RMS-norm pack, which reads the same archive.
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void resetFlydslSdpaGfx1250ModuleCache()
{
    flydslSdpaGfx1250KpackModuleCache().clear();
}

namespace
{

/// This pack's dispatch handler, process-lifetime: the registry holds a non-owning pointer
/// to it, but a provider's Container is created and destroyed per handle. A graph whose head
/// dim is not a multiple of 8 runs on padded copies (FlydslSdpaHeadPad.hpp); every other
/// graph reaches the engine's own handler unchanged.
const flydsl_sdpa::HeadPadDispatchHandler& flydslSdpaGfx1250DispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_kernelCompiler;
    static const compilation::KpackKernelLoader s_kpackLoader(flydslSdpaGfx1250KpackModuleCache());
    static const FlydslSdpaGfx1250DispatchHandler s_engineHandler(s_kernelCompiler, s_kpackLoader);
    static const flydsl_sdpa::HeadPadDispatchHandler s_dispatchHandler(
        s_engineHandler, s_kpackLoader, &isDirectOdd);
    return s_dispatchHandler;
}

/// The engine's matchers and score, padding a head dim off 8 (FlydslSdpaHeadPad.hpp).
using RdnaHeadPad = flydsl_sdpa::HeadPadMatchers<&flydslSdpaGfx1250GraphMatches,
                                                 &flydslSdpaGfx1250KernelMatches,
                                                 &flydslSdpaGfx1250Score>;

bool matchOriginalOrPaddedGraph(const MatchContext& context,
                                const BoundTokens& bound,
                                const KernelDefinition& kernel)
{
    if(isDirectOdd(kernel))
    {
        return flydslSdpaGfx1250KernelMatches(context, bound, kernel);
    }
    // These schedules were measured on original operands, not padded copies.
    if((flydsl_sdpa_local_schedule::shapeOf(kernel) != nullptr
        || integerMetadata(kernel, "fp32_wmma").value_or(0) != 0)
       && flydsl_sdpa::needsHeadPad(context))
    {
        return false;
    }
    return RdnaHeadPad::kernelMatches(context, bound, kernel);
}

} // namespace

bool shouldPreferWideTransportGfx1250(const MatchContext& context,
                                      const std::vector<DescriptorSet>& sets)
{
    const auto bound = flydslSdpaGfx1250GraphMatches(context);
    if(!bound)
    {
        return false;
    }
    const auto binding = flydslSdpaRdnaBinding(*bound);
    const auto& v = requireTensor(context, binding.v);
    auto p = problemFor(requireTensor(context, binding.q), requireTensor(context, binding.k));
    p.numVHeads = v.dims()->Get(HEAD_AXIS);
    p.headDimV = v.dims()->Get(HEAD_DIM_AXIS);
    if((p.headDim == 192 && p.headDimV == 128) || !matchesWideTransport(binding, p))
    {
        return false;
    }
    const auto dtype = kernelDataTypeName(p.dataType);
    static const std::string s_headDimMax{HEAD_DIM_MAX_FIELD};
    for(const auto& set : sets)
    {
        if(set.engine.name != "hipkernel:flydsl_sdpa_gfx1250")
        {
            continue;
        }
        for(const auto& pack : set.packs)
        {
            for(const auto& row : pack.kernels)
            {
                const auto it = row.metadata.find("wide_transport");
                const auto* value
                    = it == row.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
                const auto& arch = row.arch.empty() ? pack.arch : row.arch;
                if(value == nullptr || *value != 1
                   || std::find(arch.begin(), arch.end(), "gfx1250") == arch.end())
                {
                    continue;
                }
                const auto widthIt = row.metadata.find(s_headDimMax);
                const auto typeIt = row.metadata.find("dtype");
                const auto* width = widthIt == row.metadata.end()
                                        ? nullptr
                                        : std::get_if<int64_t>(&widthIt->second);
                const auto* type = typeIt == row.metadata.end()
                                       ? nullptr
                                       : std::get_if<std::string>(&typeIt->second);
                if(width != nullptr && *width == p.headDim && type != nullptr && dtype
                   && *type == *dtype)
                {
                    return true;
                }
            }
        }
    }
    return false;
}

void registerFlydslSdpaGfx1250Symbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &RdnaHeadPad::graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &matchOriginalOrPaddedGraph);
    scope.add(std::string(SCORE_SYMBOL), &RdnaHeadPad::score);
    scope.add(std::string(DISPATCH_SYMBOL), &flydslSdpaGfx1250DispatchHandler());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
