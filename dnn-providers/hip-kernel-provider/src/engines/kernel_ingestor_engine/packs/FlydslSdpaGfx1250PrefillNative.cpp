// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaGfx1250Common.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaHeadPad.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
using namespace hipdnn_plugin_sdk::ingestor;

namespace
{
using namespace flydsl_sdpa_rdna;

constexpr std::string_view GRAPH_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_gfx1250_prefill.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL
    = "hipkernel.flydsl_sdpa_gfx1250_prefill.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "hipkernel.flydsl_sdpa_gfx1250_prefill.score";
constexpr std::string_view DISPATCH_SYMBOL = "hipkernel.flydsl_sdpa_gfx1250_prefill.dispatch";
// gfx1250 architected SGPRs carry 16-bit blockIdx.y/blockIdx.z (up to 65536).
constexpr int64_t GRID_YZ_LIMIT = 65536;
constexpr int64_t BLOCK_THREADS = 256;
constexpr int32_t COMPACT_VARLEN_BITS = 0x0B0B;
constexpr int32_t BOTTOM_RIGHT_BIT = 1 << 17;
constexpr int64_t ALIGNED_CAUSAL_QUERY_TILE = 32;
constexpr int64_t ALIGNED_CAUSAL_PREFER_MIN_SEQUENCE = 256;
constexpr int64_t ALIGNED_CAUSAL_WIDTH = 256;
constexpr int64_t CARRY_ZERO_INCUMBENT_MIN_SEQUENCE = 16384;
constexpr int64_t CARRY_ZERO_PREFER_MIN_SEQUENCE = 512;
constexpr std::string_view ALIGNED_CAUSAL_FIELD = "aligned_causal";
constexpr std::string_view SINGLE_KV_TILE_FIELD = "single_kv_tile";
constexpr std::string_view CARRY_ZERO_FIELD = "carry_zero";

// The m32x8 performance family serves dense and compact ragged sequences.
// Padding/used lengths need a tail fill absent from this algorithm; the broad
// gfx1250 engine serves those graphs, as well as bias/dropout/independent V heads.
std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    auto bound = flydsl_sdpa_gfx1250::graphMatches(context, false);
    if(!bound.has_value())
    {
        return std::nullopt;
    }
    const auto binding = flydslSdpaRdnaBinding(*bound);
    if(!flydsl_sdpa_gfx1250::gfx1250PackedVarlenSupported(context, binding) || binding.padded()
       || binding.bias != NO_BIAS || binding.dropsOut() || binding.rngDump != NO_RNG_DUMP
       || (binding.sink != NO_SINK && !binding.sinkFloat))
    {
        return std::nullopt;
    }
    const auto& k = requireTensor(context, binding.k);
    const auto& v = requireTensor(context, binding.v);
    if(k.dims()->Get(HEAD_AXIS) != v.dims()->Get(HEAD_AXIS))
    {
        return std::nullopt;
    }
    return bound;
}

std::optional<int64_t> gridX(const SdpaProblem& problem, int64_t blockM)
{
    if(blockM <= 0 || problem.numKvHeads <= 0)
    {
        return std::nullopt;
    }
    const auto packedRows
        = checkedProduct({problem.seqLenQ, problem.numHeads / problem.numKvHeads});
    if(!packedRows.has_value() || *packedRows > INT32_LIMIT)
    {
        return std::nullopt;
    }
    const auto blocks = (*packedRows - 1) / blockM + 1;
    return blocks > INT32_LIMIT ? std::nullopt : std::optional<int64_t>(blocks);
}

bool sequenceSpanFits(const data_objects::TensorAttributes& tensor,
                      bool packed,
                      int64_t elementBytes)
{
    for(const auto axis : {BATCH_AXIS, HEAD_AXIS, SEQ_AXIS})
    {
        if((axis != BATCH_AXIS || !packed) && tensor.dims()->Get(axis) > 1
           && tensor.strides()->Get(axis) > INT32_LIMIT)
        {
            return false;
        }
    }
    const auto rows
        = checkedProduct({tensor.dims()->Get(SEQ_AXIS) - 1,
                          tensor.dims()->Get(SEQ_AXIS) > 1 ? tensor.strides()->Get(SEQ_AXIS) : 0});
    const auto heads = checkedProduct(
        {tensor.dims()->Get(HEAD_AXIS) - 1,
         tensor.dims()->Get(HEAD_AXIS) > 1 ? tensor.strides()->Get(HEAD_AXIS) : 0});
    return rows.has_value() && heads.has_value()
           && *rows <= INT32_LIMIT / elementBytes - *heads - tensor.dims()->Get(HEAD_DIM_AXIS);
}

bool isDenseAlignedCausalTensor(const data_objects::TensorAttributes& tensor,
                                int64_t batch,
                                int64_t heads,
                                int64_t sequence)
{
    const auto& dims = *tensor.dims();
    const auto& strides = *tensor.strides();
    if(dims.Get(BATCH_AXIS) != batch || dims.Get(HEAD_AXIS) != heads
       || dims.Get(SEQ_AXIS) != sequence || dims.Get(HEAD_DIM_AXIS) != ALIGNED_CAUSAL_WIDTH
       || strides.Get(HEAD_DIM_AXIS) != 1)
    {
        return false;
    }
    const auto bshdSeq = checkedProduct({heads, ALIGNED_CAUSAL_WIDTH});
    const auto bhsdHead = checkedProduct({sequence, ALIGNED_CAUSAL_WIDTH});
    const auto batchSpan = checkedProduct({heads, sequence, ALIGNED_CAUSAL_WIDTH});
    const bool bshd = bshdSeq.has_value()
                      && (heads == 1 || strides.Get(HEAD_AXIS) == ALIGNED_CAUSAL_WIDTH)
                      && (sequence == 1 || strides.Get(SEQ_AXIS) == *bshdSeq);
    const bool bhsd = bhsdHead.has_value()
                      && (sequence == 1 || strides.Get(SEQ_AXIS) == ALIGNED_CAUSAL_WIDTH)
                      && (heads == 1 || strides.Get(HEAD_AXIS) == *bhsdHead);
    return batchSpan.has_value() && (bshd || bhsd)
           && (batch == 1 || strides.Get(BATCH_AXIS) == *batchSpan)
           && sequenceSpanFits(tensor, false, 2);
}

bool matchesAlignedCausalGraph(const FlydslSdpaRdnaBinding& binding,
                               const data_objects::TensorAttributes& q,
                               const data_objects::TensorAttributes& k,
                               const data_objects::TensorAttributes& v,
                               const data_objects::TensorAttributes& o)
{
    const auto batch = q.dims()->Get(BATCH_AXIS);
    const auto heads = q.dims()->Get(HEAD_AXIS);
    const auto kvHeads = k.dims()->Get(HEAD_AXIS);
    const auto seqLen = q.dims()->Get(SEQ_AXIS);
    return !binding.packed() && !binding.padded() && binding.bias == NO_BIAS
           && binding.sink == NO_SINK && !binding.dropsOut() && binding.rngDump == NO_RNG_DUMP
           && binding.leftBound == UNBOUNDED && binding.rightBound == 0
           && binding.alignBottomRight == 0 && binding.scaleSource == ScaleSource::BAKED
           && batch >= 1 && batch <= GRID_YZ_LIMIT && kvHeads >= 1 && kvHeads <= GRID_YZ_LIMIT
           && heads == kvHeads * 4 && v.dims()->Get(HEAD_AXIS) == kvHeads
           && seqLen >= ALIGNED_CAUSAL_QUERY_TILE && seqLen % ALIGNED_CAUSAL_QUERY_TILE == 0
           && k.dims()->Get(SEQ_AXIS) == seqLen
           && isDenseAlignedCausalTensor(q, batch, heads, seqLen)
           && isDenseAlignedCausalTensor(k, batch, kvHeads, seqLen)
           && isDenseAlignedCausalTensor(v, batch, kvHeads, seqLen)
           && isDenseAlignedCausalTensor(o, batch, heads, seqLen);
}

bool statsSpanFits(const MatchContext& context, const FlydslSdpaRdnaBinding& binding)
{
    return binding.stats == NO_STATS
           || sequenceSpanFits(
               requireTensor(context, binding.stats), binding.packed(), sizeof(float));
}

bool prefillTensorsFit(const MatchContext& context,
                       const FlydslSdpaRdnaBinding& binding,
                       const data_objects::TensorAttributes& q,
                       const data_objects::TensorAttributes& k,
                       const data_objects::TensorAttributes& v,
                       const data_objects::TensorAttributes& o)
{
    // TDM rows are 16-byte aligned. Physical BHSD/BSHD, packed QKV and
    // independent noncompact row pitches are otherwise retained.
    for(const auto* tensor : {&q, &k, &v, &o})
    {
        for(const auto axis : {BATCH_AXIS, HEAD_AXIS, SEQ_AXIS})
        {
            if((axis != BATCH_AXIS || !binding.packed()) && tensor->dims()->Get(axis) > 1
               && tensor->strides()->Get(axis) % 8 != 0)
            {
                return false;
            }
        }
        if(!sequenceSpanFits(*tensor, binding.packed(), 2))
        {
            return false;
        }
    }
    return statsSpanFits(context, binding);
}

// carry_zero=1 disables ring head carry for BF16 D=128 M256/N128 prefill.
// No layout/scale/stats restriction applies: gqa=16 has only carry_zero=1
// causal objects (any Sq), while gqa in {1,4,8} uses carry_zero=1 at Sq>=2048
// so shorter sequences retain the carry_zero=0 / M128 N64 incumbent.
bool matchesCarryZeroGraph(const MatchContext& context, const FlydslSdpaRdnaBinding& binding)
{
    if(binding.padded() || binding.bias != NO_BIAS || binding.sink != NO_SINK || binding.dropsOut()
       || binding.rngDump != NO_RNG_DUMP)
    {
        return false;
    }
    const auto& q = requireTensor(context, binding.q);
    const auto& k = requireTensor(context, binding.k);
    const auto& v = requireTensor(context, binding.v);
    const auto& o = requireTensor(context, binding.o);
    const auto p = problemFor(q, k);
    const auto headDimV = v.dims()->Get(HEAD_DIM_AXIS);
    const auto numVHeads = v.dims()->Get(HEAD_AXIS);
    if(p.dataType != data_objects::DataType::BFLOAT16 || p.headDim != 128 || headDimV != 128
       || numVHeads != p.numKvHeads || p.batch > GRID_YZ_LIMIT || p.numKvHeads > GRID_YZ_LIMIT
       || p.numKvHeads <= 0 || p.numHeads % p.numKvHeads != 0)
    {
        return false;
    }
    const auto ratio = p.numHeads / p.numKvHeads;
    const bool causal = binding.leftBound != UNBOUNDED || binding.rightBound != UNBOUNDED;
    if(ratio == 16)
    {
        if(!causal)
        {
            return false;
        }
    }
    else if(ratio == 8)
    {
        if(!causal || p.seqLenQ < CARRY_ZERO_INCUMBENT_MIN_SEQUENCE)
        {
            return false;
        }
    }
    else if(ratio == 1 || ratio == 4)
    {
        if(p.seqLenQ < CARRY_ZERO_INCUMBENT_MIN_SEQUENCE)
        {
            return false;
        }
    }
    else
    {
        return false;
    }
    return prefillTensorsFit(context, binding, q, k, v, o) && gridX(p, 256).has_value();
}

bool kernelMatches(const MatchContext& context,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250")
    {
        return false;
    }
    const auto binding = flydslSdpaRdnaBinding(bound);
    if(binding.padded() || binding.bias != NO_BIAS || binding.dropsOut()
       || binding.rngDump != NO_RNG_DUMP || (binding.sink != NO_SINK && !binding.sinkFloat))
    {
        return false;
    }
    const auto& q = requireTensor(context, binding.q);
    const auto& k = requireTensor(context, binding.k);
    const auto& v = requireTensor(context, binding.v);
    const auto& o = requireTensor(context, binding.o);
    auto problem = problemFor(q, k);
    problem.numVHeads = v.dims()->Get(HEAD_AXIS);
    problem.headDimV = v.dims()->Get(HEAD_DIM_AXIS);
    if(problem.numVHeads != problem.numKvHeads || problem.batch > GRID_YZ_LIMIT
       || problem.numKvHeads > GRID_YZ_LIMIT)
    {
        return false;
    }
    if(!prefillTensorsFit(context, binding, q, k, v, o))
    {
        return false;
    }
    const auto dtype = kernelDataTypeName(problem.dataType);
    const auto tiles = integerMetadata(kernel, "query_tiles");
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    const auto ratio = problem.numHeads / problem.numKvHeads;
    if(!dtype.has_value() || stringMetadata(kernel, DTYPE_FIELD) != *dtype
       || integerMetadata(kernel, HEAD_DIM_FIELD) != problem.headDim
       || integerMetadata(kernel, HEAD_DIM_V_FIELD) != problem.headDimV
       || integerMetadata(kernel, HEAD_DIM_MAX_FIELD) != problem.headDim
       || integerMetadata(kernel, "gqa_ratio") != ratio
       || (ratio != 1 && ratio != 4 && ratio != 8 && ratio != 16)
       || integerMetadata(kernel, "block_threads") != BLOCK_THREADS || !tiles.has_value()
       || (*tiles != 1 && *tiles != 2) || !blockM.has_value() || *blockM != 128 * *tiles
       || integerMetadata(kernel, HAS_BIAS_FIELD) != 0
       || integerMetadata(kernel, HAS_DROPOUT_FIELD) != 0
       || integerMetadata(kernel, HAS_SINK_FIELD) != (binding.sink == NO_SINK ? 0 : 1)
       || integerMetadata(kernel, CAUSAL_FIELD)
              != (binding.leftBound != UNBOUNDED || binding.rightBound != UNBOUNDED ? 1 : 0))
    {
        return false;
    }
    // The catalog default is materialized by the state manager. Do not
    // interpret an older fixed-length object's missing field as a baseline.
    const auto alignedCausal = integerMetadata(kernel, ALIGNED_CAUSAL_FIELD);
    if(!alignedCausal.has_value()
       || (*alignedCausal != 0
           && (*alignedCausal != 1 || *tiles != 1 || integerMetadata(kernel, BLOCK_N_FIELD) != 64
               || !matchesAlignedCausalGraph(binding, q, k, v, o))))
    {
        return false;
    }
    const auto singleKvTile = integerMetadata(kernel, SINGLE_KV_TILE_FIELD).value_or(0);
    const auto carryZero = integerMetadata(kernel, CARRY_ZERO_FIELD).value_or(0);
    if((ratio == 16 && carryZero != 1)
       || (carryZero != 0
           && (carryZero != 1 || *alignedCausal != 0 || singleKvTile != 0 || *tiles != 2
               || integerMetadata(kernel, BLOCK_N_FIELD) != 128
               || !matchesCarryZeroGraph(context, binding))))
    {
        return false;
    }
    if(singleKvTile != 0)
    {
        const bool wide = problem.headDim == 256;
        const int64_t blockN = wide ? 64 : 128;
        if(singleKvTile != 1 || *alignedCausal != 0 || *tiles != 1
           || integerMetadata(kernel, BLOCK_N_FIELD) != blockN
           || (!wide && problem.headDim != 64 && problem.headDim != 128)
           || problem.headDim != problem.headDimV || binding.packed() || binding.sink != NO_SINK
           || binding.leftBound != UNBOUNDED || binding.rightBound != 0
           || binding.alignBottomRight != 0 || problem.seqLenQ > blockN)
        {
            return false;
        }
    }
    // The smaller streaming tile reduces register pressure for multi-tile D128 causal
    // prefill across dense, packed, windowed, bottom-right, and sink graphs. Keep
    // Sq <= 128 on single_kv_tile / existing tiles to avoid a priority tie at Sq == 128.
    if(problem.headDim == 128 && problem.headDimV == 128 && *tiles == 1
       && integerMetadata(kernel, BLOCK_N_FIELD) == 64 && singleKvTile == 0
       && problem.seqLenQ <= 128)
    {
        return false;
    }
    return gridX(problem, *blockM).has_value();
}

double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.priority);
}

// The exact AIW-compatible 50-slot ABI; the gfx1250 algorithm has its own
// grid/mask/varlen semantics, not AIW's sentinel or query-head grid.
const std::vector<KernelArgument>& signature()
{
    static const auto s_signature = [] {
        const KernelArgument pointer{"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
        const KernelArgument i32{"by_value", static_cast<uint32_t>(sizeof(int32_t)), 0, ""};
        const KernelArgument f32{"by_value", static_cast<uint32_t>(sizeof(float)), 0, ""};
        const KernelArgument i64{"by_value", static_cast<uint32_t>(sizeof(int64_t)), 0, ""};
        std::vector<KernelArgument> arguments(10, pointer);
        arguments.insert(arguments.end(), 6, i32);
        arguments.insert(arguments.end(), {pointer, pointer, i64, pointer, pointer, i32, f32});
        arguments.insert(arguments.end(), 4, i32);
        arguments.push_back(f32);
        arguments.insert(arguments.end(), 15, i64);
        arguments.insert(arguments.end(), {pointer, i64, i64, i32, i64, i64, i64});
        return arguments;
    }();
    return s_signature;
}

class PreparedPrefill : public PreparedDispatch
{
public:
    PreparedPrefill(IngestorKernelCode code,
                    FlydslSdpaRdnaBinding binding,
                    SdpaProblem problem,
                    std::optional<hipdnn_plugin_sdk::ScalarOperand> scale,
                    std::array<OperandStrides, 5> strides)
        : code(std::move(code))
        , binding(binding)
        , problem(problem)
        , scale(scale)
        , strides(strides)
    {
    }

    IngestorKernelCode code;
    FlydslSdpaRdnaBinding binding;
    SdpaProblem problem;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> scale;
    std::array<OperandStrides, 5> strides;
};

class PrefillDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    PrefillDispatchHandler(const compilation::IKernelCompiler& compiler,
                           const compilation::KpackKernelLoader& loader)
        : _compiler(compiler)
        , _loader(loader)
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
        if(!kernelMatches(context, bound, kernel))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_gfx1250_prefill: incompatible candidate");
        }
        const auto binding = flydslSdpaRdnaBinding(bound);
        const auto& q = requireTensor(context, binding.q);
        const auto& k = requireTensor(context, binding.k);
        const auto& v = requireTensor(context, binding.v);
        const auto& o = requireTensor(context, binding.o);
        auto problem = problemFor(q, k);
        problem.numVHeads = v.dims()->Get(HEAD_AXIS);
        problem.headDimV = v.dims()->Get(HEAD_DIM_AXIS);
        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        auto code
            = buildIngestorKernelCode(_compiler, _loader, context, kernel, options, signature());
        code.setBlockSize(static_cast<unsigned int>(BLOCK_THREADS), 1, 1);
        code.setGridSize(
            static_cast<unsigned int>(*gridX(problem, *integerMetadata(kernel, BLOCK_M_FIELD))),
            static_cast<unsigned int>(problem.numKvHeads),
            static_cast<unsigned int>(problem.batch));
        std::optional<hipdnn_plugin_sdk::ScalarOperand> scale;
        if(binding.scaleSource == ScaleSource::TENSOR)
        {
            scale = hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), binding.scale, "scale");
        }
        const std::array<OperandStrides, 5> strides{
            stridesOf(q),
            stridesOf(k),
            stridesOf(v),
            stridesOf(o),
            binding.stats == NO_STATS ? OperandStrides{}
                                      : stridesOf(requireTensor(context, binding.stats))};
        return std::make_unique<PreparedPrefill>(std::move(code), binding, problem, scale, strides);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& dispatch,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* /*workspace*/) const override
    {
        const auto& prepared = dynamic_cast<const PreparedPrefill&>(dispatch);
        const auto& binding = prepared.binding;
        const auto& p = prepared.problem;
        flydsl_sdpa_gfx1250::validateBuffers(binding, buffers, count);
        const float scale = launchScale(binding, prepared.scale, buffers, count, false);
        void* q = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, buffers, count).ptr;
        void* k = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, buffers, count).ptr;
        void* v = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, buffers, count).ptr;
        void* o = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, buffers, count).ptr;
        void* lse = optionalBuffer(binding.stats, buffers, count);
        void* sink = optionalBuffer(binding.sink, buffers, count);
        void* offsetsQ = optionalBuffer(binding.raggedOffsetQ, buffers, count);
        void* offsetsK = optionalBuffer(binding.raggedOffsetK, buffers, count);
        const int32_t bits = (binding.packed() ? COMPACT_VARLEN_BITS : 0)
                             | (binding.alignBottomRight != 0 ? BOTTOM_RIGHT_BIT : 0);
        const auto& s = prepared.strides;
        void* absent = nullptr;
        constexpr int64_t ZERO_STRIDE = 0;
        prepared.code.kernelForStream(handle.getStream())
            .launch(handle.getStream(),
                    q,
                    k,
                    v,
                    absent,
                    o,
                    lse,
                    offsetsQ,
                    absent,
                    offsetsK,
                    absent,
                    bits,
                    static_cast<int32_t>(binding.packed() ? p.batch : 0),
                    static_cast<int32_t>(p.seqLenQ),
                    static_cast<int32_t>(p.seqLenKv),
                    static_cast<int32_t>(binding.leftBound),
                    static_cast<int32_t>(binding.rightBound),
                    absent,
                    absent,
                    int64_t{0},
                    absent,
                    absent,
                    int32_t{0},
                    1.0F,
                    static_cast<int32_t>(p.numHeads),
                    static_cast<int32_t>(p.numKvHeads),
                    static_cast<int32_t>(p.headDim),
                    static_cast<int32_t>(p.headDimV),
                    scale,
                    s[0].batch,
                    s[0].head,
                    s[0].sequence,
                    s[1].batch,
                    s[1].head,
                    s[1].sequence,
                    s[2].batch,
                    s[2].head,
                    s[2].sequence,
                    s[3].batch,
                    s[3].head,
                    s[3].sequence,
                    ZERO_STRIDE,
                    ZERO_STRIDE,
                    ZERO_STRIDE,
                    sink,
                    binding.sinkStride,
                    ZERO_STRIDE,
                    static_cast<int32_t>(p.numVHeads),
                    s[4].batch,
                    s[4].head,
                    s[4].sequence);
    }

private:
    const compilation::IKernelCompiler& _compiler;
    const compilation::KpackKernelLoader& _loader;
};

compilation::KpackModuleCache& moduleCache()
{
    static compilation::KpackModuleCache s_cache;
    return s_cache;
}

const flydsl_sdpa::HeadPadDispatchHandler& dispatchHandler()
{
    static const compilation::HiprtcKernelCompiler s_compiler;
    static const compilation::KpackKernelLoader s_loader(moduleCache());
    static const PrefillDispatchHandler s_inner(s_compiler, s_loader);
    static const flydsl_sdpa::HeadPadDispatchHandler s_handler(s_inner, s_loader);
    return s_handler;
}

using Matchers = flydsl_sdpa::HeadPadMatchers<&graphMatches, &kernelMatches, &score>;
} // namespace

bool shouldPreferCarryZeroGfx1250Prefill(const MatchContext& context,
                                         const std::vector<DescriptorSet>& sets)
{
    const auto bound = graphMatches(context);
    if(!bound || !matchesCarryZeroGraph(context, flydslSdpaRdnaBinding(*bound)))
    {
        return false;
    }
    const auto binding = flydslSdpaRdnaBinding(*bound);
    const auto p = problemFor(requireTensor(context, binding.q), requireTensor(context, binding.k));
    if(p.seqLenQ < CARRY_ZERO_PREFER_MIN_SEQUENCE)
    {
        return false;
    }
    const int64_t causal
        = binding.leftBound != UNBOUNDED || binding.rightBound != UNBOUNDED ? 1 : 0;
    for(const auto& set : sets)
    {
        if(set.engine.name != "hipkernel:flydsl_sdpa_gfx1250_prefill")
        {
            continue;
        }
        for(const auto& pack : set.packs)
        {
            for(const auto& row : pack.kernels)
            {
                const auto is = [&](const char* key, int64_t expected) {
                    const auto it = row.metadata.find(key);
                    const auto* value
                        = it == row.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
                    return value && *value == expected;
                };
                if(!is("carry_zero", 1))
                {
                    continue;
                }
                const auto& arch = row.arch.empty() ? pack.arch : row.arch;
                const auto dtype = row.metadata.find("dtype");
                const auto* dt = dtype == row.metadata.end()
                                     ? nullptr
                                     : std::get_if<std::string>(&dtype->second);
                if(dt != nullptr && *dt == "bf16"
                   && std::find(arch.begin(), arch.end(), "gfx1250") != arch.end()
                   && is("head_dim", 128) && is("head_dim_v", 128) && is("head_dim_max", 128)
                   && is("gqa_ratio", p.numHeads / p.numKvHeads) && is("causal", causal)
                   && is("query_tiles", 2) && is("block_m", 256) && is("block_n", 128)
                   && is("block_threads", 256) && is("has_sink", 0) && is("has_bias", 0)
                   && is("has_dropout", 0)
                   && (row.metadata.count("aligned_causal") == 0 || is("aligned_causal", 0))
                   && (row.metadata.count("single_kv_tile") == 0 || is("single_kv_tile", 0)))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

bool shouldPreferAlignedGfx1250Prefill(const MatchContext& context)
{
    const auto bound = graphMatches(context);
    if(!bound.has_value())
    {
        return false;
    }
    const auto binding = flydslSdpaRdnaBinding(*bound);
    const auto& q = requireTensor(context, binding.q);
    return q.dims()->Get(SEQ_AXIS) >= ALIGNED_CAUSAL_PREFER_MIN_SEQUENCE
           && matchesAlignedCausalGraph(binding,
                                        q,
                                        requireTensor(context, binding.k),
                                        requireTensor(context, binding.v),
                                        requireTensor(context, binding.o))
           && statsSpanFits(context, binding);
}

bool shouldPreferDenseGfx1250Prefill(const MatchContext& context)
{
    const auto bound = graphMatches(context);
    if(!bound)
    {
        return false;
    }
    const auto binding = flydslSdpaRdnaBinding(*bound);
    if(binding.packed() || binding.padded() || binding.bias != NO_BIAS || binding.sink != NO_SINK
       || binding.leftBound != UNBOUNDED || binding.alignBottomRight != 0 || binding.dropsOut()
       || binding.rngDump != NO_RNG_DUMP
       || (binding.rightBound != UNBOUNDED && binding.rightBound != 0)
       || binding.scaleSource != ScaleSource::BAKED)
    {
        return false;
    }
    const auto& q = requireTensor(context, binding.q);
    const auto& k = requireTensor(context, binding.k);
    const auto& v = requireTensor(context, binding.v);
    const auto& o = requireTensor(context, binding.o);
    const auto p = problemFor(q, k);
    const auto group = p.numHeads / p.numKvHeads;
    const bool mixed = p.headDim == 192 && (group == 1 || group == 4 || group == 8)
                       && v.dims()->Get(HEAD_DIM_AXIS) == 128
                       && o.dims()->Get(HEAD_DIM_AXIS) == 128;
    const bool narrow = p.headDim == 64 && group == 1 && binding.rightBound == UNBOUNDED
                        && v.dims()->Get(HEAD_DIM_AXIS) == 64 && o.dims()->Get(HEAD_DIM_AXIS) == 64
                        && p.seqLenQ >= 4096;
    if(p.dataType != data_objects::DataType::BFLOAT16 || (!mixed && !narrow)
       || p.seqLenQ != p.seqLenKv || p.seqLenQ < 2048 || p.seqLenQ > 32768 || p.seqLenQ % 128 != 0
       || !statsSpanFits(context, binding))
    {
        return false;
    }
    for(const auto* t : {&q, &k, &v, &o})
    {
        const auto width = t->dims()->Get(HEAD_DIM_AXIS);
        const auto heads = t == &k || t == &v ? p.numKvHeads : p.numHeads;
        const auto row = checkedProduct({heads, width});
        const auto batch = checkedProduct({p.seqLenQ, heads, width});
        if(!row || !batch || t->dims()->Get(HEAD_AXIS) != heads
           || t->strides()->Get(HEAD_DIM_AXIS) != 1 || t->strides()->Get(HEAD_AXIS) != width
           || t->strides()->Get(SEQ_AXIS) != *row
           || (p.batch > 1 && t->strides()->Get(BATCH_AXIS) != *batch))
        {
            return false;
        }
    }
    return true;
}

void registerFlydslSdpaGfx1250PrefillSymbols(SymbolScope<Handle>& scope)
{
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &Matchers::graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &Matchers::kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &Matchers::score);
    scope.add(std::string(DISPATCH_SYMBOL), &dispatchHandler());
}

void resetFlydslSdpaGfx1250PrefillModuleCache()
{
    moduleCache().clear();
}
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
