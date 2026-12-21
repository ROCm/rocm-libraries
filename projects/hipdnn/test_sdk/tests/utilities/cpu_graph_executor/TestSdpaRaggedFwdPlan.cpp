// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Checks the CPU ragged SDPA forward plan (RFC-0014: packed BSHD + ragged_offset). The plan only
// binds variant-pack buffers and graph attributes to CpuFpReferenceSdpaRagged, so each execute
// test compares it bit for bit with a direct reference call on the same host buffers. The direct
// call always uses element-unit offset tables, so a plan that mishandles token offsets, a
// separate V/O table or a ragged LSE table addresses different tokens and the outputs differ.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowRaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpaRagged.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/FloatOperandTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/RaggedLayoutTestSupport.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/RaggedSdpaTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceNotApplicableError.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaFwdPlan.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/SdpaRaggedFwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_data_sdk::utilities::SDPA_SEQ_AXIS;
using hipdnn_data_sdk::utilities::ShallowRaggedTensor;
using hipdnn_data_sdk::utilities::ShallowTensor;
using hipdnn_data_sdk::utilities::TensorBase;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

namespace
{

constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;
constexpr int64_t STATS_UID = 5;
constexpr int64_t RAGGED_OFFSET_Q_UID = 10;
constexpr int64_t RAGGED_OFFSET_KV_UID = 11;
constexpr int64_t RAGGED_OFFSET_V_UID = 12;
constexpr int64_t RAGGED_OFFSET_O_UID = 13;
constexpr int64_t RAGGED_OFFSET_STATS_UID = 14;
constexpr int64_t SCALE_UID = 20;
constexpr int64_t DESCALE_Q_UID = 21;
constexpr int64_t DESCALE_K_UID = 22;
constexpr int64_t DESCALE_V_UID = 23;
constexpr int64_t SEQ_LEN_Q_UID = 30;
constexpr int64_t SEQ_LEN_KV_UID = 31;

// Not in the tensor map. Setting an unsupported-mode uid to it is enough to reject the node.
constexpr int64_t UNUSED_UID = 99;

constexpr float O_SENTINEL = -7.0f;
constexpr float LSE_SENTINEL = -99.0f;
constexpr float SCALE_VALUE = 0.3f;

// The native element types of one Q/K/V/O data-type combination, which type the host buffers of a
// run. The builder reads the data types from the graph; it needs no such combination.
template <DataType QEnum, DataType KEnum, DataType VEnum, DataType OEnum>
struct RaggedTypeSet
{
    using QDataType = DataTypeToNative<QEnum>;
    using KDataType = DataTypeToNative<KEnum>;
    using VDataType = DataTypeToNative<VEnum>;
    using ODataType = DataTypeToNative<OEnum>;
};
using Bf16TypeSet
    = RaggedTypeSet<DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16, DataType::BFLOAT16>;
using Fp8TypeSet
    = RaggedTypeSet<DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::FP8_E4M3, DataType::BFLOAT16>;

int64_t maxOf(const std::vector<int64_t>& values)
{
    return *std::max_element(values.begin(), values.end());
}

size_t volume(const std::vector<int64_t>& dims)
{
    return static_cast<size_t>(
        std::accumulate(dims.begin(), dims.end(), int64_t{1}, std::multiplies<>()));
}

// Per-batch lengths and head geometry. Padded dims use the longest batch.
struct RaggedShape
{
    std::vector<int64_t> seqQ;
    std::vector<int64_t> seqKv;
    int64_t numHeads;
    int64_t numHeadsKv;
    int64_t headDimQk;
    int64_t headDimV;

    int64_t batch() const
    {
        return static_cast<int64_t>(seqQ.size());
    }
    std::vector<int64_t> qDims() const
    {
        return raggedDims(batch(), maxOf(seqQ), numHeads, headDimQk);
    }
    std::vector<int64_t> kDims() const
    {
        return raggedDims(batch(), maxOf(seqKv), numHeadsKv, headDimQk);
    }
    std::vector<int64_t> vDims() const
    {
        return raggedDims(batch(), maxOf(seqKv), numHeadsKv, headDimV);
    }
    std::vector<int64_t> oDims() const
    {
        return raggedDims(batch(), maxOf(seqQ), numHeads, headDimV);
    }
    std::vector<int64_t> lseDims() const
    {
        return raggedDims(batch(), maxOf(seqQ), numHeads, 1);
    }
};

// Unequal lengths, an empty batch, Sq != Skv per batch and GQA (H = 4, H_kv = 2).
const RaggedShape SMALL_SHAPE{{3, 0, 5}, {4, 0, 2}, 4, 2, 8, 8};

// Same structure with D_qk = 192 != D_v = 128, so Q/O and K/V token widths differ.
const RaggedShape WIDE_SHAPE{{3, 0, 2}, {2, 0, 4}, 4, 2, 192, 128};

// One batch for the applicability tests. The shape does not affect them.
const RaggedShape GATE_SHAPE{{4}, {4}, 2, 2, 8, 8};

// Bounds and alignment the direct call uses. The plan must derive the same from the graph.
struct MaskParams
{
    int64_t leftBound = -1;
    int64_t rightBound = -1;
    bool topLeftAlignment = true;
};

enum class Runner
{
    PLAN, // SdpaRaggedFwdPlanBuilder::buildNodePlan + execute
    EXECUTOR, // CpuReferenceGraphExecutor::execute, which must route to the ragged plan
};

struct RunResult
{
    std::vector<float> oPlan;
    std::vector<float> oDirect;
    std::vector<float> lsePlan;
    std::vector<float> lseDirect;
};

flatbuffers::FlatBufferBuilder makeGraph(const RaggedShape& shape,
                                         DataType dataType,
                                         const RaggedSdpaFwdGraphOptions& options = {})
{
    return createRaggedSdpaFwdGraph(Q_UID,
                                    K_UID,
                                    V_UID,
                                    O_UID,
                                    RAGGED_OFFSET_Q_UID,
                                    RAGGED_OFFSET_KV_UID,
                                    shape.batch(),
                                    shape.qDims(),
                                    shape.kDims(),
                                    shape.vDims(),
                                    shape.oDims(),
                                    dataType,
                                    options);
}

flatbuffers::FlatBufferBuilder makeBf16GateGraph(const RaggedSdpaFwdGraphOptions& options = {})
{
    return makeGraph(GATE_SHAPE, DataType::BFLOAT16, options);
}

RaggedSdpaFwdGraphOptions withAttrs(const SdpaAttributesT& attrs)
{
    RaggedSdpaFwdGraphOptions options;
    options.attrs = attrs;
    return options;
}

FloatOperandSpec
    operandSpec(int64_t uid, OperandStorage storage, float value, std::vector<int64_t> dims = {1})
{
    FloatOperandSpec spec;
    spec.uid = uid;
    spec.storage = storage;
    spec.bakedValue = value;
    spec.dims = std::move(dims);
    return spec;
}

// fp8 inputs with bf16 output and Q/K/V descales in one storage mode.
RaggedSdpaFwdGraphOptions fp8Options(OperandStorage storage, const std::vector<int64_t>& dims)
{
    RaggedSdpaFwdGraphOptions options;
    options.oDataType = DataType::BFLOAT16;
    options.descaleQ = operandSpec(DESCALE_Q_UID, storage, 0.5f, dims);
    options.descaleK = operandSpec(DESCALE_K_UID, storage, 0.25f, dims);
    options.descaleV = operandSpec(DESCALE_V_UID, storage, 2.0f, dims);
    return options;
}

// Re-serializes a graph after editing its tensors.
flatbuffers::DetachedBuffer rewriteTensors(const flatbuffers::FlatBufferBuilder& graph,
                                           const std::function<void(TensorAttributesT&)>& edit)
{
    const auto graphT = std::unique_ptr<GraphT>(GetGraph(graph.GetBufferPointer())->UnPack());
    for(const auto& tensor : graphT->tensors)
    {
        edit(*tensor);
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder.Release();
}

// Drops the ragged_offset of the listed tensors, as a dense or partly ragged graph would have.
flatbuffers::DetachedBuffer withoutRaggedOffsets(const flatbuffers::FlatBufferBuilder& graph,
                                                 const std::vector<int64_t>& uids)
{
    return rewriteTensors(graph, [&uids](TensorAttributesT& tensor) {
        if(std::find(uids.begin(), uids.end(), tensor.uid) != uids.end())
        {
            tensor.ragged_offset_tensor_uid = flatbuffers::nullopt;
            tensor.ragged_offset_multiplier = 1;
        }
    });
}

// Adds INT32 [batch, 1, 1, 1] seq_len_q / seq_len_kv tensors and binds the node to them. `type`
// is the data type of the added tensors.
flatbuffers::DetachedBuffer withSeqLens(const flatbuffers::FlatBufferBuilder& graph,
                                        int64_t batch,
                                        bool seqLenQ = true,
                                        bool seqLenKv = true,
                                        DataType type = DataType::INT32)
{
    const auto graphT = std::unique_ptr<GraphT>(GetGraph(graph.GetBufferPointer())->UnPack());
    auto* attrs = graphT->nodes.front()->attributes.AsSdpaAttributes();
    for(const auto& [uid, enabled, slot] :
        {std::tuple{SEQ_LEN_Q_UID, seqLenQ, &attrs->seq_len_q_tensor_uid},
         std::tuple{SEQ_LEN_KV_UID, seqLenKv, &attrs->seq_len_kv_tensor_uid}})
    {
        if(!enabled)
        {
            continue;
        }
        auto tensor = std::make_unique<TensorAttributesT>();
        tensor->uid = uid;
        tensor->name = "seq_len";
        tensor->data_type = type;
        tensor->dims = {batch, 1, 1, 1};
        tensor->strides = {1, 1, 1, 1};
        graphT->tensors.push_back(std::move(tensor));
        *slot = uid;
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(CreateGraph(builder, graphT.get()));
    return builder.Release();
}

bool accepts(const void* graph, size_t size)
{
    const GraphWrapper graphWrapper(graph, size);
    return SdpaRaggedFwdPlanBuilder().isApplicable(graphWrapper.getNode(0),
                                                   graphWrapper.getTensorMap());
}

bool accepts(const flatbuffers::FlatBufferBuilder& graph)
{
    return accepts(graph.GetBufferPointer(), graph.GetSize());
}

bool accepts(const flatbuffers::DetachedBuffer& graph)
{
    return accepts(graph.data(), graph.size());
}

// Deterministic values in [-1, 1). A local LCG keeps the data identical across platforms.
template <typename T>
std::vector<T> makeFilledBuffer(size_t count, uint32_t seed)
{
    std::vector<T> buffer(count);
    uint32_t state = seed;
    for(auto& x : buffer)
    {
        state = state * 1664525U + 1013904223U;
        const float u = static_cast<float>(state >> 8) / static_cast<float>(1U << 24);
        x = static_cast<T>(2.0f * u - 1.0f);
    }
    return buffer;
}

template <typename T>
std::vector<float> toFloat(const std::vector<T>& values)
{
    std::vector<float> out;
    out.reserve(values.size());
    for(const auto& value : values)
    {
        out.push_back(static_cast<float>(value));
    }
    return out;
}

// Host values of a FLOAT operand: bakedValue for a scalar, and distinct per element otherwise so
// a wrong (batch, head) lookup changes the output.
std::vector<float> operandValues(const FloatOperandSpec& spec)
{
    std::vector<float> values(volume(spec.dims));
    for(size_t i = 0; i < values.size(); ++i)
    {
        values[i] = spec.bakedValue + 0.125f * static_cast<float>(i);
    }
    return values;
}

// A baked operand lives in the graph, so it is left out of the variant pack on purpose. The other
// modes get a host pointer, which is what the CPU executor receives for them.
void bindOperand(std::unordered_map<int64_t, void*>& variantPack,
                 const FloatOperandSpec& spec,
                 std::vector<float>& values)
{
    if(spec.storage != OperandStorage::BAKED)
    {
        variantPack.emplace(spec.uid, values.data());
    }
}

// Views a packed buffer as a ragged tensor with element-unit offsets (cum * seq stride).
template <typename T>
ShallowRaggedTensor<T>
    wrapRagged(T* data, const std::vector<int64_t>& dims, const std::vector<int64_t>& cum)
{
    const auto strides = raggedStrides(dims);
    return ShallowRaggedTensor<T>(
        data, dims, strides, SDPA_SEQ_AXIS, makeRaggedOffsetAux(cum, raggedSeqStride(strides)));
}

// Builds the graph, runs it through the plan (or the executor) on host buffers, and runs the
// direct reference on the same inputs. O and LSE start at sentinels on both sides, so pad rows
// and empty batches must stay untouched by both.
template <typename TypeSet>
RunResult runPlanAndDirect(const RaggedShape& shape,
                           DataType inputDataType,
                           const RaggedSdpaFwdGraphOptions& options,
                           const MaskParams& mask = {},
                           Runner runner = Runner::PLAN)
{
    using QType = typename TypeSet::QDataType;
    using KType = typename TypeSet::KDataType;
    using VType = typename TypeSet::VDataType;
    using OType = typename TypeSet::ODataType;

    const auto qDims = shape.qDims();
    const auto kDims = shape.kDims();
    const auto vDims = shape.vDims();
    const auto oDims = shape.oDims();
    const auto lseDims = shape.lseDims();
    const auto cumQ = cumTokens(shape.seqQ);
    const auto cumKv = cumTokens(shape.seqKv);
    const bool hasLse = options.statsUid.has_value();
    const bool packedLse = hasLse && options.statsLayout == RaggedStatsLayout::PACKED;

    const auto graph = makeGraph(shape, inputDataType, options);

    auto q = makeFilledBuffer<QType>(volume(qDims), 11);
    auto k = makeFilledBuffer<KType>(volume(kDims), 22);
    auto v = makeFilledBuffer<VType>(volume(vDims), 33);
    std::vector<OType> oPlan(volume(oDims), static_cast<OType>(O_SENTINEL));
    auto oDirect = oPlan;
    std::vector<float> lsePlan(hasLse ? volume(lseDims) : 0, LSE_SENTINEL);
    auto lseDirect = lsePlan;

    // Offset tables in the graph's units: tokens, or elements (tokens * seq stride).
    const auto graphOffsets
        = [&options](const std::vector<int64_t>& cum, const std::vector<int64_t>& dims) {
              const int64_t unit = options.tokenOffsets ? 1 : raggedSeqStride(raggedStrides(dims));
              std::vector<int32_t> table(cum.size());
              for(size_t i = 0; i < cum.size(); ++i)
              {
                  table[i] = static_cast<int32_t>(cum[i] * unit);
              }
              return table;
          };
    auto offQ = graphOffsets(cumQ, qDims);
    auto offKv = graphOffsets(cumKv, kDims);
    auto offV = graphOffsets(cumKv, vDims);
    auto offO = graphOffsets(cumQ, oDims);
    auto offLse = graphOffsets(cumQ, lseDims);

    std::unordered_map<int64_t, void*> variantPack{
        {Q_UID, q.data()},
        {K_UID, k.data()},
        {V_UID, v.data()},
        {O_UID, oPlan.data()},
        {RAGGED_OFFSET_Q_UID, offQ.data()},
        {RAGGED_OFFSET_KV_UID, offKv.data()},
    };
    if(options.raggedOffsetVUid.has_value())
    {
        variantPack.emplace(options.raggedOffsetVUid.value(), offV.data());
    }
    if(options.raggedOffsetOUid.has_value())
    {
        variantPack.emplace(options.raggedOffsetOUid.value(), offO.data());
    }
    if(hasLse)
    {
        variantPack.emplace(options.statsUid.value(), lsePlan.data());
    }
    if(packedLse)
    {
        variantPack.emplace(options.raggedOffsetStatsUid.value(), offLse.data());
    }

    // An absent scale means 1.0. The direct call gets the value explicitly.
    std::optional<float> expectedScale = 1.0f;
    std::vector<float> scaleValues;
    if(options.scale.has_value())
    {
        scaleValues = operandValues(options.scale.value());
        bindOperand(variantPack, options.scale.value(), scaleValues);
        expectedScale = scaleValues.front();
    }
    else if(options.attrs.attn_scale_value.has_value())
    {
        expectedScale = options.attrs.attn_scale_value;
    }

    const std::array<const std::optional<FloatOperandSpec>*, 3> descaleSpecs
        = {&options.descaleQ, &options.descaleK, &options.descaleV};
    std::array<std::vector<float>, 3> descaleValues;
    std::array<std::optional<ShallowTensor<float>>, 3> descaleViews;
    std::array<TensorBase<float>*, 3> descales = {nullptr, nullptr, nullptr};
    for(size_t i = 0; i < descaleSpecs.size(); ++i)
    {
        const auto& spec = *descaleSpecs[i];
        if(!spec.has_value())
        {
            continue;
        }
        descaleValues[i] = operandValues(spec.value());
        bindOperand(variantPack, spec.value(), descaleValues[i]);
        descales[i] = &descaleViews[i].emplace(
            descaleValues[i].data(), spec->dims, generateStrides(spec->dims));
    }

    if(runner == Runner::PLAN)
    {
        const GraphWrapper graphWrapper(graph.GetBufferPointer(), graph.GetSize());
        const SdpaRaggedFwdPlanBuilder builder;
        EXPECT_TRUE(builder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
        const auto plan = builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));
        plan->execute(variantPack);
    }
    else
    {
        CpuReferenceGraphExecutor executor;
        EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
        executor.execute(graph.GetBufferPointer(), graph.GetSize(), variantPack);
    }

    auto qView = wrapRagged(q.data(), qDims, cumQ);
    auto kView = wrapRagged(k.data(), kDims, cumKv);
    auto vView = wrapRagged(v.data(), vDims, cumKv);
    auto oView = wrapRagged(oDirect.data(), oDims, cumQ);
    std::optional<ShallowRaggedTensor<float>> packedLseView;
    std::optional<ShallowTensor<float>> denseLseView;
    TensorBase<float>* lse = nullptr;
    if(packedLse)
    {
        lse = &packedLseView.emplace(wrapRagged(lseDirect.data(), lseDims, cumQ));
    }
    else if(hasLse)
    {
        lse = &denseLseView.emplace(lseDirect.data(), lseDims, generateStrides(lseDims));
    }
    CpuFpReferenceSdpaRagged::forward<QType, KType, VType, OType, float>(qView,
                                                                         kView,
                                                                         vView,
                                                                         oView,
                                                                         expectedScale,
                                                                         mask.leftBound,
                                                                         mask.rightBound,
                                                                         mask.topLeftAlignment,
                                                                         lse,
                                                                         descales[0],
                                                                         descales[1],
                                                                         descales[2]);

    return {toFloat(oPlan), toFloat(oDirect), std::move(lsePlan), std::move(lseDirect)};
}

// Exact comparison: plan and direct call run the same reference on the same data. bf16 to float
// is exact, so equal floats mean equal bf16 bits.
void expectIdentical(const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     const char* what)
{
    ASSERT_EQ(actual.size(), expected.size()) << what;
    const auto [actualIt, expectedIt]
        = std::mismatch(actual.begin(), actual.end(), expected.begin());
    EXPECT_TRUE(actualIt == actual.end())
        << what << " differs first at element " << (actualIt - actual.begin()) << ": " << *actualIt
        << " vs " << *expectedIt;
}

void expectPlanMatchesDirect(const RunResult& result)
{
    expectIdentical(result.oPlan, result.oDirect, "O");
    expectIdentical(result.lsePlan, result.lseDirect, "LSE");
}

// Bottom-right causal with a baked attn_scale_value. Sq > Skv in batch 0 leaves fully masked
// rows, and Sq < Skv in batch 2 shifts the diagonal.
RaggedSdpaFwdGraphOptions wideCausalOptions()
{
    RaggedSdpaFwdGraphOptions options;
    options.attrs.diagonal_alignment = DiagonalAlignment::BOTTOM_RIGHT;
    options.attrs.left_bound = -1;
    options.attrs.right_bound = 0;
    options.attrs.attn_scale_value = 0.125f;
    return options;
}

constexpr MaskParams BOTTOM_RIGHT_CAUSAL{-1, 0, false};

RaggedSdpaFwdGraphOptions scaleOptions(OperandStorage storage)
{
    RaggedSdpaFwdGraphOptions options;
    options.scale = operandSpec(SCALE_UID, storage, SCALE_VALUE);
    return options;
}

RaggedSdpaFwdGraphOptions lseOptions(RaggedStatsLayout layout, bool tokenOffsets = false)
{
    RaggedSdpaFwdGraphOptions options;
    options.statsUid = STATS_UID;
    options.statsLayout = layout;
    if(layout == RaggedStatsLayout::PACKED)
    {
        options.raggedOffsetStatsUid = RAGGED_OFFSET_STATS_UID;
    }
    options.tokenOffsets = tokenOffsets;
    return options;
}

} // namespace

// Element offsets: V and O need their own tables because D_qk != D_v.
TEST(TestSdpaRaggedFwdPlan, ExecuteBottomRightCausalGqaWithElementOffsetsMatchesDirectCall)
{
    auto options = wideCausalOptions();
    options.raggedOffsetVUid = RAGGED_OFFSET_V_UID;
    options.raggedOffsetOUid = RAGGED_OFFSET_O_UID;
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        WIDE_SHAPE, DataType::BFLOAT16, options, BOTTOM_RIGHT_CAUSAL));
}

// AITER's form: Q/O share one token table and K/V share another. Each tensor's
// ragged_offset_multiplier (its seq stride) recovers element offsets.
TEST(TestSdpaRaggedFwdPlan, ExecuteBottomRightCausalGqaWithTokenOffsetsMatchesDirectCall)
{
    auto options = wideCausalOptions();
    options.tokenOffsets = true;
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        WIDE_SHAPE, DataType::BFLOAT16, options, BOTTOM_RIGHT_CAUSAL));
}

// Sliding window: left_bound = 1 masks keys that plain causal keeps (batch 0, sq = 2), so a plan
// that drops the left bound differs.
TEST(TestSdpaRaggedFwdPlan, ExecuteBottomRightSlidingWindowMatchesDirectCall)
{
    RaggedSdpaFwdGraphOptions options;
    options.attrs.diagonal_alignment = DiagonalAlignment::BOTTOM_RIGHT;
    options.attrs.left_bound = 1;
    options.attrs.right_bound = 0;
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, options, MaskParams{1, 0, false}));
}

// The deprecated causal_mask flag resolves to top-left causal (left = -1, right = 0).
TEST(TestSdpaRaggedFwdPlan, ExecuteDeprecatedCausalFlagMatchesDirectCall)
{
    SdpaAttributesT attrs;
    attrs.causal_mask = true;
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, withAttrs(attrs), MaskParams{-1, 0, true}));
}

// Dense [B, H, Sq_max, 1] LSE: batch b starts at b * H * Sq_max, not at its first packed token.
TEST(TestSdpaRaggedFwdPlan, ExecuteDenseLseMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, lseOptions(RaggedStatsLayout::DENSE)));
}

TEST(TestSdpaRaggedFwdPlan, ExecutePackedLseMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, lseOptions(RaggedStatsLayout::PACKED)));
}

// Every batch owns a block of 4 tokens, but seq_len_q = {2, 3} and seq_len_kv = {3, 2} bound the
// lengths. The plan binds both tensors from the variant pack (Q, O and the ragged LSE take
// seq_len_q; K and V take seq_len_kv), so it matches a direct call with those lengths, writes only
// the live rows, and differs from the run without seq_len.
TEST(TestSdpaRaggedFwdPlan, ExecuteBindsSeqLenFromTheVariantPack)
{
    const RaggedShape shape{{4, 4}, {4, 4}, 2, 2, 8, 8};
    const auto qDims = shape.qDims();
    const auto lseDims = shape.lseDims();
    const int64_t tokenWidth = raggedSeqStride(raggedStrides(qDims)); // H * D = 16
    const auto graph = withSeqLens(
        makeGraph(shape, DataType::FLOAT, lseOptions(RaggedStatsLayout::PACKED)), shape.batch());

    auto q = makeFilledBuffer<float>(volume(qDims), 11);
    auto k = makeFilledBuffer<float>(volume(shape.kDims()), 22);
    auto v = makeFilledBuffer<float>(volume(shape.vDims()), 33);
    std::vector<float> o(volume(shape.oDims()), O_SENTINEL);
    std::vector<float> lse(volume(lseDims), LSE_SENTINEL);
    std::vector<int32_t> offsets
        = {0, static_cast<int32_t>(4 * tokenWidth), static_cast<int32_t>(8 * tokenWidth)};
    std::vector<int32_t> lseOffsets = {0, 4 * 2, 8 * 2};
    std::vector<int32_t> seqLenQ = {2, 3};
    std::vector<int32_t> seqLenKv = {3, 2};

    const std::unordered_map<int64_t, void*> variantPack{
        {Q_UID, q.data()},
        {K_UID, k.data()},
        {V_UID, v.data()},
        {O_UID, o.data()},
        {STATS_UID, lse.data()},
        {RAGGED_OFFSET_Q_UID, offsets.data()},
        {RAGGED_OFFSET_KV_UID, offsets.data()},
        {RAGGED_OFFSET_STATS_UID, lseOffsets.data()},
        {SEQ_LEN_Q_UID, seqLenQ.data()},
        {SEQ_LEN_KV_UID, seqLenKv.data()}};
    const GraphWrapper graphWrapper(graph.data(), graph.size());
    // The plan itself runs any dtype; only the native builder's data-type rule is bf16/fp8, so
    // build the FLOAT plan directly and keep the shared structural gate as the precondition.
    const SdpaRaggedFwdPlanBuilder builder;
    const auto* sdpaAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    ASSERT_TRUE(isSupportedRaggedSdpaFwdNode(*sdpaAttributes, graphWrapper.getTensorMap()));
    builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0))->execute(variantPack);

    const auto view = [](float* data,
                         const std::vector<int64_t>& dims,
                         const std::vector<int32_t>& offsetTable,
                         const std::vector<int32_t>& lengths) -> ShallowRaggedTensor<float> {
        return {data,
                dims,
                raggedStrides(dims),
                SDPA_SEQ_AXIS,
                ragged_layout_test::makeInt32Aux(offsetTable),
                std::nullopt,
                1,
                ragged_layout_test::makeInt32Aux(lengths)};
    };
    std::vector<float> oDirect(o.size(), O_SENTINEL);
    std::vector<float> lseDirect(lse.size(), LSE_SENTINEL);
    auto qView = view(q.data(), qDims, offsets, seqLenQ);
    auto kView = view(k.data(), shape.kDims(), offsets, seqLenKv);
    auto vView = view(v.data(), shape.vDims(), offsets, seqLenKv);
    auto oView = view(oDirect.data(), shape.oDims(), offsets, seqLenQ);
    auto lseView = view(lseDirect.data(), lseDims, lseOffsets, seqLenQ);
    CpuFpReferenceSdpaRagged::forward<float, float, float, float, float>(
        qView, kView, vView, oView, 1.0F, -1, -1, true, &lseView);

    expectIdentical(o, oDirect, "O");
    expectIdentical(lse, lseDirect, "LSE");
    EXPECT_EQ(std::count_if(o.begin(), o.end(), [](float x) { return x != O_SENTINEL; }),
              (2 + 3) * tokenWidth)
        << "only the live rows of each block are written";
    EXPECT_EQ(std::count_if(lse.begin(), lse.end(), [](float x) { return x != LSE_SENTINEL; }),
              (2 + 3) * 2);
}

// The ragged LSE's token table is scaled by its own multiplier (H).
TEST(TestSdpaRaggedFwdPlan, ExecutePackedLseWithTokenOffsetsMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE,
        DataType::BFLOAT16,
        lseOptions(RaggedStatsLayout::PACKED, /*tokenOffsets=*/true)));
}

TEST(TestSdpaRaggedFwdPlan, ExecuteWithoutScaleMatchesDirectCallWithUnitScale)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(SMALL_SHAPE, DataType::BFLOAT16, {}));
}

TEST(TestSdpaRaggedFwdPlan, ExecuteBakedScaleTensorMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, scaleOptions(OperandStorage::BAKED)));
}

TEST(TestSdpaRaggedFwdPlan, ExecuteRuntimePassByValueScaleMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, scaleOptions(OperandStorage::RUNTIME_PASS_BY_VALUE)));
}

// An ordinary FLOAT [1] scale tensor: its variant-pack slot is a host buffer on the CPU.
TEST(TestSdpaRaggedFwdPlan, ExecuteOrdinaryScaleTensorMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(
        SMALL_SHAPE, DataType::BFLOAT16, scaleOptions(OperandStorage::TENSOR)));
}

TEST(TestSdpaRaggedFwdPlan, ExecuteFp8BakedDescalesMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Fp8TypeSet>(
        SMALL_SHAPE, DataType::FP8_E4M3, fp8Options(OperandStorage::BAKED, {1})));
}

TEST(TestSdpaRaggedFwdPlan, ExecuteFp8RuntimePassByValueDescalesMatchesDirectCall)
{
    expectPlanMatchesDirect(runPlanAndDirect<Fp8TypeSet>(
        SMALL_SHAPE, DataType::FP8_E4M3, fp8Options(OperandStorage::RUNTIME_PASS_BY_VALUE, {1})));
}

// Ordinary per-KV-head [B, H_kv, 1, 1] descales with a distinct value per (batch, head).
TEST(TestSdpaRaggedFwdPlan, ExecuteFp8PerKvHeadDescalesMatchesDirectCall)
{
    const std::vector<int64_t> perKvHead = {SMALL_SHAPE.batch(), SMALL_SHAPE.numHeadsKv, 1, 1};
    expectPlanMatchesDirect(runPlanAndDirect<Fp8TypeSet>(
        SMALL_SHAPE, DataType::FP8_E4M3, fp8Options(OperandStorage::TENSOR, perKvHead)));
}

// The executor must route a fully ragged node to the ragged plan, not the dense one.
TEST(TestSdpaRaggedFwdPlan, ExecutorRunsFullyRaggedGraph)
{
    expectPlanMatchesDirect(runPlanAndDirect<Bf16TypeSet>(SMALL_SHAPE,
                                                          DataType::BFLOAT16,
                                                          lseOptions(RaggedStatsLayout::PACKED),
                                                          MaskParams{},
                                                          Runner::EXECUTOR));
}

// fp8 E4M3 inputs with bf16 output are the other registered ragged tuple. The baked descales
// are absent from the variant pack, so the executor path must resolve them from the graph.
TEST(TestSdpaRaggedFwdPlan, ExecutorRunsFp8RaggedGraph)
{
    expectPlanMatchesDirect(runPlanAndDirect<Fp8TypeSet>(SMALL_SHAPE,
                                                         DataType::FP8_E4M3,
                                                         fp8Options(OperandStorage::BAKED, {1}),
                                                         MaskParams{},
                                                         Runner::EXECUTOR));
}

// Only Q is ragged. The node must be declined, never run as dense SDPA.
TEST(TestSdpaRaggedFwdPlan, ExecutorDeclinesPartlyRaggedGraph)
{
    const auto raggedGraph = makeBf16GateGraph();
    CpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(raggedGraph.GetBufferPointer(), raggedGraph.GetSize()));

    auto partlyRagged = withoutRaggedOffsets(raggedGraph, {K_UID, V_UID, O_UID});
    EXPECT_FALSE(executor.isApplicable(partlyRagged.data(), partlyRagged.size()));

    const std::unordered_map<int64_t, void*> emptyVariantPack;
    EXPECT_THROW(executor.execute(partlyRagged.data(), partlyRagged.size(), emptyVariantPack),
                 CpuReferenceNotApplicableError);
}

// The native ragged plan registers bf16 and fp8 only, matching the GPU ragged plan; other dtypes
// run through the dense rewrite (RaggedSdpaDensify.hpp), which the dense plans cover.
TEST(TestSdpaRaggedFwdPlan, ExecutorRunsUnregisteredRaggedDtypeThroughDenseRewrite)
{
    const auto graph = makeGraph(GATE_SHAPE, DataType::FLOAT);
    const GraphWrapper graphWrapper(graph.GetBufferPointer(), graph.GetSize());
    const auto* sdpaAttributes = graphWrapper.getNode(0).attributes_as_SdpaAttributes();
    ASSERT_TRUE(isSupportedRaggedSdpaFwdNode(*sdpaAttributes, graphWrapper.getTensorMap()));
    EXPECT_FALSE(accepts(graph)) << "the native ragged builder takes bf16 and fp8 only";

    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsApplicableForBf16RaggedGraph)
{
    EXPECT_TRUE(accepts(makeBf16GateGraph()));
}

TEST(TestSdpaRaggedFwdPlanBuilder, DenseBuilderDeclinesRaggedGraph)
{
    const auto graph = makeBf16GateGraph();
    const GraphWrapper graphWrapper(graph.GetBufferPointer(), graph.GetSize());
    EXPECT_FALSE(
        SdpaFwdPlanBuilder().isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForDenseGraph)
{
    const auto dense = withoutRaggedOffsets(makeBf16GateGraph(), {Q_UID, K_UID, V_UID, O_UID});
    EXPECT_FALSE(accepts(dense));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForPartlyRaggedGraph)
{
    const auto partlyRagged = withoutRaggedOffsets(makeBf16GateGraph(), {K_UID, V_UID, O_UID});
    EXPECT_FALSE(accepts(partlyRagged));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForOtherDtypeBuilder)
{
    EXPECT_FALSE(accepts(makeGraph(GATE_SHAPE, DataType::HALF)));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForUnsupportedAttributes)
{
    using Edit = void (*)(SdpaAttributesT&);
    const std::vector<std::pair<const char*, Edit>> cases = {
        // One seq_len alone, a missing tensor and padding_mask without the pair are declined.
        {"seq_len_q", [](SdpaAttributesT& a) { a.seq_len_q_tensor_uid = UNUSED_UID; }},
        {"seq_len_kv", [](SdpaAttributesT& a) { a.seq_len_kv_tensor_uid = UNUSED_UID; }},
        {"alibi_mask", [](SdpaAttributesT& a) { a.alibi_mask = true; }},
        {"padding_mask", [](SdpaAttributesT& a) { a.padding_mask = true; }},
        {"attn_mask", [](SdpaAttributesT& a) { a.attn_mask_tensor_uid = UNUSED_UID; }},
        {"dropout_probability", [](SdpaAttributesT& a) { a.dropout_probability = 0.1f; }},
        {"seed", [](SdpaAttributesT& a) { a.seed_tensor_uid = UNUSED_UID; }},
        {"offset", [](SdpaAttributesT& a) { a.offset_tensor_uid = UNUSED_UID; }},
        {"dropout_mask", [](SdpaAttributesT& a) { a.dropout_mask_tensor_uid = UNUSED_UID; }},
        {"dropout_scale", [](SdpaAttributesT& a) { a.dropout_scale_tensor_uid = UNUSED_UID; }},
        {"rng_dump", [](SdpaAttributesT& a) { a.rng_dump_tensor_uid = UNUSED_UID; }},
        {"page_table_k", [](SdpaAttributesT& a) { a.page_table_k_tensor_uid = UNUSED_UID; }},
        {"page_table_v", [](SdpaAttributesT& a) { a.page_table_v_tensor_uid = UNUSED_UID; }},
        {"block_mask", [](SdpaAttributesT& a) { a.block_mask_tensor_uid = UNUSED_UID; }},
        {"sink_token", [](SdpaAttributesT& a) { a.sink_token_tensor_uid = UNUSED_UID; }},
        {"descale_s", [](SdpaAttributesT& a) { a.descale_s_tensor_uid = UNUSED_UID; }},
        {"scale_s", [](SdpaAttributesT& a) { a.scale_s_tensor_uid = UNUSED_UID; }},
        {"scale_o", [](SdpaAttributesT& a) { a.scale_o_tensor_uid = UNUSED_UID; }},
        {"amax_s", [](SdpaAttributesT& a) { a.amax_s_tensor_uid = UNUSED_UID; }},
        {"amax_o", [](SdpaAttributesT& a) { a.amax_o_tensor_uid = UNUSED_UID; }},
        {"max", [](SdpaAttributesT& a) { a.max_tensor_uid = UNUSED_UID; }},
        {"sum_exp", [](SdpaAttributesT& a) { a.sum_exp_tensor_uid = UNUSED_UID; }},
    };
    for(const auto& [name, edit] : cases)
    {
        SdpaAttributesT attrs;
        edit(attrs);
        EXPECT_FALSE(accepts(makeBf16GateGraph(withAttrs(attrs)))) << name;
    }
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForNonInt32Offset)
{
    const auto graph = rewriteTensors(makeBf16GateGraph(), [](TensorAttributesT& tensor) {
        if(tensor.uid == RAGGED_OFFSET_KV_UID)
        {
            tensor.data_type = DataType::INT64;
        }
    });
    EXPECT_FALSE(accepts(graph));
}

// RFC-0014 requires ragged_offset_multiplier >= 1.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForZeroOffsetMultiplier)
{
    const auto graph = rewriteTensors(makeBf16GateGraph(), [](TensorAttributesT& tensor) {
        if(tensor.uid == K_UID)
        {
            tensor.ragged_offset_multiplier = 0;
        }
    });
    EXPECT_FALSE(accepts(graph));
}

// Contiguous [B, H, S, D] strides are the head-major layout (L6): a ragged tensor can address it.
TEST(TestSdpaRaggedFwdPlanBuilder, IsApplicableForHeadMajorLayout)
{
    const auto graph = rewriteTensors(makeBf16GateGraph(), [](TensorAttributesT& tensor) {
        if(tensor.uid == Q_UID)
        {
            tensor.strides = generateStrides(tensor.dims);
        }
    });
    EXPECT_TRUE(accepts(graph));
}

// A head stride below one head's feature span makes the heads alias each other's features.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForAliasingStrides)
{
    for(const auto uid : {Q_UID, K_UID, V_UID, O_UID})
    {
        const auto aliasingHeads
            = rewriteTensors(makeBf16GateGraph(), [uid](TensorAttributesT& tensor) {
                  if(tensor.uid == uid)
                  {
                      tensor.strides
                          = {64, 4, 16, 1}; // [B, H, S, D] = [1, 2, 4, 8]: H stride 4 < 8
                  }
              });
        EXPECT_FALSE(accepts(aliasingHeads)) << "aliasing heads on uid " << uid;

        const auto negativeStride
            = rewriteTensors(makeBf16GateGraph(), [uid](TensorAttributesT& tensor) {
                  if(tensor.uid == uid)
                  {
                      tensor.strides = {64, 8, -16, 1};
                  }
              });
        EXPECT_FALSE(accepts(negativeStride)) << "negative stride on uid " << uid;
    }
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForNonScalarHostDescale)
{
    for(const auto storage : {OperandStorage::BAKED, OperandStorage::RUNTIME_PASS_BY_VALUE})
    {
        auto options = fp8Options(OperandStorage::TENSOR, {1});
        options.descaleQ = operandSpec(DESCALE_Q_UID, storage, 0.5f, {2});
        EXPECT_FALSE(accepts(makeGraph(GATE_SHAPE, DataType::FP8_E4M3, options)))
            << "storage " << static_cast<int>(storage);
    }
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForNonFloatStats)
{
    const auto graph = rewriteTensors(makeBf16GateGraph(lseOptions(RaggedStatsLayout::DENSE)),
                                      [](TensorAttributesT& tensor) {
                                          if(tensor.uid == STATS_UID)
                                          {
                                              tensor.data_type = DataType::HALF;
                                          }
                                      });
    EXPECT_FALSE(accepts(graph));
}

// A ragged LSE needs the same INT32 aux and ragged_offset_multiplier >= 1 as the primaries.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForMalformedPackedStats)
{
    const auto packed = makeBf16GateGraph(lseOptions(RaggedStatsLayout::PACKED));
    ASSERT_TRUE(accepts(packed));

    EXPECT_FALSE(accepts(rewriteTensors(packed, [](TensorAttributesT& tensor) {
        if(tensor.uid == RAGGED_OFFSET_STATS_UID)
        {
            tensor.data_type = DataType::INT64;
        }
    })));
    EXPECT_FALSE(accepts(rewriteTensors(packed, [](TensorAttributesT& tensor) {
        if(tensor.uid == STATS_UID)
        {
            tensor.ragged_offset_multiplier = 0;
        }
    })));
}

// The plan reads descales as float, so a non-FLOAT descale tensor is declined.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForNonFloatDescale)
{
    const auto graph
        = makeGraph(GATE_SHAPE, DataType::FP8_E4M3, fp8Options(OperandStorage::TENSOR, {1}));
    ASSERT_TRUE(accepts(graph));

    EXPECT_FALSE(accepts(rewriteTensors(graph, [](TensorAttributesT& tensor) {
        if(tensor.uid == DESCALE_K_UID)
        {
            tensor.data_type = DataType::HALF;
        }
    })));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForTwoElementScale)
{
    RaggedSdpaFwdGraphOptions options;
    options.scale = operandSpec(SCALE_UID, OperandStorage::TENSOR, SCALE_VALUE, {2});
    EXPECT_FALSE(accepts(makeBf16GateGraph(options)));
}

// A non-finite baked attn_scale_value turns every output into NaN, so it is declined.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForNonFiniteBakedScale)
{
    for(const float value :
        {0.5F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        SdpaAttributesT attrs;
        attrs.attn_scale_value = value;
        EXPECT_EQ(accepts(makeBf16GateGraph(withAttrs(attrs))), std::isfinite(value))
            << "attn_scale_value " << value;
    }
}

// An ordinary scale tensor is read back as one float, so it must be FLOAT.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableForNonFloatOrdinaryScale)
{
    const auto graph = rewriteTensors(makeBf16GateGraph(scaleOptions(OperandStorage::TENSOR)),
                                      [](TensorAttributesT& tensor) {
                                          if(tensor.uid == SCALE_UID)
                                          {
                                              tensor.data_type = DataType::HALF;
                                          }
                                      });
    EXPECT_FALSE(accepts(graph));
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsApplicableForEveryScaleStorage)
{
    for(const auto storage :
        {OperandStorage::TENSOR, OperandStorage::BAKED, OperandStorage::RUNTIME_PASS_BY_VALUE})
    {
        EXPECT_TRUE(accepts(makeBf16GateGraph(scaleOptions(storage))))
            << "storage " << static_cast<int>(storage);
    }
}

TEST(TestSdpaRaggedFwdPlanBuilder, IsApplicableForDenseAndPackedStats)
{
    EXPECT_TRUE(accepts(makeBf16GateGraph(lseOptions(RaggedStatsLayout::DENSE))));
    EXPECT_TRUE(accepts(makeBf16GateGraph(lseOptions(RaggedStatsLayout::PACKED))));
}

TEST(TestSdpaRaggedFwdPlanBuilder, BuildNodePlanRejectsBoundBelowMinusOne)
{
    SdpaAttributesT attrs;
    attrs.left_bound = -2;
    const auto graph = makeBf16GateGraph(withAttrs(attrs));
    const GraphWrapper graphWrapper(graph.GetBufferPointer(), graph.GetSize());
    const SdpaRaggedFwdPlanBuilder builder;
    EXPECT_THROW(builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0)),
                 std::invalid_argument);
}

TEST(TestSdpaRaggedFwdPlanBuilder, BuildNodePlanRejectsBothCausalFlags)
{
    SdpaAttributesT attrs;
    attrs.causal_mask = true;
    attrs.causal_mask_bottom_right = true;
    const auto graph = makeBf16GateGraph(withAttrs(attrs));
    const GraphWrapper graphWrapper(graph.GetBufferPointer(), graph.GetSize());
    const SdpaRaggedFwdPlanBuilder builder;
    EXPECT_THROW(builder.buildNodePlan(graphWrapper, graphWrapper.getNode(0)),
                 std::invalid_argument);
}

// A ragged LSE with contiguous [B, H, Sq, 1] strides is the [H, T] layout (L7a): applicable. A
// zero sequence stride would put every token of a head on one element, so it is not.
TEST(TestSdpaRaggedFwdPlanBuilder, PackedStatsLayouts)
{
    const auto packed = makeBf16GateGraph(lseOptions(RaggedStatsLayout::PACKED));
    ASSERT_TRUE(accepts(packed));

    EXPECT_TRUE(accepts(rewriteTensors(packed, [](TensorAttributesT& tensor) {
        if(tensor.uid == STATS_UID)
        {
            tensor.strides = generateStrides(tensor.dims);
        }
    })));
    EXPECT_FALSE(accepts(rewriteTensors(packed, [](TensorAttributesT& tensor) {
        if(tensor.uid == STATS_UID)
        {
            tensor.strides = {8, 4, 0, 1};
        }
    })));
}

// seq_len_q and seq_len_kv together (INT32, one value per batch) are accepted, with or without
// padding_mask; one alone, a wrong data type, or padding_mask without them is declined.
TEST(TestSdpaRaggedFwdPlanBuilder, SeqLenPairIsAccepted)
{
    const auto graph = makeBf16GateGraph();
    EXPECT_TRUE(accepts(withSeqLens(graph, 1)));

    SdpaAttributesT padded;
    padded.padding_mask = true;
    EXPECT_TRUE(accepts(withSeqLens(makeBf16GateGraph(withAttrs(padded)), 1)));

    EXPECT_FALSE(accepts(withSeqLens(graph, 1, true, false)));
    EXPECT_FALSE(accepts(withSeqLens(graph, 1, false, true)));
    EXPECT_FALSE(accepts(withSeqLens(graph, 1, true, true, DataType::INT64)));
    EXPECT_FALSE(accepts(makeBf16GateGraph(withAttrs(padded))));
}

// cu_seq_len_q/kv (and mixed per-side forms) require padding_mask == true and both sides having
// a length tensor; ragged + cu_seq_len executes bit-for-bit identically to per-sequence seq_len_*.
TEST(TestSdpaRaggedFwdPlanBuilder, CuSeqLenIsAcceptedAndExecutesIdenticalToSeqLen)
{
    constexpr int64_t CU_Q_UID = 70;
    constexpr int64_t CU_KV_UID = 71;
    const auto withCu = [&](bool paddingMask, bool cuQ, bool cuKv, bool seqQ, bool seqKv) {
        auto graph = (seqQ || seqKv) ? withSeqLens(makeBf16GateGraph(), 1, seqQ, seqKv)
                                     : makeBf16GateGraph().Release();
        auto graphT = UnPackGraph(graph.data());
        auto* attrs = graphT->nodes.front()->attributes.AsSdpaAttributes();
        attrs->padding_mask = paddingMask;
        const auto addCu = [&](int64_t uid) {
            auto t = std::make_unique<TensorAttributesT>();
            t->uid = uid;
            t->data_type = DataType::INT32;
            t->dims = {2, 1, 1, 1};
            t->strides = {1, 1, 1, 1};
            graphT->tensors.push_back(std::move(t));
        };
        if(cuQ)
        {
            addCu(CU_Q_UID);
            attrs->cu_seq_len_q_tensor_uid = CU_Q_UID;
        }
        if(cuKv)
        {
            addCu(CU_KV_UID);
            attrs->cu_seq_len_kv_tensor_uid = CU_KV_UID;
        }
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        return fbb.Release();
    };

    EXPECT_TRUE(accepts(withCu(true, true, true, false, false)));
    EXPECT_TRUE(accepts(withCu(true, true, false, false, true)));
    EXPECT_TRUE(accepts(withCu(true, false, true, true, false)));
    EXPECT_FALSE(accepts(withCu(false, true, true, false, false)));
    EXPECT_FALSE(accepts(withCu(true, true, false, false, false)));
    EXPECT_FALSE(accepts(withCu(true, false, true, false, false)));
    EXPECT_FALSE(accepts(withCu(true, true, false, true, true)));

    // Execution parity (B=2, BF16) against per-sequence seq_len_q/kv.
    using hipdnn_data_sdk::types::bfloat16;
    const std::vector<int64_t> qDims = {2, 2, 4, 8};
    const std::vector<int64_t> kvDims = {2, 2, 5, 8};
    RaggedSdpaFwdGraphOptions opts;
    opts.statsUid = STATS_UID;
    opts.statsLayout = RaggedStatsLayout::PACKED;
    opts.raggedOffsetStatsUid = RAGGED_OFFSET_STATS_UID;
    const auto baseBuf = createRaggedSdpaFwdGraph(Q_UID,
                                                  K_UID,
                                                  V_UID,
                                                  O_UID,
                                                  RAGGED_OFFSET_Q_UID,
                                                  RAGGED_OFFSET_KV_UID,
                                                  2,
                                                  qDims,
                                                  kvDims,
                                                  kvDims,
                                                  qDims,
                                                  DataType::BFLOAT16,
                                                  opts);

    const int64_t qSeqStride = int64_t{2} * int64_t{8};
    const int64_t kvSeqStride = int64_t{2} * int64_t{8};
    hipdnn_data_sdk::utilities::Tensor<int32_t> offQ({3, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> offKv({3, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> offLse({3, 1, 1, 1});
    offQ.setHostValue(0, 0, 0, 0, 0);
    offQ.setHostValue(4 * qSeqStride, 1, 0, 0, 0);
    offQ.setHostValue(8 * qSeqStride, 2, 0, 0, 0);
    offKv.setHostValue(0, 0, 0, 0, 0);
    offKv.setHostValue(5 * kvSeqStride, 1, 0, 0, 0);
    offKv.setHostValue(10 * kvSeqStride, 2, 0, 0, 0);
    offLse.setHostValue(0, 0, 0, 0, 0);
    offLse.setHostValue(4 * 2, 1, 0, 0, 0);
    offLse.setHostValue(8 * 2, 2, 0, 0, 0);

    hipdnn_data_sdk::utilities::Tensor<int32_t> seqQ({2, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> seqKv({2, 1, 1, 1});
    seqQ.setHostValue(3, 0, 0, 0, 0);
    seqQ.setHostValue(1, 1, 0, 0, 0);
    seqKv.setHostValue(4, 0, 0, 0, 0);
    seqKv.setHostValue(2, 1, 0, 0, 0);

    hipdnn_data_sdk::utilities::Tensor<int32_t> cuQ({3, 1, 1, 1});
    hipdnn_data_sdk::utilities::Tensor<int32_t> cuKv({3, 1, 1, 1});
    cuQ.setHostValue(0, 0, 0, 0, 0);
    cuQ.setHostValue(3, 1, 0, 0, 0);
    cuQ.setHostValue(4, 2, 0, 0, 0);
    cuKv.setHostValue(0, 0, 0, 0, 0);
    cuKv.setHostValue(4, 1, 0, 0, 0);
    cuKv.setHostValue(6, 2, 0, 0, 0);

    std::vector<bfloat16> qData(static_cast<size_t>(8 * qSeqStride));
    std::vector<bfloat16> kData(static_cast<size_t>(10 * kvSeqStride));
    std::vector<bfloat16> vData(static_cast<size_t>(10 * kvSeqStride));
    for(size_t i = 0; i < qData.size(); ++i)
    {
        qData[i] = static_cast<bfloat16>(0.1F * static_cast<float>(static_cast<int>(i % 7) - 3));
    }
    for(size_t i = 0; i < kData.size(); ++i)
    {
        kData[i] = static_cast<bfloat16>(0.1F * static_cast<float>(static_cast<int>(i % 5) - 2));
        vData[i] = static_cast<bfloat16>(0.1F * static_cast<float>(static_cast<int>(i % 11) - 5));
    }

    const auto runCase = [&](bool useCuQ, bool useCuKv) {
        auto graphT = UnPackGraph(baseBuf.GetBufferPointer());
        auto* attrs = graphT->nodes.front()->attributes.AsSdpaAttributes();
        attrs->padding_mask = true;
        const auto addLen = [&](int64_t uid, int64_t bDim) {
            auto t = std::make_unique<TensorAttributesT>();
            t->uid = uid;
            t->data_type = DataType::INT32;
            t->dims = {bDim, 1, 1, 1};
            t->strides = {1, 1, 1, 1};
            graphT->tensors.push_back(std::move(t));
        };
        if(useCuQ)
        {
            addLen(CU_Q_UID, 3);
            attrs->cu_seq_len_q_tensor_uid = CU_Q_UID;
        }
        else
        {
            addLen(SEQ_LEN_Q_UID, 2);
            attrs->seq_len_q_tensor_uid = SEQ_LEN_Q_UID;
        }
        if(useCuKv)
        {
            addLen(CU_KV_UID, 3);
            attrs->cu_seq_len_kv_tensor_uid = CU_KV_UID;
        }
        else
        {
            addLen(SEQ_LEN_KV_UID, 2);
            attrs->seq_len_kv_tensor_uid = SEQ_LEN_KV_UID;
        }
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, graphT.get()));
        const auto buf = fbb.Release();
        const GraphWrapper wrapper(buf.data(), buf.size());
        const SdpaRaggedFwdPlanBuilder builder;
        EXPECT_TRUE(builder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap()));
        auto plan = builder.buildNodePlan(wrapper, wrapper.getNode(0));

        std::vector<bfloat16> oData(qData.size(), static_cast<bfloat16>(0.0F));
        std::vector<float> lseData(16, 0.0F);
        const std::unordered_map<int64_t, void*> pack = {
            {Q_UID, qData.data()},
            {K_UID, kData.data()},
            {V_UID, vData.data()},
            {O_UID, oData.data()},
            {STATS_UID, lseData.data()},
            {RAGGED_OFFSET_Q_UID, offQ.memory().hostData()},
            {RAGGED_OFFSET_KV_UID, offKv.memory().hostData()},
            {RAGGED_OFFSET_STATS_UID, offLse.memory().hostData()},
            {useCuQ ? CU_Q_UID : SEQ_LEN_Q_UID,
             useCuQ ? cuQ.memory().hostData() : seqQ.memory().hostData()},
            {useCuKv ? CU_KV_UID : SEQ_LEN_KV_UID,
             useCuKv ? cuKv.memory().hostData() : seqKv.memory().hostData()},
        };
        plan->execute(pack);
        return std::make_pair(oData, lseData);
    };

    const auto refOut = runCase(false, false);
    for(const auto [cuQFlag, cuKvFlag] :
        {std::pair{true, true}, std::pair{true, false}, std::pair{false, true}})
    {
        const auto got = runCase(cuQFlag, cuKvFlag);
        EXPECT_EQ(got.first, refOut.first) << "cuQ=" << cuQFlag << " cuKv=" << cuKvFlag;
        EXPECT_EQ(got.second, refOut.second) << "cuQ=" << cuQFlag << " cuKv=" << cuKvFlag;
    }
}

// The native plan still declines ragged Max and Sum_exp even with seq_len: the executor serves
// them through the dense rewrite.
TEST(TestSdpaRaggedFwdPlanBuilder, MaxAndSumExpStayDeclinedWithSeqLen)
{
    for(const auto edit : {+[](SdpaAttributesT& a) { a.max_tensor_uid = UNUSED_UID; },
                           +[](SdpaAttributesT& a) { a.sum_exp_tensor_uid = UNUSED_UID; }})
    {
        SdpaAttributesT attrs;
        edit(attrs);
        EXPECT_FALSE(accepts(withSeqLens(makeBf16GateGraph(withAttrs(attrs)), 1)));
    }
}

// The gate never throws on a malformed graph: every tensor it looks up, when missing from the
// map, makes the node not applicable.
TEST(TestSdpaRaggedFwdPlanBuilder, IsNotApplicableWhenALookedUpTensorIsMissingFromTensorMap)
{
    auto options = fp8Options(OperandStorage::TENSOR, {1});
    options.scale = operandSpec(SCALE_UID, OperandStorage::TENSOR, SCALE_VALUE);
    options.statsUid = STATS_UID;
    options.statsLayout = RaggedStatsLayout::PACKED;
    options.raggedOffsetStatsUid = RAGGED_OFFSET_STATS_UID;
    const auto graph = makeGraph(GATE_SHAPE, DataType::FP8_E4M3, options);
    const GraphWrapper graphWrapper(graph.GetBufferPointer(), graph.GetSize());
    const SdpaRaggedFwdPlanBuilder builder;
    ASSERT_TRUE(builder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    for(const auto uid :
        {K_UID, RAGGED_OFFSET_Q_UID, SCALE_UID, DESCALE_Q_UID, STATS_UID, RAGGED_OFFSET_STATS_UID})
    {
        auto tensorMap = graphWrapper.getTensorMap();
        tensorMap.erase(uid);
        EXPECT_FALSE(builder.isApplicable(graphWrapper.getNode(0), tensorMap)) << "uid " << uid;
    }
}
