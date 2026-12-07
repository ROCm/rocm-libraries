// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpaRagged.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/TensorDiff.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

#include "../utils/Helpers.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_data_sdk;

namespace
{

template <typename InputType>
const char* dtypeTag()
{
    if constexpr(std::is_same_v<InputType, float>)
    {
        return "fp32";
    }
    else if constexpr(std::is_same_v<InputType, half>)
    {
        return "fp16";
    }
    else
    {
        return "bf16";
    }
}

std::string formatScale(float scale)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << scale;
    return oss.str();
}

template <typename InputType>
float sdpaBwdTolerance()
{
    if constexpr(std::is_same_v<InputType, float>)
    {
        return 2e-4f;
    }
    else if constexpr(std::is_same_v<InputType, half>)
    {
        return 1e-2f;
    }
    else
    {
        return 2e-2f;
    }
}

// Build cumulative token offsets with `gapTokens` unused padding rows inserted between
// consecutive batches (and no trailing gap after the last batch).
std::vector<int32_t> computeGappedOffsets(const std::vector<int32_t>& seqLens, int32_t gapTokens)
{
    std::vector<int32_t> offsets;
    offsets.reserve(seqLens.size() + 1);
    offsets.push_back(0);
    for(size_t i = 0; i < seqLens.size(); ++i)
    {
        const int32_t nextOffset
            = offsets.back() + seqLens[i] + (i + 1 < seqLens.size() ? gapTokens : 0);
        offsets.push_back(nextOffset);
    }
    return offsets;
}

template <typename InputType>
void fillEntirePhysicalBuffer(utilities::RaggedTensor<InputType>& tensor, InputType value)
{
    // Fill every physical element in elementSpace() directly instead of calling fillWithValue():
    // RaggedTensor::fillWithValue() iterates only live rows, which would leave inter-batch
    // padding gap rows at zero and make the untouched-gap verification vacuous.
    std::fill_n(tensor.memory().hostData(), tensor.elementSpace(), value);
    tensor.memory().markHostModified();
}

template <typename InputType>
void printFirstValues(const char* label, const InputType* data, size_t elementCount)
{
    const auto printCount = std::min<size_t>(10, elementCount);
    std::cout << "First " << printCount << " " << label << " values: ";
    for(size_t i = 0; i < printCount; ++i)
    {
        std::cout << static_cast<float>(data[i]) << " ";
    }
    std::cout << '\n';
}

// Verify that every element in every inter-batch padding gap row still equals the sentinel value
// written before GPU execution. Any write (or NaN/Inf) into a gap row fails the check.
template <typename InputType>
bool checkGapRowsUntouched(const char* label,
                           utilities::RaggedTensor<InputType>& tensor,
                           const std::vector<int32_t>& offsets,
                           const std::vector<int32_t>& seqLens,
                           int64_t tokenStride,
                           InputType sentinel)
{
    const auto totalRows = static_cast<size_t>(offsets.back());
    std::vector<bool> isLiveRow(totalRows, false);
    for(size_t b = 0; b < seqLens.size(); ++b)
    {
        const auto startRow = static_cast<size_t>(offsets[b]);
        const auto liveLen = static_cast<size_t>(seqLens[b]);
        for(size_t s = 0; s < liveLen; ++s)
        {
            isLiveRow[startRow + s] = true;
        }
    }

    const auto* hostPtr = tensor.memory().hostData();
    const float expectedVal = static_cast<float>(sentinel);
    size_t checkedGapRows = 0;

    for(size_t row = 0; row < totalRows; ++row)
    {
        if(isLiveRow[row])
        {
            continue;
        }

        ++checkedGapRows;
        const size_t rowBase = row * static_cast<size_t>(tokenStride);
        for(int64_t elem = 0; elem < tokenStride; ++elem)
        {
            const float actualVal
                = static_cast<float>(hostPtr[rowBase + static_cast<size_t>(elem)]);
            if(actualVal != expectedVal)
            {
                std::cout << "  " << label << " gap check: failed (row " << row << ", elem " << elem
                          << ": expected " << expectedVal << ", got " << actualVal << ")\n";
                return false;
            }
        }
    }

    if(checkedGapRows == 0)
    {
        std::cout << "  " << label << " gap check: failed (no inter-batch gap rows found)\n";
        return false;
    }

    std::cout << "  " << label << " gap check (" << checkedGapRows
              << " gap rows untouched): successful\n";
    return true;
}

// Ragged SDPA runner: iterates data types with the hardcoded BSHD physical layout over BHSD
// logical dims. Filtering mirrors runSdpaRagged() in SdpaRaggedFprop.cpp.
template <typename F>
bool runSdpaRagged(F&& f)
{
    bool allPassed = true;

    warnOnUnknownEngineName(f.handle, f.config);

    const std::vector<std::string> dtypes = {"fp32", "fp16", "bf16"};

    for(const auto& dt : dtypes)
    {
        if(!f.config.dtype.empty() && f.config.dtype != dt)
        {
            continue;
        }

        if(dt == "fp32")
        {
            allPassed &= f.template operator()<float, float>(TensorLayout::BSHD);
        }
        else if(dt == "fp16")
        {
            allPassed &= f.template operator()<half, float>(TensorLayout::BSHD);
        }
        else if(dt == "bf16")
        {
            allPassed &= f.template operator()<bfloat16, float>(TensorLayout::BSHD);
        }
    }

    return allPassed;
}

} // namespace

template <typename InputType, typename IntermediateType>
bool SampleRunner::operator()(const TensorLayout& layout)
{
    const auto inputType = getDataTypeEnumFromType<InputType>();

    std::cout << "Running ragged SDPA backward graph " << inputType << " [bshd]"
              << (config.cpuValidation ? " (with CPU validation)" : "") << "...\n";

    // ── Dimensions and inter-batch padding gaps ────────────────────────
    // Logical dims follow cuDNN's BHSD convention: [batch, num_heads, max_seq_len, head_dim].
    constexpr int64_t B = 3;
    constexpr int64_t H = 4;
    constexpr int64_t S_MAX = 5;
    constexpr int64_t D = 128;
    constexpr int64_t TOKEN_STRIDE = H * D; // elements per token row in BSHD physical layout
    constexpr int32_t GAP_TOKENS = 1; // unused padding rows between batches to verify no clobber

    // Per-batch live sequence lengths
    const std::vector<int32_t> qSeqLens = {2, 5, 3};
    const std::vector<int32_t> kvSeqLens = {3, 5, 4};

    // Physical token offsets with a 1-token gap between consecutive batches:
    //   qOffsetsHost  = {0, 3, 9, 12}  -> live rows [0,2), [3,8), [9,12);  gaps at rows 2, 8
    //   kvOffsetsHost = {0, 4, 10, 14} -> live rows [0,3), [4,9), [10,14); gaps at rows 3, 9
    const auto qOffsetsHost = computeGappedOffsets(qSeqLens, GAP_TOKENS);
    const auto kvOffsetsHost = computeGappedOffsets(kvSeqLens, GAP_TOKENS);

    // ── Graph construction ─────────────────────────────────────────────
    const auto graph = std::make_shared<graph::Graph>();
    graph->set_io_data_type(inputType)
        .set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT);

    setPreferredEngine(graph, config);

    // Logical dims are BHSD [B, H, S_MAX, D], while physical strides are BSHD:
    //   {S_MAX * H * D, D, H * D, 1} = {2560, 128, 512, 1}.
    // Ignored batch stride: for any ragged tensor, the batch stride (2560) is ignored during
    // addressing; batch `b` starts at `ragged_offset[b] * ragged_offset_multiplier` elements,
    // and only the non-batch strides {head=D, seq=H*D, dim=1} index within that batch.
    const std::vector<int64_t> qDims = {B, H, S_MAX, D};
    const std::vector<int64_t> kvDims = {B, H, S_MAX, D};
    const auto bshdStrides = utilities::generateStrides(qDims, layout.strideOrder);

    const auto qAttr = std::make_shared<graph::TensorAttributes>();
    qAttr->set_dim(qDims).set_data_type(inputType).set_stride(bshdStrides);

    const auto kAttr = std::make_shared<graph::TensorAttributes>();
    kAttr->set_dim(kvDims).set_data_type(inputType).set_stride(bshdStrides);

    const auto vAttr = std::make_shared<graph::TensorAttributes>();
    vAttr->set_dim(kvDims).set_data_type(inputType).set_stride(bshdStrides);

    const auto oAttr = std::make_shared<graph::TensorAttributes>();
    oAttr->set_dim(qDims).set_data_type(inputType).set_stride(bshdStrides);

    const auto doAttr = std::make_shared<graph::TensorAttributes>();
    doAttr->set_dim(qDims).set_data_type(inputType).set_stride(bshdStrides);

    // ── Ragged Stats (LSE) layout (token-major TH: [T, H]) ─────────────
    // Stats holds natural-log log-sum-exp in FP32 with logical dims [B, H, S_MAX, 1].
    // Backward engines require Stats to be ragged whenever Q is ragged, and packed in either
    // TH (token-major: headStride=1, seqStride=H) or HT (head-major: seqStride=1, headStride>=1),
    // with every batch start 16-byte aligned.
    // Using TH strides {S_MAX * H, 1, H, 1} = {20, 1, 4, 1} (batch stride 20 is ignored) with
    // ragged_offset_multiplier = H makes each token row H * sizeof(float) = 4 * 4 = 16 bytes,
    // so qOffsets[b] * H * 4 is guaranteed 16-byte aligned for arbitrary integer token offsets
    // (whereas HT with multiplier=1 would require qOffsets[b] % 4 == 0).
    const std::vector<int64_t> statsDims = {B, H, S_MAX, 1};
    const std::vector<int64_t> statsThStrides = {S_MAX * H, 1, H, 1};
    const auto statsAttr = std::make_shared<graph::TensorAttributes>();
    statsAttr->set_dim(statsDims)
        .set_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_stride(statsThStrides);

    // ── Ragged offset tables ({B + 1, 1, 1, 1}, INT32) ─────────────────
    // Offset multiplier: qRaggedAttr and kvRaggedAttr store cumulative offsets in token units,
    // not raw element indices. Setting set_ragged_offset_multiplier(TOKEN_STRIDE) on Q/K/V/O/dO/
    // dQ/dK/dV and set_ragged_offset_multiplier(H) on TH Stats lets the backend convert token
    // offsets to element offsets per tensor, so a single token-offset table can be shared across
    // tensors with different widths per token.
    // Shared offsets: Q, O, dO, dQ, and Stats all share qRaggedAttr; K, V, dK, and dV all share
    // kvRaggedAttr.
    const std::vector<int64_t> raggedOffsetDims = {B + 1, 1, 1, 1};
    const auto raggedOffsetStrides = utilities::generateStrides(raggedOffsetDims);

    const auto qRaggedAttr = std::make_shared<graph::TensorAttributes>();
    qRaggedAttr->set_dim(raggedOffsetDims)
        .set_data_type(hipdnn_frontend::DataType::INT32)
        .set_stride(raggedOffsetStrides);

    const auto kvRaggedAttr = std::make_shared<graph::TensorAttributes>();
    kvRaggedAttr->set_dim(raggedOffsetDims)
        .set_data_type(hipdnn_frontend::DataType::INT32)
        .set_stride(raggedOffsetStrides);

    qAttr->set_ragged_offset(qRaggedAttr).set_ragged_offset_multiplier(TOKEN_STRIDE);
    oAttr->set_ragged_offset(qRaggedAttr).set_ragged_offset_multiplier(TOKEN_STRIDE);
    doAttr->set_ragged_offset(qRaggedAttr).set_ragged_offset_multiplier(TOKEN_STRIDE);
    statsAttr->set_ragged_offset(qRaggedAttr).set_ragged_offset_multiplier(H);

    kAttr->set_ragged_offset(kvRaggedAttr).set_ragged_offset_multiplier(TOKEN_STRIDE);
    vAttr->set_ragged_offset(kvRaggedAttr).set_ragged_offset_multiplier(TOKEN_STRIDE);

    // ── Padding mask and per-batch sequence lengths ({B, 1, 1, 1}, INT32) ──
    // Ragged SDPA backward engines require padding_mask=true together with both seq_len_q and
    // seq_len_kv so per-batch live lengths are explicit even when offsets include inter-batch
    // padding gaps.
    const std::vector<int64_t> seqLenDims = {B, 1, 1, 1};
    const auto seqLenStrides = utilities::generateStrides(seqLenDims);

    const auto seqLenQAttr = std::make_shared<graph::TensorAttributes>();
    seqLenQAttr->set_dim(seqLenDims)
        .set_data_type(hipdnn_frontend::DataType::INT32)
        .set_stride(seqLenStrides);

    const auto seqLenKvAttr = std::make_shared<graph::TensorAttributes>();
    seqLenKvAttr->set_dim(seqLenDims)
        .set_data_type(hipdnn_frontend::DataType::INT32)
        .set_stride(seqLenStrides);

    // ── Attention scale (compile-time constant) ────────────────────────
    const float attnScaleVal = 1.0f / std::sqrt(static_cast<float>(D));
    const auto attnScale = std::make_shared<graph::TensorAttributes>();
    attnScale->set_dim({1}).set_stride({1}).set_data_type(getDataTypeEnumFromType<float>());
    attnScale->set_compile_time_constant(attnScaleVal);

    // ── SDPA backward node ─────────────────────────────────────────────
    graph::SdpaBackwardAttributes sdpaBwdAttrs;
    sdpaBwdAttrs.set_name("sdpa_ragged_bprop_node");
    sdpaBwdAttrs.set_padding_mask(true);
    sdpaBwdAttrs.set_seq_len_q(seqLenQAttr);
    sdpaBwdAttrs.set_seq_len_kv(seqLenKvAttr);
    sdpaBwdAttrs.set_attn_scale(attnScale);

    auto [dqAttr, dkAttr, dvAttr] = graph->sdpa_backward(
        qAttr, kAttr, vAttr, oAttr, doAttr, statsAttr, std::move(sdpaBwdAttrs));

    // Explicitly set physical BSHD strides and shared ragged offsets on outputs so
    // infer_properties_node() does not fall back to dense BHSD strides.
    dqAttr->set_dim(qDims)
        .set_stride(bshdStrides)
        .set_output(true)
        .set_ragged_offset(qRaggedAttr)
        .set_ragged_offset_multiplier(TOKEN_STRIDE);
    dkAttr->set_dim(kvDims)
        .set_stride(bshdStrides)
        .set_output(true)
        .set_ragged_offset(kvRaggedAttr)
        .set_ragged_offset_multiplier(TOKEN_STRIDE);
    dvAttr->set_dim(kvDims)
        .set_stride(bshdStrides)
        .set_output(true)
        .set_ragged_offset(kvRaggedAttr)
        .set_ragged_offset_multiplier(TOKEN_STRIDE);

    HIPDNN_FE_CHECK_SKIPPABLE(graph->build(handle));

    int64_t selectedEngineId = 0;
    HIPDNN_FE_CHECK(graph->get_execution_plan_engine_id(selectedEngineId));
    const auto selectedEngineName = getEngineName(handle, selectedEngineId);
    std::cout << "Graph build successful. Selected engine: " << selectedEngineName << '\n';

    // ── Runtime tensor allocation ──────────────────────────────────────
    // Populate ragged offset tables and seq_len tensors before constructing RaggedTensor objects,
    // because RaggedTensor snapshots both aux tensors at construction time.
    const auto qRaggedOffset = std::make_shared<utilities::Tensor<int32_t>>(raggedOffsetDims);
    for(size_t i = 0; i < qOffsetsHost.size(); ++i)
    {
        qRaggedOffset->setHostValue(
            qOffsetsHost[i], static_cast<int64_t>(i), int64_t{0}, int64_t{0}, int64_t{0});
    }

    const auto kvRaggedOffset = std::make_shared<utilities::Tensor<int32_t>>(raggedOffsetDims);
    for(size_t i = 0; i < kvOffsetsHost.size(); ++i)
    {
        kvRaggedOffset->setHostValue(
            kvOffsetsHost[i], static_cast<int64_t>(i), int64_t{0}, int64_t{0}, int64_t{0});
    }

    const auto seqLenQTensor = std::make_shared<utilities::Tensor<int32_t>>(seqLenDims);
    const auto seqLenKvTensor = std::make_shared<utilities::Tensor<int32_t>>(seqLenDims);
    for(int64_t b = 0; b < B; ++b)
    {
        seqLenQTensor->setHostValue(
            qSeqLens[static_cast<size_t>(b)], b, int64_t{0}, int64_t{0}, int64_t{0});
        seqLenKvTensor->setHostValue(
            kvSeqLens[static_cast<size_t>(b)], b, int64_t{0}, int64_t{0}, int64_t{0});
    }

    // Ragged buffers — passing seqLenQTensor / seqLenKvTensor as raggedLength tells RaggedTensor
    // the exact live intervals inside the gapped physical buffer:
    //   Form (a): size-inferred elementSpace (std::nullopt)
    //   Form (b): explicit physicalElementCount (demonstrated on K)
    utilities::RaggedTensor<InputType> qTensor(qDims,
                                               bshdStrides,
                                               utilities::SDPA_SEQ_AXIS,
                                               qRaggedOffset,
                                               std::nullopt,
                                               TOKEN_STRIDE,
                                               seqLenQTensor);

    utilities::RaggedTensor<InputType> kTensor(
        kvDims,
        bshdStrides,
        utilities::SDPA_SEQ_AXIS,
        kvRaggedOffset,
        static_cast<size_t>(static_cast<int64_t>(kvOffsetsHost.back()) * TOKEN_STRIDE),
        TOKEN_STRIDE,
        seqLenKvTensor);

    utilities::RaggedTensor<InputType> vTensor(kvDims,
                                               bshdStrides,
                                               utilities::SDPA_SEQ_AXIS,
                                               kvRaggedOffset,
                                               std::nullopt,
                                               TOKEN_STRIDE,
                                               seqLenKvTensor);

    utilities::RaggedTensor<InputType> oTensor(qDims,
                                               bshdStrides,
                                               utilities::SDPA_SEQ_AXIS,
                                               qRaggedOffset,
                                               std::nullopt,
                                               TOKEN_STRIDE,
                                               seqLenQTensor);

    utilities::RaggedTensor<InputType> doTensor(qDims,
                                                bshdStrides,
                                                utilities::SDPA_SEQ_AXIS,
                                                qRaggedOffset,
                                                std::nullopt,
                                                TOKEN_STRIDE,
                                                seqLenQTensor);

    utilities::RaggedTensor<float> statsTensor(statsDims,
                                               statsThStrides,
                                               utilities::SDPA_SEQ_AXIS,
                                               qRaggedOffset,
                                               std::nullopt,
                                               H,
                                               seqLenQTensor);

    utilities::RaggedTensor<InputType> dqTensor(qDims,
                                                bshdStrides,
                                                utilities::SDPA_SEQ_AXIS,
                                                qRaggedOffset,
                                                std::nullopt,
                                                TOKEN_STRIDE,
                                                seqLenQTensor);

    utilities::RaggedTensor<InputType> dkTensor(kvDims,
                                                bshdStrides,
                                                utilities::SDPA_SEQ_AXIS,
                                                kvRaggedOffset,
                                                std::nullopt,
                                                TOKEN_STRIDE,
                                                seqLenKvTensor);

    utilities::RaggedTensor<InputType> dvTensor(kvDims,
                                                bshdStrides,
                                                utilities::SDPA_SEQ_AXIS,
                                                kvRaggedOffset,
                                                std::nullopt,
                                                TOKEN_STRIDE,
                                                seqLenKvTensor);

    // Fill live rows of Q, K, V, dO with distinct reproducible seeds.
    qTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 42U);
    kTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 43U);
    vTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 44U);
    doTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 45U);
    oTensor.fillWithValue(static_cast<InputType>(0.0f));
    statsTensor.fillWithValue(0.0f);

    // Seed the entire physical elementSpace() of dQ, dK, dV (including inter-batch padding gap
    // rows) with an exact non-zero sentinel value so we can prove the GPU kernel never writes
    // outside each batch's live [origin[b], origin[b] + seqLen[b]) interval.
    const auto gapSentinel = static_cast<InputType>(42.0f);
    fillEntirePhysicalBuffer(dqTensor, gapSentinel);
    fillEntirePhysicalBuffer(dkTensor, gapSentinel);
    fillEntirePhysicalBuffer(dvTensor, gapSentinel);

    // Produce O and TH-layout Stats directly via the ragged CPU forward reference (handles fp32,
    // fp16, and bf16 natively over RaggedTensor and marks both outputs host-modified).
    hipdnn_test_sdk::utilities::CpuFpReferenceSdpaRagged::forward(
        qTensor, kTensor, vTensor, oTensor, attnScaleVal, -1, -1, true, &statsTensor);

    // ── Variant pack ───────────────────────────────────────────────────
    // Ragged primaries and offset aux tensors bind rawDeviceData() (which triggers host->device
    // upload of O, Stats, and sentinel-seeded dQ/dK/dV). Dense seq_len tensors bind deviceData().
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[qAttr->get_uid()] = qTensor.rawDeviceData();
    variantPack[kAttr->get_uid()] = kTensor.rawDeviceData();
    variantPack[vAttr->get_uid()] = vTensor.rawDeviceData();
    variantPack[oAttr->get_uid()] = oTensor.rawDeviceData();
    variantPack[doAttr->get_uid()] = doTensor.rawDeviceData();
    variantPack[statsAttr->get_uid()] = statsTensor.rawDeviceData();
    variantPack[dqAttr->get_uid()] = dqTensor.rawDeviceData();
    variantPack[dkAttr->get_uid()] = dkTensor.rawDeviceData();
    variantPack[dvAttr->get_uid()] = dvTensor.rawDeviceData();

    variantPack[qRaggedAttr->get_uid()] = qRaggedOffset->rawDeviceData();
    variantPack[kvRaggedAttr->get_uid()] = kvRaggedOffset->rawDeviceData();

    variantPack[seqLenQAttr->get_uid()] = seqLenQTensor->memory().deviceData();
    variantPack[seqLenKvAttr->get_uid()] = seqLenKvTensor->memory().deviceData();

    // ── Execute ────────────────────────────────────────────────────────
    int64_t workspaceSize = 0;
    HIPDNN_FE_CHECK(graph->get_workspace_size(workspaceSize));
    const utilities::Workspace workspace(static_cast<size_t>(workspaceSize));

    HIPDNN_FE_CHECK(graph->execute(handle, variantPack, workspace.get()));

    dqTensor.memory().markDeviceModified();
    dkTensor.memory().markDeviceModified();
    dvTensor.memory().markDeviceModified();

    printFirstValues("dQ", dqTensor.memory().hostData(), dqTensor.elementCount());
    printFirstValues("dK", dkTensor.memory().hostData(), dkTensor.elementCount());
    printFirstValues("dV", dvTensor.memory().hostData(), dvTensor.elementCount());

    bool validationPassed = true;
    if(config.cpuValidation)
    {
        std::cout << "Running CPU reference validation using CpuReferenceGraphExecutor...\n";

        utilities::RaggedTensor<InputType> dqRefTensor(qDims,
                                                       bshdStrides,
                                                       utilities::SDPA_SEQ_AXIS,
                                                       qRaggedOffset,
                                                       std::nullopt,
                                                       TOKEN_STRIDE,
                                                       seqLenQTensor);
        utilities::RaggedTensor<InputType> dkRefTensor(kvDims,
                                                       bshdStrides,
                                                       utilities::SDPA_SEQ_AXIS,
                                                       kvRaggedOffset,
                                                       std::nullopt,
                                                       TOKEN_STRIDE,
                                                       seqLenKvTensor);
        utilities::RaggedTensor<InputType> dvRefTensor(kvDims,
                                                       bshdStrides,
                                                       utilities::SDPA_SEQ_AXIS,
                                                       kvRaggedOffset,
                                                       std::nullopt,
                                                       TOKEN_STRIDE,
                                                       seqLenKvTensor);
        dqRefTensor.fillWithValue(static_cast<InputType>(0.0f));
        dkRefTensor.fillWithValue(static_cast<InputType>(0.0f));
        dvRefTensor.fillWithValue(static_cast<InputType>(0.0f));

        const std::unordered_map<int64_t, void*> cpuVariantPack{
            {qAttr->get_uid(), qTensor.rawHostData()},
            {kAttr->get_uid(), kTensor.rawHostData()},
            {vAttr->get_uid(), vTensor.rawHostData()},
            {oAttr->get_uid(), oTensor.rawHostData()},
            {doAttr->get_uid(), doTensor.rawHostData()},
            {statsAttr->get_uid(), statsTensor.rawHostData()},
            {dqAttr->get_uid(), dqRefTensor.rawHostData()},
            {dkAttr->get_uid(), dkRefTensor.rawHostData()},
            {dvAttr->get_uid(), dvRefTensor.rawHostData()},
            {qRaggedAttr->get_uid(), qRaggedOffset->rawHostData()},
            {kvRaggedAttr->get_uid(), kvRaggedOffset->rawHostData()},
            {seqLenQAttr->get_uid(), seqLenQTensor->memory().hostData()},
            {seqLenKvAttr->get_uid(), seqLenKvTensor->memory().hostData()}};

        auto [serializedGraph, serErr] = graph->to_binary();
        if(serErr.is_bad())
        {
            std::cerr << "Failed to serialize graph: " << serErr.get_message() << '\n';
            return false;
        }

        // CpuReferenceGraphExecutor rewrites the ragged SDPA backward graph to its dense padded
        // equivalent, executes the dense backward reference, and packs live outputs back into the
        // ragged reference buffers.
        hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor cpuExecutor;
        cpuExecutor.execute(serializedGraph.data(), serializedGraph.size(), cpuVariantPack);

        const float tolerance = sdpaBwdTolerance<InputType>();
        const auto validator
            = hipdnn_test_sdk::utilities::CpuFpReferenceValidation<InputType>(tolerance, tolerance);

        std::cout << "CPU reference validation:\n";
        const bool dqValid = hipdnn_test_sdk::utilities::validateAndReport<InputType>(
            std::cout, "dQ", validator, dqRefTensor, dqTensor, tolerance, tolerance);
        const bool dkValid = hipdnn_test_sdk::utilities::validateAndReport<InputType>(
            std::cout, "dK", validator, dkRefTensor, dkTensor, tolerance, tolerance);
        const bool dvValid = hipdnn_test_sdk::utilities::validateAndReport<InputType>(
            std::cout, "dV", validator, dvRefTensor, dvTensor, tolerance, tolerance);

        // Verify inter-batch padding gap rows remain untouched (still holding gapSentinel).
        const bool dqGapsUntouched = checkGapRowsUntouched(
            "dQ", dqTensor, qOffsetsHost, qSeqLens, TOKEN_STRIDE, gapSentinel);
        const bool dkGapsUntouched = checkGapRowsUntouched(
            "dK", dkTensor, kvOffsetsHost, kvSeqLens, TOKEN_STRIDE, gapSentinel);
        const bool dvGapsUntouched = checkGapRowsUntouched(
            "dV", dvTensor, kvOffsetsHost, kvSeqLens, TOKEN_STRIDE, gapSentinel);

        validationPassed = dqValid && dkValid && dvValid && dqGapsUntouched && dkGapsUntouched
                           && dvGapsUntouched;
        if(validationPassed)
        {
            std::cout << "VALIDATED: sdpa_ragged_bprop dtype=" << dtypeTag<InputType>()
                      << " layout=bshd scale=" << formatScale(attnScaleVal)
                      << " engine=" << selectedEngineName << " gaps=untouched\n";
        }
    }

    std::cout << "Ragged SDPA backward graph execution complete for " << inputType << ".\n\n";
    return validationPassed;
}

int main(int argc, char* argv[])
{
    try
    {
        RETURN_SUCCESS_IF_NO_DEVICE();

        const auto config = parseCommandLineArgs(argc, argv, SampleType::SDPA);

        if(!config.layout.empty() && config.layout != "bshd")
        {
            std::cerr << "Error: SdpaRaggedBprop only supports the bshd physical layout over BHSD "
                         "logical dims (got --layout "
                      << config.layout << ").\n";
            return 1;
        }
        if(config.useRuntimePassByValue)
        {
            std::cerr << "Error: SdpaRaggedBprop does not support --runtime-pass-by-value "
                         "(uses compile-time constant attn_scale; see SdpaBprop for runtime "
                         "pass-by-value).\n";
            return 1;
        }

        auto [handle, handleError] = createHipdnnHandle();
        HIPDNN_FE_CHECK(handleError);

        const bool allPassed = runSdpaRagged(SampleRunner{*handle, config});

        if(allPassed)
        {
            std::cout << "All ragged SDPA backward runs completed successfully.\n";
            return 0;
        }

        std::cout << "One or more ragged SDPA backward runs failed validation.\n";
        return 1;
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "Unhandled exception: %s\n", e.what());
        return 1;
    }
}
