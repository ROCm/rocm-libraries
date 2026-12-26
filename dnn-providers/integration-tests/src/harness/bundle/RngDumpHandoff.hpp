// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/RaggedLengthUids.hpp>

#include "harness/bundle/RaggedInputs.hpp"

namespace hipdnn_integration_tests::bundle
{

/// The tensors a node's live lengths come from: its seq_len or cumulative seq_len tensors, else
/// the ragged offsets of its Q and K.
struct SdpaLengthTensors
{
    int64_t qUid = 0;
    int64_t kUid = 0;
    std::optional<int64_t> seqLenQUid;
    std::optional<int64_t> seqLenKvUid;
    std::optional<int64_t> cuSeqLenQUid;
    std::optional<int64_t> cuSeqLenKvUid;
};

/// Philox dropout is validated through RNG_DUMP (SdpaSemanticsRegister.md SEM-015): the engine
/// writes the keep mask it applied to the rng_dump output (of the forward or the backward node),
/// the reference draws its own mask from the seed, offset and probability and writes it to its own
/// rng_dump, and the two dumps are compared bit for bit over the live positions. rng_dump stays
/// out of the tolerance comparison.
struct SdpaRngDump
{
    int64_t uid;
    float dropoutProbability;
    SdpaLengthTensors lengths;
};

/// The rng_dump output of every SDPA forward or backward node in the graph that uses Philox
/// dropout, in node order (a forward and a backward node each carry their own dump).
inline std::vector<SdpaRngDump>
    findSdpaRngDumps(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph)
{
    std::vector<SdpaRngDump> dumps;
    for(uint32_t i = 0; i < graph.nodeCount(); ++i)
    {
        const auto& node = graph.getNode(i);
        const auto* sdpa = node.attributes_as_SdpaAttributes();
        if(sdpa != nullptr && sdpa->rng_dump_tensor_uid().has_value()
           && sdpa->dropout_probability().has_value())
        {
            SdpaLengthTensors lengths;
            lengths.qUid = sdpa->q_tensor_uid();
            lengths.kUid = sdpa->k_tensor_uid();
            lengths.seqLenQUid = sdpa->seq_len_q_tensor_uid();
            lengths.seqLenKvUid = sdpa->seq_len_kv_tensor_uid();
            lengths.cuSeqLenQUid = sdpa->cu_seq_len_q_tensor_uid();
            lengths.cuSeqLenKvUid = sdpa->cu_seq_len_kv_tensor_uid();
            dumps.push_back(SdpaRngDump{
                sdpa->rng_dump_tensor_uid().value(), sdpa->dropout_probability().value(), lengths});
        }
        const auto* sdpaBwd = node.attributes_as_SdpaBackwardAttributes();
        if(sdpaBwd != nullptr && sdpaBwd->rng_dump_tensor_uid().has_value()
           && sdpaBwd->dropout_probability().has_value())
        {
            SdpaLengthTensors lengths;
            lengths.qUid = sdpaBwd->q_tensor_uid();
            lengths.kUid = sdpaBwd->k_tensor_uid();
            lengths.seqLenQUid = sdpaBwd->seq_len_q_tensor_uid();
            lengths.seqLenKvUid = sdpaBwd->seq_len_kv_tensor_uid();
            dumps.push_back(SdpaRngDump{sdpaBwd->rng_dump_tensor_uid().value(),
                                        sdpaBwd->dropout_probability().value(),
                                        lengths});
        }
    }
    return dumps;
}

namespace detail
{

inline std::string validateRngDumpLiveLengths(int64_t batchCount,
                                              const std::vector<int64_t>& liveRows,
                                              const std::vector<int64_t>& liveKeys)
{
    for(const auto* lengths : {&liveRows, &liveKeys})
    {
        if(!lengths->empty() && static_cast<int64_t>(lengths->size()) != batchCount)
        {
            return "rng_dump live lengths hold " + std::to_string(lengths->size()) + " values for "
                   + std::to_string(batchCount) + " batches";
        }
        for(size_t b = 0; b < lengths->size(); ++b)
        {
            if((*lengths)[b] < 0)
            {
                return "rng_dump live length " + std::to_string((*lengths)[b]) + " of batch "
                       + std::to_string(b) + " is negative";
            }
        }
    }
    return {};
}

} // namespace detail

/// Sanity checks on a dumped FLOAT keep mask over the live positions: every live element is 0 or 1,
/// and the live keep rate is within a 6-sigma binomial bound of 1 - p (catches an engine that dumps
/// all ones, all zeros or garbage). Returns an empty string when the mask looks valid, else the
/// reason.
inline std::string checkRngDump(hipdnn_data_sdk::utilities::ITensor& dump,
                                float dropoutProbability,
                                const std::vector<int64_t>& liveRows = {},
                                const std::vector<int64_t>& liveKeys = {})
{
    if(std::isnan(dropoutProbability) || dropoutProbability < 0.0F || dropoutProbability > 1.0F)
    {
        return "rng_dump dropout_probability " + std::to_string(dropoutProbability)
               + " must be in [0, 1]";
    }
    const auto& dims = dump.dims();
    if(dims.size() != 4 || dump.elementSize() != sizeof(float))
    {
        return "rng_dump must be FLOAT [B, H, Sq, Skv]";
    }
    if(auto problem = detail::validateRngDumpLiveLengths(dims[0], liveRows, liveKeys);
       !problem.empty())
    {
        return problem;
    }

    const auto* values = static_cast<const float*>(dump.rawHostData());
    const auto& strides = dump.strides();
    size_t liveCount = 0;
    size_t kept = 0;
    for(int64_t b = 0; b < dims[0]; ++b)
    {
        const auto batch = static_cast<size_t>(b);
        const int64_t rows = liveRows.empty() ? dims[2] : std::min(liveRows[batch], dims[2]);
        const int64_t keys = liveKeys.empty() ? dims[3] : std::min(liveKeys[batch], dims[3]);
        for(int64_t h = 0; h < dims[1]; ++h)
        {
            for(int64_t i = 0; i < rows; ++i)
            {
                for(int64_t j = 0; j < keys; ++j)
                {
                    const auto at = static_cast<size_t>(b * strides[0] + h * strides[1]
                                                        + i * strides[2] + j * strides[3]);
                    float value = 0.0F;
                    std::memcpy(&value, values + at, sizeof(float));
                    ++liveCount;
                    if(value == 1.0F)
                    {
                        ++kept;
                    }
                    else if(value != 0.0F)
                    {
                        return "rng_dump at batch " + std::to_string(b) + ", head "
                               + std::to_string(h) + ", row " + std::to_string(i) + ", key "
                               + std::to_string(j) + " is " + std::to_string(value)
                               + ", not 0 or 1";
                    }
                }
            }
        }
    }
    if(liveCount == 0)
    {
        return {};
    }
    const double keep = 1.0 - static_cast<double>(dropoutProbability);
    const auto n = static_cast<double>(liveCount);
    const double rate = static_cast<double>(kept) / n;
    const double bound = 6.0 * std::sqrt(keep * (1.0 - keep) / n) + 1.0 / n;
    if(std::abs(rate - keep) > bound)
    {
        return "rng_dump keep rate " + std::to_string(rate) + " is not within "
               + std::to_string(bound) + " of the expected " + std::to_string(keep);
    }
    return {};
}

/// Compares the engine's rng_dump with the reference's, element by element and bit for bit, over
/// the live positions only: row i of batch b is live below @p liveRows[b], key j below
/// @p liveKeys[b]. An empty vector makes every row (or key) live. A position past a sequence's
/// length is a draw nobody uses and is not compared. Returns an empty string when the dumps agree,
/// else the first differing element (batch, head, row, key) in row-major order.
inline std::string compareRngDumps(hipdnn_data_sdk::utilities::ITensor& engineDump,
                                   hipdnn_data_sdk::utilities::ITensor& referenceDump,
                                   const std::vector<int64_t>& liveRows,
                                   const std::vector<int64_t>& liveKeys)
{
    const auto& dims = engineDump.dims();
    if(dims != referenceDump.dims())
    {
        return "rng_dump of the engine and of the reference differ in dims";
    }
    if(dims.size() != 4 || engineDump.elementSize() != sizeof(float)
       || referenceDump.elementSize() != sizeof(float))
    {
        return "rng_dump must be FLOAT [B, H, Sq, Skv]";
    }
    if(auto problem = detail::validateRngDumpLiveLengths(dims[0], liveRows, liveKeys);
       !problem.empty())
    {
        return problem;
    }

    const auto* engine = static_cast<const float*>(engineDump.rawHostData());
    const auto* reference = static_cast<const float*>(referenceDump.rawHostData());
    const auto& engineStrides = engineDump.strides();
    const auto& referenceStrides = referenceDump.strides();
    for(int64_t b = 0; b < dims[0]; ++b)
    {
        const auto batch = static_cast<size_t>(b);
        const int64_t rows = liveRows.empty() ? dims[2] : std::min(liveRows[batch], dims[2]);
        const int64_t keys = liveKeys.empty() ? dims[3] : std::min(liveKeys[batch], dims[3]);
        for(int64_t h = 0; h < dims[1]; ++h)
        {
            for(int64_t i = 0; i < rows; ++i)
            {
                for(int64_t j = 0; j < keys; ++j)
                {
                    const auto engineAt
                        = static_cast<size_t>(b * engineStrides[0] + h * engineStrides[1]
                                              + i * engineStrides[2] + j * engineStrides[3]);
                    const auto referenceAt
                        = static_cast<size_t>(b * referenceStrides[0] + h * referenceStrides[1]
                                              + i * referenceStrides[2] + j * referenceStrides[3]);
                    uint32_t engineBits = 0;
                    uint32_t referenceBits = 0;
                    std::memcpy(&engineBits, engine + engineAt, sizeof(float));
                    std::memcpy(&referenceBits, reference + referenceAt, sizeof(float));
                    if(engineBits != referenceBits)
                    {
                        return "rng_dump differs from the reference's at batch " + std::to_string(b)
                               + ", head " + std::to_string(h) + ", row " + std::to_string(i)
                               + ", key " + std::to_string(j) + ": engine "
                               + std::to_string(engine[engineAt]) + ", reference "
                               + std::to_string(reference[referenceAt]);
                    }
                }
            }
        }
    }
    return {};
}

/// The live lengths of one SDPA operand per batch, from its seq_len tensor, else its cumulative
/// seq_len tensor, else the ragged layout of @p operandUid; empty (every position live) when none
/// applies or a needed tensor is not in @p inputs. Throws std::invalid_argument when a length
/// tensor or ragged layout is invalid.
inline std::vector<int64_t> liveLengthsOf(
    const TensorMap& inputs,
    const detail::TensorAttributeMap& tensorAttributes,
    const std::unordered_map<int64_t, hipdnn_test_sdk::utilities::RaggedLengthUid>& lengthUids,
    std::optional<int64_t> seqLenUid,
    std::optional<int64_t> cuSeqLenUid,
    int64_t operandUid)
{
    if(seqLenUid.has_value())
    {
        const auto it = inputs.find(*seqLenUid);
        if(it == inputs.end())
        {
            return {};
        }
        auto lengths = detail::readLengths(*it->second);
        for(size_t b = 0; b < lengths.size(); ++b)
        {
            if(lengths[b] < 0)
            {
                throw std::invalid_argument("seq_len tensor " + std::to_string(*seqLenUid)
                                            + " has negative length " + std::to_string(lengths[b])
                                            + " for batch " + std::to_string(b));
            }
        }
        return lengths;
    }
    if(cuSeqLenUid.has_value())
    {
        const auto cumulative = inputs.find(*cuSeqLenUid);
        if(cumulative == inputs.end())
        {
            return {};
        }
        const auto offsets = detail::readLengths(*cumulative->second);
        if(offsets.size() < 2)
        {
            throw std::invalid_argument("cu_seq_len tensor " + std::to_string(*cuSeqLenUid)
                                        + " must hold at least 2 offsets (got "
                                        + std::to_string(offsets.size()) + ")");
        }
        if(offsets[0] < 0)
        {
            throw std::invalid_argument("cu_seq_len tensor " + std::to_string(*cuSeqLenUid)
                                        + " has negative starting offset "
                                        + std::to_string(offsets[0]));
        }
        std::vector<int64_t> lengths;
        lengths.reserve(offsets.size() - 1);
        for(size_t b = 1; b < offsets.size(); ++b)
        {
            if(offsets[b] < offsets[b - 1])
            {
                throw std::invalid_argument("cu_seq_len tensor " + std::to_string(*cuSeqLenUid)
                                            + " is non-monotonic at batch " + std::to_string(b - 1)
                                            + " (" + std::to_string(offsets[b - 1]) + " -> "
                                            + std::to_string(offsets[b]) + ")");
            }
            lengths.push_back(offsets[b] - offsets[b - 1]);
        }
        return lengths;
    }
    const auto* attrs = tensorAttributes.at(operandUid);
    const auto operand = inputs.find(operandUid);
    if(!attrs->ragged_offset_tensor_uid().has_value() || operand == inputs.end())
    {
        return {};
    }
    const auto view
        = detail::makeRaggedView(operand->second->rawHostData(), *attrs, inputs, lengthUids);
    const auto layout = view->raggedIterationInfo();
    return layout.has_value() ? layout->lengths : std::vector<int64_t>{};
}

/// The output uids to compare: every output except a Philox rng_dump.
inline std::vector<int64_t> comparedOutputUids(const std::vector<int64_t>& outputUids,
                                               const std::vector<SdpaRngDump>& dumps)
{
    std::vector<int64_t> uids;
    for(const auto uid : outputUids)
    {
        const bool isDump = std::any_of(
            dumps.begin(), dumps.end(), [uid](const SdpaRngDump& dump) { return dump.uid == uid; });
        if(!isDump)
        {
            uids.push_back(uid);
        }
    }
    return uids;
}

} // namespace hipdnn_integration_tests::bundle
