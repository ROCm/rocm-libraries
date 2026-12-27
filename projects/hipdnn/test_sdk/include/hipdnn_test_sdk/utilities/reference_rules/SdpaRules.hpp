// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <ostream>

#include <hipdnn_test_sdk/utilities/reference_rules/RuleCommon.hpp>

// Data-type rules of the SDPA forward (dense and ragged) and backward references.
//
// Both references compute SDPA in FLOAT: the CPU loads every operand into float, and the GPU
// kernels static_assert COMPUTE_TYPE == float. The node's compute_data_type is therefore read but
// not checked; the references have always accepted and ignored it (SdpaReferenceImplementations.md),
// and bundles name HALF and BFLOAT16 there.
//
// The rules cover the data-carrying roles: Q, K, V, O, the additive mask, the attention sink, and
// for the backward dO, dQ, dK, dV, dBias and the sink gradient. The auxiliary operands have one
// fixed type each and are checked with their shapes by the shared structural gates
// (isSupportedSdpaFwdNode, isSupportedSdpaBwdNode, isSupportedRaggedSdpaFwdNode in PlanUtils.hpp /
// RaggedSdpaFwdSupport.hpp): FLOAT for stats, Max, Sum_exp, scales, descales, amax and the dropout
// mask, INT32 for seq_len and page tables, UINT8 for the block mask. The sink and its gradient
// are optional roles read after compute in the types structs, so a node without them is written
// without them. The native ragged plans decline a sink structurally, so the ragged rule does not
// look at it.
namespace hipdnn_test_sdk::utilities::reference_rules
{

/// The data types an SDPA forward node carries, per data-carrying tensor role.
struct SdpaFwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType q;
    hipdnn_flatbuffers_sdk::data_objects::DataType k;
    hipdnn_flatbuffers_sdk::data_objects::DataType v;
    hipdnn_flatbuffers_sdk::data_objects::DataType o;
    /// The additive attention mask (bias); UNSET when the node has none.
    hipdnn_flatbuffers_sdk::data_objects::DataType mask;
    /// The node's compute_data_type; not checked (see the header comment).
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
    /// The attention sink [1, H, 1, 1]; UNSET when the node has none.
    hipdnn_flatbuffers_sdk::data_objects::DataType sink
        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;
};

inline std::ostream& operator<<(std::ostream& os, const SdpaFwdDataTypes& types)
{
    os << "SdpaFwd(q=" << types.q << ", k=" << types.k << ", v=" << types.v << ", o=" << types.o
       << ", mask=" << types.mask << ", compute=" << types.compute << ", sink=" << types.sink
       << ")";
    return os;
}

/// Reads the data types of an SDPA forward node (dense or ragged). Throws std::invalid_argument
/// when the node is not an SDPA forward node or a tensor it names is missing from the map.
inline SdpaFwdDataTypes sdpaFwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                         const TensorAttributeMap& tensorMap)
{
    const auto* attributes = node.attributes_as_SdpaAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("sdpaFwdDataTypes: not an SDPA forward node");
    }
    const auto maskUid = attributes->attn_mask_tensor_uid();
    return {requiredTensorType(tensorMap, attributes->q_tensor_uid(), "q"),
            requiredTensorType(tensorMap, attributes->k_tensor_uid(), "k"),
            requiredTensorType(tensorMap, attributes->v_tensor_uid(), "v"),
            requiredTensorType(tensorMap, attributes->o_tensor_uid(), "o"),
            maskUid.has_value() ? requiredTensorType(tensorMap, maskUid.value(), "attn_mask")
                                : hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
            node.compute_data_type(),
            optionalTensorType(tensorMap, attributes->sink_token_tensor_uid(), "sink")};
}

/// Whether every tensor sdpaFwdDataTypes reads is in the map, so a builder can decline a node
/// with a dangling uid instead of throwing.
inline bool
    sdpaFwdTensorsPresent(const hipdnn_flatbuffers_sdk::data_objects::SdpaAttributes& attributes,
                          const TensorAttributeMap& tensorMap)
{
    for(const auto uid : {attributes.q_tensor_uid(),
                          attributes.k_tensor_uid(),
                          attributes.v_tensor_uid(),
                          attributes.o_tensor_uid()})
    {
        if(tensorMap.find(uid) == tensorMap.end())
        {
            return false;
        }
    }
    const auto maskUid = attributes.attn_mask_tensor_uid();
    const auto sinkUid = attributes.sink_token_tensor_uid();
    return (!maskUid.has_value() || tensorMap.find(maskUid.value()) != tensorMap.end())
           && (!sinkUid.has_value() || tensorMap.find(sinkUid.value()) != tensorMap.end());
}

/// The data types an additive SDPA attention mask (or bias gradient) may have: FLOAT, HALF or
/// BFLOAT16. Both references read it through toAccum / static_cast<float>.
constexpr bool isSdpaMaskType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return isFloatStorageType(type);
}

/// The data types an SDPA attention sink [1, H, 1, 1] (or its gradient) may have for a Q of type
/// `q`: absent, FLOAT (cuDNN's), or Q's own FLOAT, HALF or BFLOAT16 type (a hipDNN extension).
/// Both references read the sink as float and write a gradient from float with one rounding. An
/// fp8 Q takes a FLOAT sink only.
constexpr bool isSdpaSinkType(hipdnn_flatbuffers_sdk::data_objects::DataType q,
                              hipdnn_flatbuffers_sdk::data_objects::DataType sink)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return sink == DataType::UNSET || sink == DataType::FLOAT
           || (sink == q && isFloatStorageType(q));
}

/// Dense SDPA forward: Q, K and V share one FLOAT, HALF, BFLOAT16 or fp8 type (fp8 Q/K/V carry
/// Q/K/V descales, which the builders check with the node's other operands); O is any of those
/// types; the additive mask is absent or FLOAT, HALF or BFLOAT16; the attention sink is absent,
/// FLOAT or Q's type. The arithmetic is FLOAT.
inline bool acceptsSdpaFwd(const SdpaFwdDataTypes& types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return types.q == types.k && types.k == types.v && isReferenceFloatStorageType(types.q)
           && isReferenceFloatStorageType(types.o)
           && (types.mask == DataType::UNSET || isSdpaMaskType(types.mask))
           && isSdpaSinkType(types.q, types.sink);
}

/// Ragged SDPA forward (the native ragged plans, chosen by the executors when a Q/K/V/O has a
/// ragged_offset): all BFLOAT16, or fp8 E4M3 Q/K/V with a BFLOAT16 output. Any other ragged graph
/// runs through the dense rewrite (RaggedSdpaDensify.hpp) and is judged by acceptsSdpaFwd. The
/// native plans take no additive mask; the structural gate declines one.
inline bool acceptsSdpaRaggedFwd(const SdpaFwdDataTypes& types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(types.q != types.k || types.k != types.v)
    {
        return false;
    }
    return (types.q == DataType::BFLOAT16 && types.o == DataType::BFLOAT16)
           || (types.q == DataType::FP8_E4M3 && types.o == DataType::BFLOAT16);
}

/// The data types an SDPA backward node carries, per data-carrying tensor role.
struct SdpaBwdDataTypes
{
    hipdnn_flatbuffers_sdk::data_objects::DataType q;
    hipdnn_flatbuffers_sdk::data_objects::DataType k;
    hipdnn_flatbuffers_sdk::data_objects::DataType v;
    hipdnn_flatbuffers_sdk::data_objects::DataType o;
    hipdnn_flatbuffers_sdk::data_objects::DataType dO;
    hipdnn_flatbuffers_sdk::data_objects::DataType dQ;
    hipdnn_flatbuffers_sdk::data_objects::DataType dK;
    hipdnn_flatbuffers_sdk::data_objects::DataType dV;
    /// The additive attention mask (bias); UNSET when the node has none.
    hipdnn_flatbuffers_sdk::data_objects::DataType mask;
    /// The bias gradient; UNSET when the node has none.
    hipdnn_flatbuffers_sdk::data_objects::DataType dBias;
    /// The node's compute_data_type; not checked (see the header comment).
    hipdnn_flatbuffers_sdk::data_objects::DataType compute;
    /// The attention sink [1, H, 1, 1]; UNSET when the node has none.
    hipdnn_flatbuffers_sdk::data_objects::DataType sink
        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;
    /// The sink gradient; UNSET when the node has none.
    hipdnn_flatbuffers_sdk::data_objects::DataType dSink
        = hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET;
};

inline std::ostream& operator<<(std::ostream& os, const SdpaBwdDataTypes& types)
{
    os << "SdpaBwd(q=" << types.q << ", k=" << types.k << ", v=" << types.v << ", o=" << types.o
       << ", dO=" << types.dO << ", dQ=" << types.dQ << ", dK=" << types.dK << ", dV=" << types.dV
       << ", mask=" << types.mask << ", dBias=" << types.dBias << ", compute=" << types.compute
       << ", sink=" << types.sink << ", dSink=" << types.dSink << ")";
    return os;
}

/// Reads the data types of an SDPA backward node. Throws std::invalid_argument when the node is
/// not an SDPA backward node or a tensor it names is missing from the map.
inline SdpaBwdDataTypes sdpaBwdDataTypes(const hipdnn_flatbuffers_sdk::data_objects::Node& node,
                                         const TensorAttributeMap& tensorMap)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    const auto* attributes = node.attributes_as_SdpaBackwardAttributes();
    if(attributes == nullptr)
    {
        throw std::invalid_argument("sdpaBwdDataTypes: not an SDPA backward node");
    }
    const auto maskUid = attributes->attn_mask_tensor_uid();
    const auto dBiasUid = attributes->dbias_tensor_uid();
    return {requiredTensorType(tensorMap, attributes->q_tensor_uid(), "q"),
            requiredTensorType(tensorMap, attributes->k_tensor_uid(), "k"),
            requiredTensorType(tensorMap, attributes->v_tensor_uid(), "v"),
            requiredTensorType(tensorMap, attributes->o_tensor_uid(), "o"),
            requiredTensorType(tensorMap, attributes->do_tensor_uid(), "dO"),
            requiredTensorType(tensorMap, attributes->dq_tensor_uid(), "dQ"),
            requiredTensorType(tensorMap, attributes->dk_tensor_uid(), "dK"),
            requiredTensorType(tensorMap, attributes->dv_tensor_uid(), "dV"),
            maskUid.has_value() ? requiredTensorType(tensorMap, maskUid.value(), "attn_mask")
                                : DataType::UNSET,
            dBiasUid.has_value() ? requiredTensorType(tensorMap, dBiasUid.value(), "dBias")
                                 : DataType::UNSET,
            node.compute_data_type(),
            optionalTensorType(tensorMap, attributes->sink_token_tensor_uid(), "sink"),
            optionalTensorType(tensorMap, attributes->dsink_token_tensor_uid(), "dSink")};
}

/// Whether every tensor sdpaBwdDataTypes reads is in the map, so a builder can decline a node
/// with a dangling uid instead of throwing.
inline bool sdpaBwdTensorsPresent(
    const hipdnn_flatbuffers_sdk::data_objects::SdpaBackwardAttributes& attributes,
    const TensorAttributeMap& tensorMap)
{
    for(const auto uid : {attributes.q_tensor_uid(),
                          attributes.k_tensor_uid(),
                          attributes.v_tensor_uid(),
                          attributes.o_tensor_uid(),
                          attributes.do_tensor_uid(),
                          attributes.dq_tensor_uid(),
                          attributes.dk_tensor_uid(),
                          attributes.dv_tensor_uid()})
    {
        if(tensorMap.find(uid) == tensorMap.end())
        {
            return false;
        }
    }
    for(const auto& optionalUid : {attributes.attn_mask_tensor_uid(),
                                   attributes.dbias_tensor_uid(),
                                   attributes.sink_token_tensor_uid(),
                                   attributes.dsink_token_tensor_uid()})
    {
        if(optionalUid.has_value() && tensorMap.find(optionalUid.value()) == tensorMap.end())
        {
            return false;
        }
    }
    return true;
}

/// SDPA backward: Q, K, V, O, dO, dQ, dK and dV are each FLOAT, HALF or BFLOAT16, in any
/// combination (the gradients accumulate in FLOAT and convert once at the end); the additive mask
/// is absent or FLOAT, HALF or BFLOAT16, and a bias gradient has the mask's type; the attention
/// sink is absent, FLOAT or Q's type, and the sink gradient is absent or has the sink's type. fp8
/// is left out: the backward node has no descale or scale operands, so fp8 data would be read
/// undecoded.
inline bool acceptsSdpaBwd(const SdpaBwdDataTypes& types)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return isFloatStorageType(types.q) && isFloatStorageType(types.k) && isFloatStorageType(types.v)
           && isFloatStorageType(types.o) && isFloatStorageType(types.dO)
           && isFloatStorageType(types.dQ) && isFloatStorageType(types.dK)
           && isFloatStorageType(types.dV)
           && (types.mask == DataType::UNSET || isSdpaMaskType(types.mask))
           && (types.dBias == DataType::UNSET || types.dBias == types.mask)
           && isSdpaSinkType(types.q, types.sink)
           && (types.dSink == DataType::UNSET
               || (types.sink != DataType::UNSET && types.dSink == types.sink));
}

} // namespace hipdnn_test_sdk::utilities::reference_rules
