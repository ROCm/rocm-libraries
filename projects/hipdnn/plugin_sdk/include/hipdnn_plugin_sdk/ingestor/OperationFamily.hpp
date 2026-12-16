// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

/// @file OperationFamily.hpp
/// @brief The operation-family vocabulary of the UED `operations` key (RFC 0028 § 2):
/// each opcode and the `NodeAttributes` arm it names, the operation mask of an engine and of a
/// graph, and the any/only test a provider gates an engine with before completing it.
///
/// Depends on the FlatBuffers SDK and the descriptor structs only, so code outside a provider
/// can build the same gate.
namespace hipdnn_plugin_sdk::ingestor
{

/// One opcode of the vocabulary and the `NodeAttributes` arm it maps to.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
struct OperationFamily
{
    std::string_view opcode;
    hipdnn_flatbuffers_sdk::data_objects::NodeAttributes arm;
};

/// The opcode table of RFC 0028 § 2.3, one row per `NodeAttributes` arm in enumerator order
/// (row i names arm i + 1). The opcodes are the `matcher_opcode` names of the op-schema work;
/// `NONE` has none. Adding a `NodeAttributes` arm without a row here fails the static_asserts
/// below.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline constexpr std::array<OperationFamily, 25> OPERATION_FAMILIES{{
    {"batchnorm_inference",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributes},
    {"pointwise", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::PointwiseAttributes},
    {"batchnorm_bwd",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormBackwardAttributes},
    {"batchnorm", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormAttributes},
    {"convolution", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes},
    {"convolution_bwd_data",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes},
    {"convolution_bwd_filter",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes},
    {"batchnorm_inference_variance_ext",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BatchnormInferenceAttributesVarianceExt},
    {"matmul", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MatmulAttributes},
    {"rmsnorm", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormAttributes},
    {"layernorm", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::LayernormAttributes},
    {"sdpa", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::SdpaAttributes},
    {"block_scale_dequantize",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleDequantizeAttributes},
    {"block_scale_quantize",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::BlockScaleQuantizeAttributes},
    {"sdpa_bwd", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::SdpaBackwardAttributes},
    {"custom_op", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::CustomOpAttributes},
    {"rmsnorm_bwd",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::RMSNormBackwardAttributes},
    {"reduction", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ReductionAttributes},
    {"resample", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ResampleFwdAttributes},
    {"layernorm_bwd",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::LayernormBackwardAttributes},
    {"resample_bwd", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ResampleBwdAttributes},
    {"moe_grouped_matmul",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulAttributes},
    {"moe_grouped_matmul_bwd",
     hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MoeGroupedMatmulBwdAttributes},
    {"gdn", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::GdnAttributes},
    {"kda", hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::KdaAttributes},
}};

/// Bits in an OperationMask, one per `NodeAttributes` value.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline constexpr size_t OPERATION_MASK_BITS = 64;

namespace detail
{

inline constexpr size_t MAX_NODE_ATTRIBUTES_ARM
    = static_cast<size_t>(hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::MAX);

/// Whether row i of OPERATION_FAMILIES names arm i + 1, which operationOpcode indexes by.
constexpr bool operationFamiliesFollowTheEnumerators()
{
    for(size_t row = 0; row < OPERATION_FAMILIES.size(); ++row)
    {
        if(static_cast<size_t>(OPERATION_FAMILIES[row].arm) != row + 1)
        {
            return false;
        }
    }
    return true;
}

} // namespace detail

static_assert(detail::MAX_NODE_ATTRIBUTES_ARM < OPERATION_MASK_BITS,
              "every NodeAttributes arm needs a bit in OperationMask; widen OPERATION_MASK_BITS");
static_assert(OPERATION_FAMILIES.size() == detail::MAX_NODE_ATTRIBUTES_ARM,
              "every NodeAttributes arm but NONE needs an opcode in OPERATION_FAMILIES");
static_assert(detail::operationFamiliesFollowTheEnumerators(),
              "OPERATION_FAMILIES rows must follow the NodeAttributes enumerator order");

/// A set of `NodeAttributes` arms, indexed by the enumerator value. Every bit set is the "any"
/// mask: no opcode maps to bit 0 (`NONE`) or to a bit above `NodeAttributes::MAX`, so no tag
/// produces it.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
using OperationMask = std::bitset<OPERATION_MASK_BITS>;

/// The arm @p opcode names, or nullopt for a string outside the vocabulary. Exact and
/// case-sensitive, as the vocabulary is.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline std::optional<hipdnn_flatbuffers_sdk::data_objects::NodeAttributes>
    findOperationArm(std::string_view opcode)
{
    for(const auto& family : OPERATION_FAMILIES)
    {
        if(family.opcode == opcode)
        {
            return family.arm;
        }
    }
    return std::nullopt;
}

/// The opcode of @p arm, or an empty view for `NONE` and for an arm outside the table.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline std::string_view operationOpcode(hipdnn_flatbuffers_sdk::data_objects::NodeAttributes arm)
{
    const auto value = static_cast<size_t>(arm);
    if(value == 0 || value > OPERATION_FAMILIES.size())
    {
        return {};
    }
    return OPERATION_FAMILIES[value - 1].opcode;
}

/// The arms @p engine names in `operations`; the "any" mask when it names none, so an untagged
/// engine is considered for every graph.
///
/// @throws std::invalid_argument if an entry is not an opcode. The loader refuses such a UED,
/// so only a descriptor built by hand can carry one.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline OperationMask engineOperationMask(const EngineDescriptor& engine)
{
    if(engine.operations.empty())
    {
        return OperationMask{}.set();
    }
    OperationMask mask;
    for(const auto& opcode : engine.operations)
    {
        const auto arm = findOperationArm(opcode);
        if(!arm)
        {
            throw std::invalid_argument("engine '" + engine.name + "' names unknown operation '"
                                        + opcode + "'");
        }
        mask.set(static_cast<size_t>(*arm));
    }
    return mask;
}

/// The arms of every node of @p graph, read from `attributes_type()` in one pass. A node whose
/// arm is `NONE` or above `NodeAttributes::MAX` makes it the "any" mask, so every tagged engine
/// decides for itself; no shift by such a value is taken.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline OperationMask
    graphOperationMask(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph)
{
    OperationMask mask;
    const auto count = graph.nodeCount();
    for(uint32_t index = 0; index < count; ++index)
    {
        const auto arm = static_cast<size_t>(graph.getNode(index).attributes_type());
        if(arm == 0 || arm > detail::MAX_NODE_ATTRIBUTES_ARM)
        {
            return OperationMask{}.set();
        }
        mask.set(arm);
    }
    return mask;
}

namespace detail
{

/// Whether @p engineMask is untagged or shares an arm with @p graphMask: the `ANY` arm of
/// @ref considered. It ignores `operations_match`, so it is not a gate on its own.
inline bool intersects(const OperationMask& engineMask, const OperationMask& graphMask)
{
    return engineMask.all() || (engineMask & graphMask).any();
}

} // namespace detail

/// Whether an engine of @p engineMask, matching by @p match, is considered for a graph of
/// @p graphMask; the single gate a provider applies before completing an engine. An untagged
/// engine always is. `ANY` requires the engine and the graph to share an arm. `ONLY` requires
/// every arm of the graph in the engine's mask and a graph with at least one arm; a graph
/// holding an arm this build cannot classify (the "any" mask) keeps the engine, so its own
/// matcher decides.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
inline bool considered(const OperationMask& engineMask,
                       OperationsMatch match,
                       const OperationMask& graphMask)
{
    if(engineMask.all())
    {
        return true;
    }
    if(match == OperationsMatch::ANY)
    {
        return detail::intersects(engineMask, graphMask);
    }
    if(graphMask.all())
    {
        return true;
    }
    return graphMask.any() && (graphMask & ~engineMask).none();
}

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
