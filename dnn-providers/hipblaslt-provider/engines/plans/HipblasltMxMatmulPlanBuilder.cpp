// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <string>

#include <hipblaslt/hipblaslt.h>
#include <hipdnn_flatbuffers_sdk/data_objects/block_scale_dequantize_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/matmul_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "HipblasltMxMatmulPlan.hpp"
#include "HipblasltMxMatmulPlanBuilder.hpp"
#include "HipblasltUtils.hpp"
#include "Workarounds.hpp"

namespace hipblaslt_plugin
{
namespace
{

using namespace hipdnn_flatbuffers_sdk::data_objects;

// Extract (deqAttrA, deqAttrB, matmulAttr) from a 3-node dequant+dequant+matmul graph.
// The two BlockScaleDequantize nodes may appear in either order; which one feeds
// matmul input A vs B is resolved by matching each dequant's Y output uid to the
// matmul's a/b input uids.
std::tuple<const BlockScaleDequantizeAttributes&,
           const BlockScaleDequantizeAttributes&,
           const MatmulAttributes&>
    getNodeAttrs(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
{
    if(opGraph.nodeCount() != 3)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul plan builder requires exactly 3 nodes. Graph has "
                + std::to_string(opGraph.nodeCount()) + " nodes");
    }

    // Nodes 0 and 1 must both be BlockScaleDequantize, in either order: the two
    // dequant nodes are independent, so their relative position is not fixed.
    const auto& nodeWrap0 = opGraph.getNodeWrapper(0);
    if(nodeWrap0.attributesType() != NodeAttributes::BlockScaleDequantizeAttributes)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Node 0 must be BlockScaleDequantize. Found: "
                + std::string(toString(nodeWrap0.attributesType())));
    }
    const auto& deq0 = nodeWrap0.attributesAs<BlockScaleDequantizeAttributes>();

    const auto& nodeWrap1 = opGraph.getNodeWrapper(1);
    if(nodeWrap1.attributesType() != NodeAttributes::BlockScaleDequantizeAttributes)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Node 1 must be BlockScaleDequantize. Found: "
                + std::string(toString(nodeWrap1.attributesType())));
    }
    const auto& deq1 = nodeWrap1.attributesAs<BlockScaleDequantizeAttributes>();

    // Node 2 must be Matmul. It depends on both dequant outputs, so in topological
    // order it is always last.
    const auto& nodeWrap2 = opGraph.getNodeWrapper(2);
    if(nodeWrap2.attributesType() != NodeAttributes::MatmulAttributes)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Node 2 must be Matmul. Found: " + std::string(toString(nodeWrap2.attributesType())));
    }
    const auto& matmulAttr = nodeWrap2.attributesAs<MatmulAttributes>();

    // Resolve which dequant feeds matmul input A and which feeds B by matching each
    // dequant's Y output uid against the matmul's a/b input uids.
    const int64_t matmulA = matmulAttr.a_tensor_uid();
    const int64_t matmulB = matmulAttr.b_tensor_uid();

    if(deq0.y_tensor_uid() == matmulA && deq1.y_tensor_uid() == matmulB)
    {
        return {deq0, deq1, matmulAttr};
    }
    if(deq1.y_tensor_uid() == matmulA && deq0.y_tensor_uid() == matmulB)
    {
        return {deq1, deq0, matmulAttr};
    }

    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "Matmul inputs do not match dequantize outputs: "
        "matmulA="
            + std::to_string(matmulA) + " matmulB=" + std::to_string(matmulB)
            + " deq0Y=" + std::to_string(deq0.y_tensor_uid())
            + " deq1Y=" + std::to_string(deq1.y_tensor_uid()));
}

using TensorWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::TensorAttributesWrapper;
using DT = hipdnn_flatbuffers_sdk::data_objects::DataType;

// Our current implementation limitations (distinct from hipBLASLt's own
// restrictions, checked later). A and B are checked independently, so mixed
// pairs (e.g. FP8 OCP + FP4) are accepted here; hipBLASLt's heuristic is the
// final gate on whether a given combination has a kernel.
void checkImplementationLimitations(const TensorWrapper& tXA, const TensorWrapper& tXB)
{
    if(!hipblaslt_utils::isTypeMxOcp(tXA.dataType()))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: A input must be an MX type (FP8 OCP E4M3/E5M2, FP6 E2M3/E3M2, or "
            "FP4 E2M1)");
    }
    if(!hipblaslt_utils::isTypeMxOcp(tXB.dataType()))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: B input must be an MX type (FP8 OCP E4M3/E5M2, FP6 E2M3/E3M2, or "
            "FP4 E2M1)");
    }
}

// Compute data type must be FP32 for every node, mirroring the plain matmul
// builder (see HipblasltMatmulPlanBuilder::checkComputeTypes). Node 2 is the
// matmul; nodes 0 and 1 are the two dequantize nodes (topology already
// validated by getNodeAttrs).
void checkComputeTypes(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph)
{
    constexpr uint32_t MATMUL_IDX = 2;
    if(graph.getNode(MATMUL_IDX).compute_data_type() != DT::FLOAT)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: matmul node compute data type must be float");
    }
    for(const uint32_t idx : {0U, 1U})
    {
        if(graph.getNode(idx).compute_data_type() != graph.getNode(MATMUL_IDX).compute_data_type())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "MX matmul: dequantize node compute data type must equal matmul compute data type");
        }
    }
}

// Validate the virtual/non-virtual contract of the fused graph. The inputs,
// their scales, and the output are real tensors that the plan resolves to
// device buffers at execute time, so they must be non-virtual. The two dequantize
// outputs (Y_A, Y_B) are fused intermediates the MX plan never materializes, so
// they must be virtual.
void checkVirtualTensors(const BlockScaleDequantizeAttributes& deqAttrA,
                         const BlockScaleDequantizeAttributes& deqAttrB,
                         const MatmulAttributes& matmulAttr,
                         const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    const auto requireNonVirtual = [&tensorMap](int64_t uid, const char* name) {
        if(hipblaslt_utils::findTensorAttributes(tensorMap, uid).isVirtual())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string("MX matmul: ") + name
                    + " tensor must be non-virtual (it needs a device buffer)");
        }
    };
    const auto requireVirtual = [&tensorMap](int64_t uid, const char* name) {
        if(!hipblaslt_utils::findTensorAttributes(tensorMap, uid).isVirtual())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string("MX matmul: ") + name
                    + " tensor must be virtual (it is a fused dequantize output)");
        }
    };

    requireNonVirtual(deqAttrA.x_tensor_uid(), "A (MX input)");
    requireNonVirtual(deqAttrB.x_tensor_uid(), "B (MX input)");
    requireNonVirtual(deqAttrA.scale_tensor_uid(), "A scale");
    requireNonVirtual(deqAttrB.scale_tensor_uid(), "B scale");
    requireNonVirtual(matmulAttr.c_tensor_uid(), "matmul output");
    requireVirtual(deqAttrA.y_tensor_uid(), "A dequantize output");
    requireVirtual(deqAttrB.y_tensor_uid(), "B dequantize output");
}

// The plan scales by 2^(scale) only. is_negative_scale selects the reference
// semantics Y = X * 2^(-scale), which the plan does not implement, so either
// dequantize node requesting it is declined.
void checkScaleSign(const BlockScaleDequantizeAttributes& deqAttrA,
                    const BlockScaleDequantizeAttributes& deqAttrB)
{
    PLUGIN_THROW_IF_FALSE(
        !deqAttrA.is_negative_scale(),
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "MX matmul: A dequantize is_negative_scale is not supported (Y = X * 2^(-scale))");
    PLUGIN_THROW_IF_FALSE(
        !deqAttrB.is_negative_scale(),
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "MX matmul: B dequantize is_negative_scale is not supported (Y = X * 2^(-scale))");
}

// Verify the input shapes are consistent with the output. The matmul is
// A[M, K] x B[K, N] = C[M, N], so logically (independent of physical strides):
//   A dims[-2]=M, dims[-1]=K; B dims[-2]=K, dims[-1]=N; C dims[-2]=M, dims[-1]=N.
void checkShapesMatchOutput(const TensorWrapper& tXA,
                            const TensorWrapper& tXB,
                            const TensorWrapper& tC)
{
    const auto& dimsA = tXA.dims();
    const auto& dimsB = tXB.dims();
    const auto& dimsC = tC.dims();

    PLUGIN_THROW_IF_FALSE(
        dimsA.size() >= 2, HIPDNN_PLUGIN_STATUS_BAD_PARAM, "MX matmul: A tensor rank must be >= 2");
    PLUGIN_THROW_IF_FALSE(
        dimsB.size() >= 2, HIPDNN_PLUGIN_STATUS_BAD_PARAM, "MX matmul: B tensor rank must be >= 2");
    PLUGIN_THROW_IF_FALSE(
        dimsC.size() >= 2, HIPDNN_PLUGIN_STATUS_BAD_PARAM, "MX matmul: C tensor rank must be >= 2");

    const int64_t aM = dimsA[dimsA.size() - 2];
    const int64_t aK = dimsA[dimsA.size() - 1];
    const int64_t bK = dimsB[dimsB.size() - 2];
    const int64_t bN = dimsB[dimsB.size() - 1];
    const int64_t cM = dimsC[dimsC.size() - 2];
    const int64_t cN = dimsC[dimsC.size() - 1];

    if(aK != bK)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "MX matmul: A K-dim (" + std::to_string(aK)
                                                           + ") must equal B K-dim ("
                                                           + std::to_string(bK) + ")");
    }
    if(aM != cM)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "MX matmul: A M-dim (" + std::to_string(aM)
                                                           + ") must equal C M-dim ("
                                                           + std::to_string(cM) + ")");
    }
    if(bN != cN)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "MX matmul: B N-dim (" + std::to_string(bN)
                                                           + ") must equal C N-dim ("
                                                           + std::to_string(cN) + ")");
    }
}

// Validate the block-scale tensors. The VEC32_UE8M0 mode stores one UE8M0
// (DataType::FP8_E8M0) value per 32-element block along the operand's K axis, so
// each scale tensor must be FP8_E8M0 and mirror its operand's shape with the K
// axis divided by 32: [M, K/32] for A (K innermost) and [K/32, N] for B (K is the
// second-to-last axis).
void checkScaleTensors(const BlockScaleDequantizeAttributes& deqAttrA,
                       const BlockScaleDequantizeAttributes& deqAttrB,
                       const TensorWrapper& tXA,
                       const TensorWrapper& tXB,
                       const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    const auto tScaleA
        = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrA.scale_tensor_uid());
    const auto tScaleB
        = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrB.scale_tensor_uid());

    if(tScaleA.dataType() != DT::FP8_E8M0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: A scale must be FP8_E8M0 (UE8M0) for VEC32 block scaling");
    }
    if(tScaleB.dataType() != DT::FP8_E8M0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: B scale must be FP8_E8M0 (UE8M0) for VEC32 block scaling");
    }

    // Validate that a scale tensor mirrors its operand's shape with the K axis
    // divided into VEC32_BLOCK_SIZE-wide blocks. kAxisFromEnd is 1 for A (K is the
    // innermost axis) and 2 for B (K is the second-to-last axis). Operand rank
    // (>= 2) is already guaranteed by checkShapesMatchOutput.
    const auto checkScaleShape = [](const TensorWrapper& tOperand,
                                    const TensorWrapper& tScale,
                                    size_t kAxisFromEnd,
                                    const char* operand) {
        const auto& opDims = tOperand.dims();
        const auto& scaleDims = tScale.dims();
        if(scaleDims.size() != opDims.size())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string("MX matmul: ") + operand + " scale rank ("
                    + std::to_string(scaleDims.size()) + ") must equal operand rank ("
                    + std::to_string(opDims.size()) + ")");
        }

        const size_t kIdx = opDims.size() - kAxisFromEnd;
        if(opDims[kIdx] % VEC32_BLOCK_SIZE != 0)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string("MX matmul: ") + operand + " K-dim (" + std::to_string(opDims[kIdx])
                    + ") must be a multiple of " + std::to_string(VEC32_BLOCK_SIZE)
                    + " for VEC32 block scaling");
        }

        for(size_t i = 0; i < opDims.size(); ++i)
        {
            const int64_t expected = (i == kIdx) ? opDims[i] / VEC32_BLOCK_SIZE : opDims[i];
            if(scaleDims[i] != expected)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    std::string("MX matmul: ") + operand + " scale dim[" + std::to_string(i) + "] ("
                        + std::to_string(scaleDims[i]) + ") must equal " + std::to_string(expected)
                        + " (operand shape with the K axis divided by "
                        + std::to_string(VEC32_BLOCK_SIZE) + ")");
            }
        }
    };

    checkScaleShape(tXA, tScaleA, 1, "A");
    checkScaleShape(tXB, tScaleB, 2, "B");
}

// A matrix whose two innermost axes have one contiguous axis (leading batch dims
// are ignored); its rows or columns may be padded.
bool isRowOrColumnMajor(const TensorWrapper& tensor)
{
    const auto& dims = tensor.dims();
    const auto& strides = tensor.strides();
    return dims.size() >= 2 && strides.size() == dims.size()
           && (strides.back() == 1 || strides[strides.size() - 2] == 1);
}

// hipBLASLt's own restrictions for the MX block-scale modes the plan requests
// (VEC32_UE8M0 for natural scales, BLK32_UE8M0_32_8_EXT for the gfx950 Tensile format).
void checkHipblasltConstraints(
    const BlockScaleDequantizeAttributes& deqAttrA,
    const BlockScaleDequantizeAttributes& deqAttrB,
    const TensorWrapper& tXA,
    const TensorWrapper& tXB,
    const TensorWrapper& tC,
    const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    // Output C must be FP32, FP16, or BF16 (the MX output types hipBLASLt supports)
    static constexpr std::array<DT, 3> VALID_OUT_TYPES = {DT::FLOAT, DT::HALF, DT::BFLOAT16};
    if(std::find(VALID_OUT_TYPES.begin(), VALID_OUT_TYPES.end(), tC.dataType())
       == VALID_OUT_TYPES.end())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM, "MX matmul: output C must be FP32, FP16, or BF16");
    }

    // Batch must be 1: hipBLASLt has no batch-stride attribute for the A/B scale
    // pointers to advance per batch, in either scale mode.
    const auto& dimsA = tXA.dims();
    const auto& dimsB = tXB.dims();
    const auto& dimsC = tC.dims();

    const auto checkNoBatch = [](const auto& dims, const char* operand) {
        for(size_t i = 0; i + 2 < dims.size(); ++i)
        {
            if(dims[i] != 1)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    std::string("MX matmul: batch must be 1 (got ") + operand + " batch>1)");
            }
        }
    };
    checkNoBatch(dimsA, "A");
    checkNoBatch(dimsB, "B");
    checkNoBatch(dimsC, "C");

    // Layout: each MX operand must be a row- or column-major matrix and each scale a
    // packed one. Scale order may differ from its operand's order: with natural scales
    // the plan then transposes that scale on the device; with a swizzled format the
    // relayout kernel rewrites every scale. The plan hands C to hipBLASLt as a
    // row-major [M, N] matrix.
    const auto tScaleA
        = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrA.scale_tensor_uid());
    const auto tScaleB
        = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrB.scale_tensor_uid());
    if(!isRowOrColumnMajor(tXA))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: A (MX) must be a row-major (K-contiguous) or column-major "
            "(M-contiguous) matrix");
    }
    if(!isRowOrColumnMajor(tXB))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: B (MX) must be a column-major (K-contiguous) or row-major "
            "(N-contiguous) matrix");
    }
    if(!packedMxOrder(tScaleA, 1).has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: A scale must be a packed row- or column-major [M, K/32] matrix");
    }
    if(!packedMxOrder(tScaleB, 2).has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: B scale must be a packed row- or column-major [K/32, N] matrix");
    }
    if(!isRowOrColumnMajor(tC) || tC.strides().back() != 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: output C must be a row-major [M, N] matrix");
    }
    REJECT_IF_WORKAROUND_ISSUE_14290(tXA, "A");
    REJECT_IF_WORKAROUND_ISSUE_14290(tXB, "B");
    REJECT_IF_WORKAROUND_ISSUE_14290(tC, "output C");

    // Alignment: m % 16 == 0, n % 16 == 0, K % 128 == 0.
    // Logical matmul dims: A[M, K], B[K, N].
    const int64_t matM = dimsA[dimsA.size() - 2];
    const int64_t matK = dimsA[dimsA.size() - 1];
    const int64_t matN = dimsB[dimsB.size() - 1];

    if(matM % 16 != 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: M must be divisible by 16 (M=" + std::to_string(matM) + ")");
    }
    if(matN % 16 != 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: N must be divisible by 16 (N=" + std::to_string(matN) + ")");
    }
    if(matK % 128 != 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "MX matmul: K must be divisible by 128 (K=" + std::to_string(matK) + ")");
    }

    // Inner block_size must be VEC32_BLOCK_SIZE for both scales (VEC32)
    const auto* blockSizeA = deqAttrA.block_size();
    if(blockSizeA == nullptr || blockSizeA->empty() || (*blockSizeA)[0] != VEC32_BLOCK_SIZE)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "MX matmul: A scale block_size[0] must be "
                                                           + std::to_string(VEC32_BLOCK_SIZE)
                                                           + " (VEC32)");
    }
    const auto* blockSizeB = deqAttrB.block_size();
    if(blockSizeB == nullptr || blockSizeB->empty() || (*blockSizeB)[0] != VEC32_BLOCK_SIZE)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       "MX matmul: B scale block_size[0] must be "
                                                           + std::to_string(VEC32_BLOCK_SIZE)
                                                           + " (VEC32)");
    }
}

/// The layout rule of checkMxLayoutForScaleFormat() for the graph's MX inputs xA and xB.
void checkMxLayoutForScaleFormat(const TensorWrapper& tXA,
                                 const TensorWrapper& tXB,
                                 MxScaleFormat scaleFormat)
{
    if(scaleFormat != MxScaleFormat::NATURAL && !mxOperandsKContiguous(tXA, tXB))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            std::string("MX matmul: scale format ") + toString(scaleFormat)
                + " (hipBLASLt Tensile) needs K-contiguous A (row-major) and B (column-major); "
                  "hipBLASLt has no MX kernel for other layouts (#13715)");
    }
}

/// The scale format for this device and the MX inputs xA and xB (see
/// mxScaleFormatFor), checked against their layouts.
MxScaleFormat resolveScaleFormat(const HipdnnEnginePluginHandle& handle,
                                 const TensorWrapper& tXA,
                                 const TensorWrapper& tXB)
{
    const auto scaleFormat = selectMxScaleFormat(handle, tXA, tXB);
    checkMxLayoutForScaleFormat(tXA, tXB, scaleFormat);
    return scaleFormat;
}

/// Run every applicability check in order. Plugin-specific limitations, compute
/// types, and shape consistency are validated first; hipBLASLt's own MX
/// constraints are checked last. The current GPU's ability to run
/// the MX GEMM is the authoritative gate and is enforced later when
/// resolveMxPlanScaleFormat() calls hipblasLtMatmulAlgoGetHeuristic.
void checkConstraints(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const BlockScaleDequantizeAttributes& deqAttrA,
                      const BlockScaleDequantizeAttributes& deqAttrB,
                      const MatmulAttributes& matmulAttr,
                      const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    const auto tXA = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrA.x_tensor_uid());
    const auto tXB = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrB.x_tensor_uid());
    const auto tC = hipblaslt_utils::findTensorAttributes(tensorMap, matmulAttr.c_tensor_uid());

    checkImplementationLimitations(tXA, tXB);
    checkVirtualTensors(deqAttrA, deqAttrB, matmulAttr, tensorMap);
    checkScaleSign(deqAttrA, deqAttrB);
    checkComputeTypes(graph);
    checkShapesMatchOutput(tXA, tXB, tC);
    checkScaleTensors(deqAttrA, deqAttrB, tXA, tXB, tensorMap);
    checkHipblasltConstraints(deqAttrA, deqAttrB, tXA, tXB, tC, tensorMap);
}

MxResolvedPlanConfig
    resolveMxPlanForAttrs(const HipdnnEnginePluginHandle& handle,
                          const BlockScaleDequantizeAttributes& deqAttrA,
                          const BlockScaleDequantizeAttributes& deqAttrB,
                          const MatmulAttributes& matmulAttr,
                          const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap)
{
    const auto tXA = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrA.x_tensor_uid());
    const auto tXB = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrB.x_tensor_uid());
    return resolveMxPlanScaleFormat(
        handle, deqAttrA, deqAttrB, matmulAttr, tensorMap, resolveScaleFormat(handle, tXA, tXB));
}

/// Builds the plan for the resolved scale format. Constructing it runs
/// hipblasLtMatmulAlgoGetHeuristic, the authoritative check that this GPU and
/// hipBLASLt build have an MX GEMM kernel for the problem.
std::unique_ptr<MxMatmulPlan>
    makeMxPlan(const HipdnnEnginePluginHandle& handle,
               const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
{
    auto [deqAttrA, deqAttrB, matmulAttr] = getNodeAttrs(opGraph);
    const auto& tensorMap = opGraph.getTensorMap();
    const auto tXA = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrA.x_tensor_uid());
    const auto tXB = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrB.x_tensor_uid());
    const auto scaleFormat = resolveScaleFormat(handle, tXA, tXB);
    return createMxMatmulPlan(handle, deqAttrA, deqAttrB, matmulAttr, tensorMap, scaleFormat);
}

} // namespace

void checkMxGraphConstraints(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph)
{
    auto [deqAttrA, deqAttrB, matmulAttr] = getNodeAttrs(graph);
    checkConstraints(graph, deqAttrA, deqAttrB, matmulAttr, graph.getTensorMap());
}

void checkMxLayoutForScaleFormat(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                                 MxScaleFormat scaleFormat)
{
    if(scaleFormat == MxScaleFormat::NATURAL)
    {
        return;
    }
    auto [deqAttrA, deqAttrB, matmulAttr] = getNodeAttrs(graph);
    const auto& tensorMap = graph.getTensorMap();
    const auto tXA = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrA.x_tensor_uid());
    const auto tXB = hipblaslt_utils::findTensorAttributes(tensorMap, deqAttrB.x_tensor_uid());
    checkMxLayoutForScaleFormat(tXA, tXB, scaleFormat);
}

bool HipblasltMxMatmulPlanBuilder::isApplicable(
    const HipdnnEnginePluginHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    try
    {
        auto [deqAttrA, deqAttrB, matmulAttr] = getNodeAttrs(opGraph);
        REJECT_IF_WORKAROUND_ISSUE_10811(deqAttrA, deqAttrB, opGraph.getTensorMap());
        checkMxGraphConstraints(opGraph);

        // Graph-property checks above need no device; the arch query comes after them.
        REJECT_IF_WORKAROUND_ISSUE_9962(handle);

        // The scale format depends on the device and the MX input types and layouts,
        // so it is resolved (and the kernel, which queries hipBLASLt, checked) only
        // after the graph-only checks above.
        // No usable kernel -> resolveMxPlanScaleFormat throws -> the graph is reported
        // unsupported here rather than failing later in buildPlan()/execute(). No plan
        // is built here, so nothing is compiled: a relayout compile failure must reach
        // buildPlan() as an error, not "not applicable".
        static_cast<void>(
            resolveMxPlanForAttrs(handle, deqAttrA, deqAttrB, matmulAttr, opGraph.getTensorMap()));
        return true;
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(e.what());
        return false;
    }
}

size_t HipblasltMxMatmulPlanBuilder::getWorkspaceSize(
    const HipdnnEnginePluginHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    auto [deqAttrA, deqAttrB, matmulAttr] = getNodeAttrs(opGraph);
    const auto resolved
        = resolveMxPlanForAttrs(handle, deqAttrA, deqAttrB, matmulAttr, opGraph.getTensorMap());
    const size_t aPrepBytes = mxScalePrepWorkspaceBytes(resolved.aScale.scaleOrder,
                                                        resolved.aScale.operandOrder,
                                                        resolved.scaleFormat,
                                                        resolved.aScale.mn,
                                                        resolved.aScale.kBlocks);
    const size_t bPrepBytes = mxScalePrepWorkspaceBytes(resolved.bScale.scaleOrder,
                                                        resolved.bScale.operandOrder,
                                                        resolved.scaleFormat,
                                                        resolved.bScale.mn,
                                                        resolved.bScale.kBlocks);
    const size_t matmulWorkspaceBytes = resolved.heuristicResult.workspaceSize;
    PLUGIN_THROW_IF_TRUE(aPrepBytes > std::numeric_limits<size_t>::max() - bPrepBytes,
                         HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                         "MX matmul workspace size overflow");
    const size_t scalePrepBytes = aPrepBytes + bPrepBytes;
    PLUGIN_THROW_IF_TRUE(scalePrepBytes > std::numeric_limits<size_t>::max() - matmulWorkspaceBytes,
                         HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                         "MX matmul workspace size overflow");
    return scalePrepBytes + matmulWorkspaceBytes;
}

void HipblasltMxMatmulPlanBuilder::buildPlan(
    const HipdnnEnginePluginHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    HipdnnEnginePluginExecutionContext& executionContext) const
{
    HIPDNN_PLUGIN_LOG_INFO("Building MX matmul plan for graph with " << opGraph.nodeCount()
                                                                     << " nodes");
    executionContext.setPlan(makeMxPlan(handle, opGraph));
}

} // namespace hipblaslt_plugin
