// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_frontend/attributes/BlockScaleDequantizeAttributes.hpp>
#include <hipdnn_frontend/detail/DescriptorUnpackHelpers.hpp>
#include <memory>
#include <unordered_map>

namespace hipdnn_frontend::detail
{

/// Unpacks a BLOCK_SCALE_DEQUANTIZE operation descriptor into BlockScaleDequantizeAttributes.
/// Reads X, Scale, and Y tensors; block_size; is_negative_scale; compute data type; and name.
[[nodiscard]] inline Error unpackBlockScaleDequantizeOperation(
    hipdnnBackendDescriptor_t opDesc,
    std::unordered_map<int64_t, std::shared_ptr<graph::TensorAttributes>>& tensorMap,
    graph::BlockScaleDequantizeAttributes& attributes)
{
    std::shared_ptr<graph::TensorAttributes> xTensor;
    HIPDNN_CHECK_ERROR(unpackAndRegisterTensor(opDesc,
                                               HIPDNN_ATTR_OPERATION_BLOCK_SCALE_DEQUANTIZE_XDESC,
                                               tensorMap,
                                               xTensor,
                                               "block_scale_dequantize X tensor"));
    attributes.set_x(xTensor);

    std::shared_ptr<graph::TensorAttributes> scaleTensor;
    HIPDNN_CHECK_ERROR(
        unpackAndRegisterTensor(opDesc,
                                HIPDNN_ATTR_OPERATION_BLOCK_SCALE_DEQUANTIZE_SCALE_DESC,
                                tensorMap,
                                scaleTensor,
                                "block_scale_dequantize SCALE tensor"));
    attributes.set_scale(scaleTensor);

    std::shared_ptr<graph::TensorAttributes> yTensor;
    HIPDNN_CHECK_ERROR(unpackAndRegisterTensor(opDesc,
                                               HIPDNN_ATTR_OPERATION_BLOCK_SCALE_DEQUANTIZE_YDESC,
                                               tensorMap,
                                               yTensor,
                                               "block_scale_dequantize Y tensor"));
    attributes.set_y(yTensor);

    std::vector<int32_t> blockSize;
    HIPDNN_CHECK_ERROR(getDescriptorAttrVec(opDesc,
                                            HIPDNN_ATTR_OPERATION_BLOCK_SCALE_DEQUANTIZE_BLOCK_SIZE,
                                            HIPDNN_TYPE_INT32,
                                            blockSize,
                                            "block_scale_dequantize block_size"));
    attributes.set_block_size(blockSize);

    {
        bool isNegativeScale = false;
        HIPDNN_CHECK_ERROR(
            getDescriptorAttrScalar(opDesc,
                                    HIPDNN_ATTR_OPERATION_BLOCK_SCALE_DEQUANTIZE_NEG_SCALE,
                                    HIPDNN_TYPE_BOOLEAN,
                                    isNegativeScale,
                                    "block_scale_dequantize is_negative_scale"));
        attributes.set_is_negative_scale(isNegativeScale);
    }

    auto [dt, dtErr] = unpackGraphDataType(opDesc,
                                           HIPDNN_ATTR_OPERATION_BLOCK_SCALE_DEQUANTIZE_MATH_PREC,
                                           "block_scale_dequantize compute data type");
    if(dtErr.is_bad())
    {
        return dtErr;
    }
    attributes.set_compute_data_type(dt);

    std::string opName;
    HIPDNN_CHECK_ERROR(
        getDescriptorAttrString(opDesc, HIPDNN_ATTR_OPERATION_NAME_EXT, opName, "operation name"));
    attributes.set_name(opName);

    return {};
}

} // namespace hipdnn_frontend::detail
