/*! \file */
/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "hipsparse.h"

#include <hip/hip_complex.h>
#include <hip/hip_runtime_api.h>
#include <rocsparse/rocsparse.h>

#include "../utility.h"
#include "hipsparse-bfloat16.h"
#include "hipsparse-float16.h"

struct hipsparseSpGEMMDescr
{
    size_t bufferSize1{};
    size_t bufferSize2{};
    size_t bufferSize3{};
    size_t bufferSize4{};
    size_t bufferSize5{};

    void* externalBuffer1{};
    void* externalBuffer2{};
    void* externalBuffer3{};
    void* externalBuffer4{};
    void* externalBuffer5{};
};

hipsparseStatus_t hipsparseSpGEMM_createDescr(hipsparseSpGEMMDescr_t* descr)
{
    if(descr == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    *descr = new hipsparseSpGEMMDescr;
    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseSpGEMM_destroyDescr(hipsparseSpGEMMDescr_t descr)
{
    // Check if info structure has been created
    if(descr != nullptr)
    {
        descr->externalBuffer1 = nullptr;
        descr->externalBuffer2 = nullptr;
        descr->externalBuffer3 = nullptr;
        descr->externalBuffer4 = nullptr;
        descr->externalBuffer5 = nullptr;
        delete descr;
    }

    return HIPSPARSE_STATUS_SUCCESS;
}

namespace hipsparse
{
    static hipsparseStatus_t getIndexTypeSize(hipsparseIndexType_t indexType, size_t& size)
    {
        switch(indexType)
        {
        case HIPSPARSE_INDEX_16U:
        {
            size = sizeof(uint16_t);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIPSPARSE_INDEX_32I:
        {
            size = sizeof(int32_t);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIPSPARSE_INDEX_64I:
        {
            size = sizeof(int64_t);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        }

        size = 0;
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    static float convert_to_float(const void* value, hipDataType dataType)
    {
        if(dataType == HIP_R_16F)
        {
            hipsparseFloat16 f16;
            f16.data = *static_cast<const uint16_t*>(value);
            return hipsparseFloat16::float16_to_float(f16);
        }
        else if(dataType == HIP_R_16BF)
        {
            hipsparseBfloat16 bf16;
            bf16.data = *static_cast<const uint16_t*>(value);
            return hipsparseBfloat16::bfloat16_to_float(bf16);
        }
        return 0.0f;
    }

    static hipsparseStatus_t getDataTypeSize(hipDataType dataType, size_t& size)
    {
        switch(dataType)
        {
        case HIP_R_32F:
        {
            size = sizeof(float);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIP_R_64F:
        {
            size = sizeof(double);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIP_C_32F:
        {
            size = sizeof(hipComplex);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIP_C_64F:
        {
            size = sizeof(hipDoubleComplex);
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIP_R_16F:
        {
            size = 2; // sizeof(float16)
            return HIPSPARSE_STATUS_SUCCESS;
        }
        case HIP_R_16BF:
        {
            size = 2; // sizeof(bfloat16)
            return HIPSPARSE_STATUS_SUCCESS;
        }
        default:
        {
            size = 0;
            return HIPSPARSE_STATUS_INVALID_VALUE;
        }
        }

        size = 0;
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }
}

hipsparseStatus_t hipsparseSpGEMM_workEstimation(hipsparseHandle_t          handle,
                                                 hipsparseOperation_t       opA,
                                                 hipsparseOperation_t       opB,
                                                 const void*                alpha,
                                                 hipsparseConstSpMatDescr_t matA,
                                                 hipsparseConstSpMatDescr_t matB,
                                                 const void*                beta,
                                                 hipsparseSpMatDescr_t      matC,
                                                 hipDataType                computeType,
                                                 hipsparseSpGEMMAlg_t       alg,
                                                 hipsparseSpGEMMDescr_t     spgemmDescr,
                                                 size_t*                    bufferSize1,
                                                 void*                      externalBuffer1)
{
    // Match cusparse error handling

    if(handle == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    rocsparse_operation_ backend_opA{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipOperationToHCCOperation(opA, &backend_opA));

    rocsparse_operation_ backend_opB{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipOperationToHCCOperation(opB, &backend_opB));

    if(alpha == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(beta == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matA == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matB == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matC == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    // Get data stored in C matrix
    int64_t              rowsC, colsC, nnzC;
    void*                csrRowOffsetsC;
    void*                csrColIndC;
    void*                csrValuesC;
    hipsparseIndexType_t csrRowOffsetsTypeC;
    hipsparseIndexType_t csrColIndTypeC;
    hipsparseIndexBase_t idxBaseC;
    hipDataType          csrValueTypeC;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseCsrGet(matC,
                                              &rowsC,
                                              &colsC,
                                              &nnzC,
                                              &csrRowOffsetsC,
                                              &csrColIndC,
                                              &csrValuesC,
                                              &csrRowOffsetsTypeC,
                                              &csrColIndTypeC,
                                              &idxBaseC,
                                              &csrValueTypeC));

    rocsparse_datatype_ backend_value_type_C{};
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparse::hipDataTypeToHCCDataType(csrValueTypeC, &backend_value_type_C));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMDataTypeSupportCheck(csrValueTypeC));

    rocsparse_datatype_ backend_data_type{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipDataTypeToHCCDataType(computeType, &backend_data_type));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMDataTypeSupportCheck(computeType));

    rocsparse_spgemm_alg_ backend_alg{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMAlgToHCCSpGEMMAlg(alg, &backend_alg));

    if(bufferSize1 == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(spgemmDescr == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    size_t csrRowOffsetsTypeSizeC;
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparse::getIndexTypeSize(csrRowOffsetsTypeC, csrRowOffsetsTypeSizeC));

    if(externalBuffer1 == nullptr)
    {
        // Query for required buffer size
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_spgemm((rocsparse_handle)handle,
                                                   backend_opA,
                                                   backend_opB,
                                                   alpha,
                                                   to_rocsparse_const_spmat_descr(matA),
                                                   to_rocsparse_const_spmat_descr(matB),
                                                   nullptr,
                                                   to_rocsparse_const_spmat_descr(matC),
                                                   to_rocsparse_spmat_descr(matC),
                                                   backend_data_type,
                                                   backend_alg,
                                                   rocsparse_spgemm_stage_buffer_size,
                                                   bufferSize1,
                                                   nullptr));

        // Add space for storing matC row ptr array
        *bufferSize1 += ((csrRowOffsetsTypeSizeC * (rowsC + 1) - 1) / 256 + 1) * 256;

        spgemmDescr->bufferSize1 = *bufferSize1;
    }
    else
    {
        spgemmDescr->externalBuffer1 = externalBuffer1;

        void*  csrRowOffsetsCFromBuffer1 = spgemmDescr->externalBuffer1;
        size_t byteOffset1 = ((csrRowOffsetsTypeSizeC * (rowsC + 1) - 1) / 256 + 1) * 256;

        // Temporarily set in C matrix in order to compute C row pointer array (stored in externalBuffer1)
        RETURN_IF_HIPSPARSE_ERROR(
            hipsparseCsrSetPointers(matC, csrRowOffsetsCFromBuffer1, csrColIndC, csrValuesC));

        // Compute number of non-zeros in C matrix
        size_t bufferSize = (spgemmDescr->bufferSize1 - byteOffset1);

        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse_spgemm((rocsparse_handle)handle,
                             backend_opA,
                             backend_opB,
                             alpha,
                             to_rocsparse_const_spmat_descr(matA),
                             to_rocsparse_const_spmat_descr(matB),
                             nullptr,
                             to_rocsparse_const_spmat_descr(matC),
                             to_rocsparse_spmat_descr(matC),
                             backend_data_type,
                             backend_alg,
                             rocsparse_spgemm_stage_nnz,
                             &bufferSize,
                             (static_cast<char*>(spgemmDescr->externalBuffer1) + byteOffset1)));
    }

    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseSpGEMM_compute(hipsparseHandle_t          handle,
                                          hipsparseOperation_t       opA,
                                          hipsparseOperation_t       opB,
                                          const void*                alpha,
                                          hipsparseConstSpMatDescr_t matA,
                                          hipsparseConstSpMatDescr_t matB,
                                          const void*                beta,
                                          hipsparseSpMatDescr_t      matC,
                                          hipDataType                computeType,
                                          hipsparseSpGEMMAlg_t       alg,
                                          hipsparseSpGEMMDescr_t     spgemmDescr,
                                          size_t*                    bufferSize2,
                                          void*                      externalBuffer2)
{

    if(handle == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    rocsparse_operation_ backend_opA{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipOperationToHCCOperation(opA, &backend_opA));

    rocsparse_operation_ backend_opB{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipOperationToHCCOperation(opB, &backend_opB));

    if(alpha == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(beta == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matA == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matB == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matC == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    // Get data stored in C matrix
    int64_t              rowsC, colsC, nnzC;
    void*                csrRowOffsetsC;
    void*                csrColIndC;
    void*                csrValuesC;
    hipsparseIndexType_t csrRowOffsetsTypeC;
    hipsparseIndexType_t csrColIndTypeC;
    hipsparseIndexBase_t idxBaseC;
    hipDataType          csrValueTypeC;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseCsrGet(matC,
                                              &rowsC,
                                              &colsC,
                                              &nnzC,
                                              &csrRowOffsetsC,
                                              &csrColIndC,
                                              &csrValuesC,
                                              &csrRowOffsetsTypeC,
                                              &csrColIndTypeC,
                                              &idxBaseC,
                                              &csrValueTypeC));

    rocsparse_datatype_ backend_value_type_C{};
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparse::hipDataTypeToHCCDataType(csrValueTypeC, &backend_value_type_C));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMDataTypeSupportCheck(csrValueTypeC));

    rocsparse_datatype_ backend_data_type{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipDataTypeToHCCDataType(computeType, &backend_data_type));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMDataTypeSupportCheck(computeType));

    rocsparse_spgemm_alg_ backend_alg{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMAlgToHCCSpGEMMAlg(alg, &backend_alg));

    if(bufferSize2 == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(spgemmDescr == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    size_t csrRowOffsetsTypeSizeC;
    size_t csrColIndTypeSizeC;
    size_t csrValueTypeSizeC;
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparse::getIndexTypeSize(csrRowOffsetsTypeC, csrRowOffsetsTypeSizeC));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::getIndexTypeSize(csrColIndTypeC, csrColIndTypeSizeC));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::getDataTypeSize(csrValueTypeC, csrValueTypeSizeC));

    size_t computeTypeSize;
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::getDataTypeSize(computeType, computeTypeSize));

    if(externalBuffer2 == nullptr)
    {
        *bufferSize2 = 0;

        // Need to store temporary space for C matrix column indices and values arrays
        *bufferSize2 += ((csrColIndTypeSizeC * nnzC - 1) / 256 + 1) * 256;
        *bufferSize2 += ((csrValueTypeSizeC * nnzC - 1) / 256 + 1) * 256;

        // Need to store temporary space for indices array used in hipsparseSpGEMM_copy Axpby
        *bufferSize2 += ((csrColIndTypeSizeC * nnzC - 1) / 256 + 1) * 256;

        // Need to store temporary space for host/device 1 value used in hipsparseSpGEMM_copy Axpby
        *bufferSize2 += ((computeTypeSize - 1) / 256 + 1) * 256;

        spgemmDescr->bufferSize2 = *bufferSize2;
    }
    else
    {
        spgemmDescr->externalBuffer2 = externalBuffer2;

        size_t byteOffset1 = 0;
        size_t byteOffset2 = 0;

        void* csrRowOffsetsCFromBuffer1 = spgemmDescr->externalBuffer1;
        byteOffset1 += ((csrRowOffsetsTypeSizeC * (rowsC + 1) - 1) / 256 + 1) * 256;

        void* csrColIndCFromBuffer2 = spgemmDescr->externalBuffer2;
        byteOffset2 += ((csrColIndTypeSizeC * nnzC - 1) / 256 + 1) * 256;

        void* csrValuesCFromBuffer2
            = (static_cast<char*>(spgemmDescr->externalBuffer2) + byteOffset2);

        // Set pointers (which now point to the external buffers) so that we can perform the computation and have the results
        // temporarily stored in the external buffers. The data will then be copied to the final output arrays in hipsparseSpGEMM_copy.
        RETURN_IF_HIPSPARSE_ERROR(hipsparseCsrSetPointers(
            matC, csrRowOffsetsCFromBuffer1, csrColIndCFromBuffer2, csrValuesCFromBuffer2));

        size_t bufferSize = (spgemmDescr->bufferSize1 - byteOffset1);

        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse_spgemm((rocsparse_handle)handle,
                             backend_opA,
                             backend_opB,
                             alpha,
                             to_rocsparse_const_spmat_descr(matA),
                             to_rocsparse_const_spmat_descr(matB),
                             nullptr,
                             to_rocsparse_const_spmat_descr(matC),
                             to_rocsparse_spmat_descr(matC),
                             backend_data_type,
                             backend_alg,
                             rocsparse_spgemm_stage_compute,
                             &bufferSize,
                             (static_cast<char*>(spgemmDescr->externalBuffer1) + byteOffset1)));

        // Restore matC to the caller's original pointers. The compute above
        // temporarily repointed matC at the internal scratch buffers; if we do
        // not restore them, a subsequent hipsparseSpGEMM_copy would read matC's
        // (scratch) pointers as its destination and copy the scratch buffers
        // onto themselves, leaving the user's C arrays untouched. This is what
        // breaks reusing SpGEMM_compute to recompute C with updated A/B values.
        //
        // Only restore when the caller has already provided C's column index and
        // value arrays. On the first compute pass they are still null because the
        // caller queries nnz and allocates them afterwards; since the descriptor's
        // nnz is now non-zero, calling hipsparseCsrSetPointers with null arrays
        // would return HIPSPARSE_STATUS_INVALID_VALUE.
        if(csrColIndC != nullptr && csrValuesC != nullptr)
        {
            RETURN_IF_HIPSPARSE_ERROR(
                hipsparseCsrSetPointers(matC, csrRowOffsetsC, csrColIndC, csrValuesC));
        }
    }

    return HIPSPARSE_STATUS_SUCCESS;
}

hipsparseStatus_t hipsparseSpGEMM_copy(hipsparseHandle_t          handle,
                                       hipsparseOperation_t       opA,
                                       hipsparseOperation_t       opB,
                                       const void*                alpha,
                                       hipsparseConstSpMatDescr_t matA,
                                       hipsparseConstSpMatDescr_t matB,
                                       const void*                beta,
                                       hipsparseSpMatDescr_t      matC,
                                       hipDataType                computeType,
                                       hipsparseSpGEMMAlg_t       alg,
                                       hipsparseSpGEMMDescr_t     spgemmDescr)
{

    if(handle == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    rocsparse_operation_ backend_opA{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipOperationToHCCOperation(opA, &backend_opA));

    rocsparse_operation_ backend_opB{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipOperationToHCCOperation(opB, &backend_opB));

    if(alpha == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(beta == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matA == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matB == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    if(matC == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    // Get data stored in C matrix
    int64_t              rowsC, colsC, nnzC;
    void*                csrRowOffsetsC;
    void*                csrColIndC;
    void*                csrValuesC;
    hipsparseIndexType_t csrRowOffsetsTypeC;
    hipsparseIndexType_t csrColIndTypeC;
    hipsparseIndexBase_t idxBaseC;
    hipDataType          csrValueTypeC;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseCsrGet(matC,
                                              &rowsC,
                                              &colsC,
                                              &nnzC,
                                              &csrRowOffsetsC,
                                              &csrColIndC,
                                              &csrValuesC,
                                              &csrRowOffsetsTypeC,
                                              &csrColIndTypeC,
                                              &idxBaseC,
                                              &csrValueTypeC));

    // Check the value type of C before anything is copied into C.
    rocsparse_datatype_ backend_value_type_C{};
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparse::hipDataTypeToHCCDataType(csrValueTypeC, &backend_value_type_C));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMDataTypeSupportCheck(csrValueTypeC));

    rocsparse_datatype_ backend_data_type{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipDataTypeToHCCDataType(computeType, &backend_data_type));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMDataTypeSupportCheck(computeType));

    rocsparse_spgemm_alg_ backend_alg{};
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::hipSpGEMMAlgToHCCSpGEMMAlg(alg, &backend_alg));

    if(spgemmDescr == nullptr)
    {
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    // The scalar 1 for the Axpby below is chosen by computeType, but Axpby reads it with the
    // value type of C. A different compute type would make Axpby read the scalar as the wrong
    // type and silently write wrong values into C, so reject it before anything is copied.
    if(computeType != csrValueTypeC)
    {
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    }

    size_t csrRowOffsetsTypeSizeC;
    size_t csrColIndTypeSizeC;
    size_t csrValueTypeSizeC;
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparse::getIndexTypeSize(csrRowOffsetsTypeC, csrRowOffsetsTypeSizeC));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::getIndexTypeSize(csrColIndTypeC, csrColIndTypeSizeC));
    RETURN_IF_HIPSPARSE_ERROR(hipsparse::getDataTypeSize(csrValueTypeC, csrValueTypeSizeC));

    size_t byteOffset2 = 0;

    void* csrRowOffsetsCFromBuffer1 = spgemmDescr->externalBuffer1;
    void* csrColIndCFromBuffer2     = spgemmDescr->externalBuffer2;
    byteOffset2 += ((csrColIndTypeSizeC * nnzC - 1) / 256 + 1) * 256;

    void* csrValuesCFromBuffer2 = (static_cast<char*>(spgemmDescr->externalBuffer2) + byteOffset2);
    byteOffset2 += ((csrValueTypeSizeC * nnzC - 1) / 256 + 1) * 256;

    void* indicesArray = (static_cast<char*>(spgemmDescr->externalBuffer2) + byteOffset2);
    byteOffset2 += ((csrColIndTypeSizeC * nnzC - 1) / 256 + 1) * 256;

    void* device_one = (static_cast<char*>(spgemmDescr->externalBuffer2) + byteOffset2);

    // Get pointer mode
    hipsparsePointerMode_t pointer_mode;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseGetPointerMode(handle, &pointer_mode));

    hipStream_t stream;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseGetStream(handle, &stream));

    float            host_sone = 1.0f;
    double           host_done = 1.0f;
    hipComplex       host_cone = make_hipComplex(1.0f, 0.0f);
    hipDoubleComplex host_zone = make_hipDoubleComplex(1.0, 0.0);

    // For Axpby with float16/bfloat16 data, rocsparse expects float32 scalars.
    // So for HIP_R_16F and HIP_R_16BF, we use host_sone (float) as the "one" scalar.
    // We also need to convert beta from float16/bfloat16 to float.
    float       host_beta_f32  = 0.0f;
    const void* beta_for_axpby = beta;

    if(computeType == HIP_R_16F || computeType == HIP_R_16BF)
    {
        host_beta_f32  = hipsparse::convert_to_float(beta, computeType);
        beta_for_axpby = &host_beta_f32;
    }

    void* one = nullptr;
    if(pointer_mode == HIPSPARSE_POINTER_MODE_HOST)
    {
        if(computeType == HIP_R_32F)
            one = &host_sone;
        if(computeType == HIP_R_64F)
            one = &host_done;
        if(computeType == HIP_C_32F)
            one = &host_cone;
        if(computeType == HIP_C_64F)
            one = &host_zone;
        // For float16 and bfloat16, use float32 scalar (rocsparse_axpby requirement)
        if(computeType == HIP_R_16F || computeType == HIP_R_16BF)
            one = &host_sone;
    }
    else
    {
        if(computeType == HIP_R_32F)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_one, &host_sone, sizeof(float), hipMemcpyHostToDevice, stream));
            one = device_one;
        }
        if(computeType == HIP_R_64F)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_one, &host_done, sizeof(double), hipMemcpyHostToDevice, stream));
            one = device_one;
        }
        if(computeType == HIP_C_32F)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_one, &host_cone, sizeof(hipComplex), hipMemcpyHostToDevice, stream));
            one = device_one;
        }
        if(computeType == HIP_C_64F)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_one, &host_zone, sizeof(hipDoubleComplex), hipMemcpyHostToDevice, stream));
            one = device_one;
        }
        // For float16 and bfloat16, use float32 scalar (rocsparse_axpby requirement)
        if(computeType == HIP_R_16F || computeType == HIP_R_16BF)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_one, &host_sone, sizeof(float), hipMemcpyHostToDevice, stream));
            one = device_one;
            // Also copy beta to device as float
            // Note: For device mode, we need to copy host_beta_f32 to device
            void* device_beta = static_cast<char*>(device_one) + sizeof(float);
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_beta, &host_beta_f32, sizeof(float), hipMemcpyHostToDevice, stream));
            beta_for_axpby = device_beta;
        }
    }

    if(csrColIndTypeC == HIPSPARSE_INDEX_32I)
    {
        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse_set_identity_permutation((rocsparse_handle)handle,
                                               nnzC,
                                               static_cast<int32_t*>(indicesArray),
                                               rocsparse_indextype_i32));
    }
    else if(csrColIndTypeC == HIPSPARSE_INDEX_64I)
    {
        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse_set_identity_permutation((rocsparse_handle)handle,
                                               nnzC,
                                               static_cast<int64_t*>(indicesArray),
                                               rocsparse_indextype_i64));
    }
    else
    {
        return HIPSPARSE_STATUS_NOT_SUPPORTED;
    }

    // Copy data from external1 buffer to row pointer array
    RETURN_IF_HIP_ERROR(hipMemcpyAsync(csrRowOffsetsC,
                                       csrRowOffsetsCFromBuffer1,
                                       csrRowOffsetsTypeSizeC * (rowsC + 1),
                                       hipMemcpyDeviceToDevice,
                                       stream));

    // Copy data from external2 buffer to column indices array
    RETURN_IF_HIP_ERROR(hipMemcpyAsync(csrColIndC,
                                       csrColIndCFromBuffer2,
                                       csrColIndTypeSizeC * nnzC,
                                       hipMemcpyDeviceToDevice,
                                       stream));

    hipsparseConstSpVecDescr_t vecX;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseCreateConstSpVec(&vecX,
                                                        nnzC,
                                                        nnzC,
                                                        indicesArray,
                                                        csrValuesCFromBuffer2,
                                                        csrColIndTypeC,
                                                        HIPSPARSE_INDEX_BASE_ZERO,
                                                        csrValueTypeC));

    hipsparseDnVecDescr_t vecY;
    RETURN_IF_HIPSPARSE_ERROR(hipsparseCreateDnVec(&vecY, nnzC, csrValuesC, csrValueTypeC));

    // Axpby computes: Y = alpha * X + beta * Y
    // What we want to compute: csrValuesC = 1.0 * csrValuesCFromBuffer2 + beta * csrValuesC
    // Note: For float16/bfloat16, we use float32 scalars (rocsparse_axpby requirement)
    RETURN_IF_HIPSPARSE_ERROR(hipsparseAxpby(handle, one, vecX, beta_for_axpby, vecY));

    RETURN_IF_HIPSPARSE_ERROR(hipsparseDestroySpVec(vecX));
    RETURN_IF_HIPSPARSE_ERROR(hipsparseDestroyDnVec(vecY));

    // Finally, update C matrix
    RETURN_IF_HIPSPARSE_ERROR(
        hipsparseCsrSetPointers(matC, csrRowOffsetsC, csrColIndC, csrValuesC));

    return HIPSPARSE_STATUS_SUCCESS;
}
