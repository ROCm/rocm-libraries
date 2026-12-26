/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#pragma once

// Include after ../utility.h, which has no include guard.

#include "hipsparse.h"

#include <hip/hip_complex.h>
#include <hip/hip_runtime_api.h>

#include "hipsparse-bfloat16.h"
#include "hipsparse-float16.h"

namespace hipsparse
{
    // The scalars of the Axpby that SpGEMM_copy and SpGEMMreuse_compute use to compute
    // C := 1 * C_tmp + beta * C. They must outlive that Axpby call.
    struct spgemm_axpby_scalars_t
    {
        float            s_one = 1.0f;
        double           d_one = 1.0;
        hipComplex       c_one = make_hipComplex(1.0f, 0.0f);
        hipDoubleComplex z_one = make_hipDoubleComplex(1.0, 0.0);
        float            beta_f32{};
        const void*      one{};
        const void*      beta{};
    };

    // Sets s.one and s.beta in the pointer mode of the handle. rocsparse_axpby takes float
    // scalars for f16/bf16 data, so beta is converted, after a copy to the host if it is in
    // device memory. device_slot is device memory for two floats or one value of computeType.
    inline hipsparseStatus_t prepareSpGEMMAxpbyScalars(hipsparseHandle_t       handle,
                                                       hipDataType             computeType,
                                                       const void*             beta,
                                                       void*                   device_slot,
                                                       spgemm_axpby_scalars_t& s)
    {
        hipsparsePointerMode_t pointer_mode;
        RETURN_IF_HIPSPARSE_ERROR(hipsparseGetPointerMode(handle, &pointer_mode));
        hipStream_t stream;
        RETURN_IF_HIPSPARSE_ERROR(hipsparseGetStream(handle, &stream));

        const void* host_one;
        size_t      one_size;
        switch(computeType)
        {
        case HIP_R_16F:
        case HIP_R_16BF:
        case HIP_R_32F:
            host_one = &s.s_one;
            one_size = sizeof(float);
            break;
        case HIP_R_64F:
            host_one = &s.d_one;
            one_size = sizeof(double);
            break;
        case HIP_C_32F:
            host_one = &s.c_one;
            one_size = sizeof(hipComplex);
            break;
        case HIP_C_64F:
            host_one = &s.z_one;
            one_size = sizeof(hipDoubleComplex);
            break;
        default:
            return HIPSPARSE_STATUS_NOT_SUPPORTED;
        }

        const bool half      = (computeType == HIP_R_16F || computeType == HIP_R_16BF);
        const bool host_mode = (pointer_mode == HIPSPARSE_POINTER_MODE_HOST);
        s.beta               = beta;
        if(half)
        {
            uint16_t bits;
            if(host_mode)
            {
                bits = *static_cast<const uint16_t*>(beta);
            }
            else
            {
                RETURN_IF_HIP_ERROR(
                    hipMemcpyAsync(&bits, beta, sizeof(bits), hipMemcpyDeviceToHost, stream));
                RETURN_IF_HIP_ERROR(hipStreamSynchronize(stream));
            }
            if(computeType == HIP_R_16F)
            {
                hipsparseFloat16 v;
                v.data     = bits;
                s.beta_f32 = hipsparseFloat16::float16_to_float(v);
            }
            else
            {
                hipsparseBfloat16 v;
                v.data     = bits;
                s.beta_f32 = hipsparseBfloat16::bfloat16_to_float(v);
            }
            s.beta = &s.beta_f32;
        }

        if(host_mode)
        {
            s.one = host_one;
            return HIPSPARSE_STATUS_SUCCESS;
        }

        RETURN_IF_HIP_ERROR(
            hipMemcpyAsync(device_slot, host_one, one_size, hipMemcpyHostToDevice, stream));
        s.one = device_slot;
        if(half)
        {
            void* device_beta = static_cast<char*>(device_slot) + sizeof(float);
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(
                device_beta, &s.beta_f32, sizeof(float), hipMemcpyHostToDevice, stream));
            s.beta = device_beta;
        }
        return HIPSPARSE_STATUS_SUCCESS;
    }
}
