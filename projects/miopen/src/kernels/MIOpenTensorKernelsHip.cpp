/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2023-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#ifndef MIOPEN_HIP_RUNTIME_COMPILE
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif

#include "miopen_cstdint.hpp"

#ifdef MIOPEN_TENSOR_BF16
#include "bfloat16_dev.hpp"
using TensorScalar = float;
#else
using TensorScalar = MIOPEN_TYPE;
#endif

template <typename T>
__device__ T miopenAdd(T a, T b)
{
    return a + b;
}

template <typename T>
__device__ T miopenMul(T a, T b)
{
    return a * b;
}

template <typename T>
__device__ T miopenMax(T a, T b)
{
    return ((a > b) ? a : b);
}

template <typename T>
__device__ T miopenMin(T a, T b)
{
    return ((a < b) ? a : b);
}

#if defined(USE_1D_TENSOR_GENERIC) || defined(USE_2D_TENSOR_GENERIC) || \
    defined(USE_3D_TENSOR_GENERIC)
static __device__ MIOPEN_TYPE ApplyTensorOp(MIOPEN_TYPE a,
                                            MIOPEN_TYPE b,
                                            const MIOPEN_TYPE* c,
                                            TensorScalar alpha0,
                                            TensorScalar alpha1,
                                            TensorScalar beta,
                                            bool use_beta)
{
#ifdef MIOPEN_TENSOR_BF16
    const auto result =
        MIOPEN_TENSOR_OP(bfloat16_to_float(a) * alpha0, bfloat16_to_float(b) * alpha1);
    return float_to_bfloat16(use_beta ? result + bfloat16_to_float(*c) * beta : result);
#else
    const auto result = MIOPEN_TENSOR_OP(a * alpha0, b * alpha1);
    return use_beta ? result + *c * beta : result;
#endif
}
#endif

#ifdef USE_1D_TENSOR_GENERIC
// N
extern "C" __global__ void Op1dTensorGeneric(const MIOPEN_TYPE* a,
                                             const MIOPEN_TYPE* b,
                                             MIOPEN_TYPE* c,
                                             const uint64_t Aoffset,
                                             const uint64_t Boffset,
                                             const uint64_t Coffset,
                                             const DIM_TYPE a_nstride,
                                             const DIM_TYPE b_nstride,
                                             const DIM_TYPE c_nstride,
                                             const TensorScalar alpha0,
                                             const TensorScalar alpha1,
                                             const TensorScalar beta,
                                             const DIM_TYPE total_work,
                                             const bool use_beta)
{
    const MIOPEN_TYPE* a_off = a + Aoffset;
    const MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off       = c + Coffset;

    const auto gid = blockIdx.x * blockDim.x + threadIdx.x;
    auto a_ptr     = a_off + gid * a_nstride;
    auto b_ptr     = b_off + gid * b_nstride;
    auto c_ptr     = c_off + gid * c_nstride;

    const auto step   = gridDim.x * blockDim.x;
    const auto a_step = step * a_nstride;
    const auto b_step = step * b_nstride;
    const auto c_step = step * c_nstride;

    const auto c_end = c_off + total_work * c_nstride;
    while(c_ptr < c_end)
    {
        c_ptr[0] = ApplyTensorOp(a_ptr[0], b_ptr[0], c_ptr, alpha0, alpha1, beta, use_beta);

        a_ptr += a_step;
        b_ptr += b_step;
        c_ptr += c_step;
    }
}

#endif

#ifdef USE_2D_TENSOR_GENERIC
// NC
extern "C" __global__ void Op2dTensorGeneric(const MIOPEN_TYPE* a,
                                             const MIOPEN_TYPE* b,
                                             MIOPEN_TYPE* c,
                                             const uint64_t Aoffset,
                                             const uint64_t Boffset,
                                             const uint64_t Coffset,
                                             const DIM_TYPE b_c,
                                             const DIM_TYPE c_c,
                                             const DIM_TYPE a_nstride,
                                             const DIM_TYPE a_cstride,
                                             const DIM_TYPE b_nstride,
                                             const DIM_TYPE b_cstride,
                                             const DIM_TYPE c_nstride,
                                             const DIM_TYPE c_cstride,
                                             const TensorScalar alpha0,
                                             const TensorScalar alpha1,
                                             const TensorScalar beta,
                                             const DIM_TYPE total_work,
                                             const bool use_beta)
{
    const MIOPEN_TYPE* a_off = a + Aoffset;
    const MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off       = c + Coffset;

    // Kernel arguments can fit in DIM_TYPE even when their products or grid-stride indices do not.
    const uint64_t step = uint64_t{gridDim.x} * blockDim.x;
    const uint64_t end  = uint64_t{total_work} * c_c;
    for(uint64_t gid = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; gid < end; gid += step)
    {
        const auto n      = gid / c_c;
        const auto ch     = gid % c_c;
        const auto* a_ptr = a_off + n * a_nstride + ch * a_cstride;
        const auto* b_ptr = b_off + (gid / b_c) * b_nstride + (gid % b_c) * b_cstride;
        auto* c_ptr       = c_off + n * c_nstride + ch * c_cstride;
        *c_ptr            = ApplyTensorOp(*b_ptr, *a_ptr, c_ptr, alpha1, alpha0, beta, use_beta);
    }
}

#endif

#ifdef USE_2D_TENSOR_SQUASH
extern "C" __global__ void Op2dTensorSquash(const MIOPEN_TYPE* a,
                                            const MIOPEN_TYPE* b,
                                            const DIM_TYPE b_c,
                                            const DIM_TYPE b_nstride,
                                            MIOPEN_TYPE* c,
                                            const MIOPEN_TYPE alpha0,
                                            const MIOPEN_TYPE alpha1,
                                            const MIOPEN_TYPE beta,
                                            const int64_t Aoffset,
                                            const int64_t Boffset,
                                            const int64_t Coffset,
                                            const int64_t total_work,
                                            const int use_apl0,
                                            const int use_apl1,
                                            const int use_bet)
{
    MIOPEN_TYPE a_dat[RD_BLCK];
    MIOPEN_TYPE b_dat1[RD_BLCK];
    MIOPEN_TYPE b_dat2[RD_BLCK];
    MIOPEN_TYPE b_dat3[RD_BLCK];
    MIOPEN_TYPE b_dat4[RD_BLCK];
    MIOPEN_TYPE b_dat5[RD_BLCK];
    MIOPEN_TYPE b_dat6[RD_BLCK];
    MIOPEN_TYPE b_dat7[RD_BLCK];
    MIOPEN_TYPE b_dat8[RD_BLCK];
    MIOPEN_TYPE b_dat9[RD_BLCK];
    MIOPEN_TYPE b_dat10[RD_BLCK];
    MIOPEN_TYPE b_dat11[RD_BLCK];
    MIOPEN_TYPE b_dat12[RD_BLCK];
    MIOPEN_TYPE b_dat13[RD_BLCK];
    MIOPEN_TYPE b_dat14[RD_BLCK];
    MIOPEN_TYPE b_dat15[RD_BLCK];
    MIOPEN_TYPE b_dat16[RD_BLCK];
    MIOPEN_TYPE c_dat[RD_BLCK];
    DIM_TYPE g_RD_BLCK;

    for(int i = 0; i < RD_BLCK; ++i)
    {
        b_dat1[i]  = (MIOPEN_TYPE)0;
        b_dat2[i]  = (MIOPEN_TYPE)0;
        b_dat3[i]  = (MIOPEN_TYPE)0;
        b_dat4[i]  = (MIOPEN_TYPE)0;
        b_dat5[i]  = (MIOPEN_TYPE)0;
        b_dat6[i]  = (MIOPEN_TYPE)0;
        b_dat7[i]  = (MIOPEN_TYPE)0;
        b_dat8[i]  = (MIOPEN_TYPE)0;
        b_dat9[i]  = (MIOPEN_TYPE)0;
        b_dat10[i] = (MIOPEN_TYPE)0;
        b_dat11[i] = (MIOPEN_TYPE)0;
        b_dat12[i] = (MIOPEN_TYPE)0;
        b_dat13[i] = (MIOPEN_TYPE)0;
        b_dat14[i] = (MIOPEN_TYPE)0;
        b_dat15[i] = (MIOPEN_TYPE)0;
        b_dat16[i] = (MIOPEN_TYPE)0;
    }

    const DIM_TYPE gid_        = blockIdx.x * blockDim.x + threadIdx.x;
    const DIM_TYPE global_size = gridDim.x * blockDim.x;
    for(DIM_TYPE gid = gid_; gid < total_work; gid += global_size)
    {
        for(int i = 0; i < RD_BLCK; ++i)
        {
            a_dat[i] = (MIOPEN_TYPE)0;
            c_dat[i] = (MIOPEN_TYPE)0;
        }

        DIM_TYPE io_index = gid * RD_BLCK;
        if(use_apl0 == 1)
        {
            *((READ_TYPE*)a_dat) = *((const READ_TYPE*)(a + Aoffset + io_index));
            for(int i = 0; i < RD_BLCK; ++i)
            {
                a_dat[i] *= alpha0;
            }
        }

        if(use_bet == 1)
        {
            *((READ_TYPE*)c_dat) = *((const READ_TYPE*)(c + Coffset + io_index));
            for(int i = 0; i < RD_BLCK; ++i)
            {
                c_dat[i] *= beta;
            }
        }

        g_RD_BLCK = gid * RD_BLCK;
        if(use_apl1 == 1)
        {
            for(int bid = 0; bid < ((b_c / 16) * 16); bid += 16)
            {

                DIM_TYPE b_index1      = (bid * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index2      = ((bid + 1) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index3      = ((bid + 2) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index4      = ((bid + 3) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index5      = ((bid + 4) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index6      = ((bid + 5) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index7      = ((bid + 6) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index8      = ((bid + 7) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index9      = ((bid + 8) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index10     = ((bid + 9) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index11     = ((bid + 10) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index12     = ((bid + 11) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index13     = ((bid + 12) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index14     = ((bid + 13) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index15     = ((bid + 14) * b_nstride) + g_RD_BLCK;
                DIM_TYPE b_index16     = ((bid + 15) * b_nstride) + g_RD_BLCK;
                *((READ_TYPE*)b_dat1)  = *((const READ_TYPE*)(b + Boffset + b_index1));
                *((READ_TYPE*)b_dat2)  = *((const READ_TYPE*)(b + Boffset + b_index2));
                *((READ_TYPE*)b_dat3)  = *((const READ_TYPE*)(b + Boffset + b_index3));
                *((READ_TYPE*)b_dat4)  = *((const READ_TYPE*)(b + Boffset + b_index4));
                *((READ_TYPE*)b_dat5)  = *((const READ_TYPE*)(b + Boffset + b_index5));
                *((READ_TYPE*)b_dat6)  = *((const READ_TYPE*)(b + Boffset + b_index6));
                *((READ_TYPE*)b_dat7)  = *((const READ_TYPE*)(b + Boffset + b_index7));
                *((READ_TYPE*)b_dat8)  = *((const READ_TYPE*)(b + Boffset + b_index8));
                *((READ_TYPE*)b_dat9)  = *((const READ_TYPE*)(b + Boffset + b_index9));
                *((READ_TYPE*)b_dat10) = *((const READ_TYPE*)(b + Boffset + b_index10));
                *((READ_TYPE*)b_dat11) = *((const READ_TYPE*)(b + Boffset + b_index11));
                *((READ_TYPE*)b_dat12) = *((const READ_TYPE*)(b + Boffset + b_index12));
                *((READ_TYPE*)b_dat13) = *((const READ_TYPE*)(b + Boffset + b_index13));
                *((READ_TYPE*)b_dat14) = *((const READ_TYPE*)(b + Boffset + b_index14));
                *((READ_TYPE*)b_dat15) = *((const READ_TYPE*)(b + Boffset + b_index15));
                *((READ_TYPE*)b_dat16) = *((const READ_TYPE*)(b + Boffset + b_index16));

                for(int i = 0; i < RD_BLCK; ++i)
                {
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat1[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat2[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat3[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat4[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat5[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat6[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat7[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat8[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat9[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat10[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat11[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat12[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat13[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat14[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat15[i] * alpha1);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat16[i] * alpha1);
                }
            }
            for(int bid = ((b_c / 16) * 16); bid < b_c; bid++)
            {
                DIM_TYPE b_index      = bid * b_nstride + g_RD_BLCK;
                *((READ_TYPE*)b_dat1) = *((const READ_TYPE*)(b + Boffset + b_index));

                for(int i = 0; i < RD_BLCK; ++i)
                {
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], b_dat1[i] * alpha1);
                }
            }
        }
        else
        {
            for(int bid = 0; bid < ((b_c / 16) * 16); bid += 16)
            {
                for(int i = 0; i < RD_BLCK; ++i)
                {
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                }
            }
            for(int bid = ((b_c / 16) * 16); bid < b_c; bid++)
            {
                for(int i = 0; i < RD_BLCK; ++i)
                {
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i], (MIOPEN_TYPE)0);
                }
            }
        }
        *((READ_TYPE*)(c + Coffset + io_index)) = *((READ_TYPE*)c_dat);
    }
}
#endif

#ifdef USE_3D_TENSOR_GENERIC
// NCH
extern "C" __global__ void Op3dTensorGeneric(const MIOPEN_TYPE* a,
                                             const MIOPEN_TYPE* b,
                                             MIOPEN_TYPE* c,
                                             const uint64_t Aoffset,
                                             const uint64_t Boffset,
                                             const uint64_t Coffset,
                                             const DIM_TYPE b_c,
                                             const DIM_TYPE b_h,
                                             const DIM_TYPE c_c,
                                             const DIM_TYPE c_h,
                                             const DIM_TYPE a_nstride,
                                             const DIM_TYPE a_cstride,
                                             const DIM_TYPE a_hstride,
                                             const DIM_TYPE b_nstride,
                                             const DIM_TYPE b_cstride,
                                             const DIM_TYPE b_hstride,
                                             const DIM_TYPE c_nstride,
                                             const DIM_TYPE c_cstride,
                                             const DIM_TYPE c_hstride,
                                             const TensorScalar alpha0,
                                             const TensorScalar alpha1,
                                             const TensorScalar beta,
                                             const DIM_TYPE total_work,
                                             const bool use_beta)
{
    const MIOPEN_TYPE* a_off = a + Aoffset;
    const MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off       = c + Coffset;

    // Widen before forming the plane sizes, even for the narrow kernel argument ABI.
    const uint64_t c_plane = uint64_t{c_c} * c_h;
    const uint64_t b_plane = uint64_t{b_c} * b_h;
    const uint64_t step    = uint64_t{gridDim.x} * blockDim.x;
    const uint64_t end     = total_work * c_plane;
    for(uint64_t gid = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; gid < end; gid += step)
    {
        const auto n      = gid / c_plane;
        const auto ch     = (gid / c_h) % c_c;
        const auto h      = gid % c_h;
        const auto* a_ptr = a_off + n * a_nstride + ch * a_cstride + h * a_hstride;
        const auto* b_ptr = b_off + (gid / b_plane) * b_nstride + ((gid / b_h) % b_c) * b_cstride +
                            (gid % b_h) * b_hstride;
        auto* c_ptr = c_off + n * c_nstride + ch * c_cstride + h * c_hstride;
        *c_ptr      = ApplyTensorOp(*b_ptr, *a_ptr, c_ptr, alpha1, alpha0, beta, use_beta);
    }
}

#endif

#ifdef USE_4D_TENSOR_GENERIC
// NCHW
extern "C" __global__ void Op4dTensorGeneric(MIOPEN_TYPE* a,
                                             const DIM_TYPE a_nstride,
                                             const DIM_TYPE a_cstride,
                                             const DIM_TYPE a_hstride,
                                             MIOPEN_TYPE* b,
                                             const DIM_TYPE b_c,
                                             const DIM_TYPE b_h,
                                             const DIM_TYPE b_w,
                                             const DIM_TYPE b_nstride,
                                             const DIM_TYPE b_cstride,
                                             const DIM_TYPE b_hstride,
                                             MIOPEN_TYPE* c,
                                             const DIM_TYPE c_c,
                                             const DIM_TYPE c_h,
                                             const DIM_TYPE c_w,
                                             const DIM_TYPE c_nstride,
                                             const DIM_TYPE c_cstride,
                                             const DIM_TYPE c_hstride,
                                             const MIOPEN_TYPE alpha0,
                                             const MIOPEN_TYPE alpha1,
                                             const MIOPEN_TYPE beta,
                                             const unsigned int bitmap,
                                             const DIM_TYPE work_per_wg,
                                             const int64_t Aoffset,
                                             const int64_t Boffset,
                                             const int64_t Coffset,
                                             const DIM_TYPE num_wg)
{
    DIM_TYPE gid = blockIdx.x;

    MIOPEN_TYPE* a_off = a + Aoffset;
    MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off = c + Coffset;

// MIOPEN_TYPE operand = b[gid + Boffset];
// num_wg: the number of workgroups should be launched
// MAX_NUM_WG: the maximum number of workgroups actually launched
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
    if(beta == static_cast<MIOPEN_TYPE>(0))
#pragma clang diagnostic pop
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            DIM_TYPE o_h_div = (bitmap & (1 << 0)) ? 1 : c_w;
            DIM_TYPE o_c_div = o_h_div * ((bitmap & (1 << 1)) ? 1 : c_h);
            DIM_TYPE o_n_div = o_c_div * ((bitmap & (1 << 2)) ? 1 : c_c);

            DIM_TYPE o_w_gid_off = gid % b_w;
            DIM_TYPE o_h_gid_off = (gid / b_w) % b_h;
            DIM_TYPE o_c_gid_off = (gid / b_w / b_h) % b_c;
            DIM_TYPE o_n_gid_off = (gid / b_w / b_h) / b_c;

            DIM_TYPE bindex = o_n_gid_off * b_nstride + o_c_gid_off * b_cstride +
                              o_h_gid_off * b_hstride + o_w_gid_off;
            MIOPEN_TYPE operand = b_off[bindex] * alpha1;

            while(lid < work_per_wg)
            {
                DIM_TYPE o_w = (bitmap & (1 << 0)) ? o_w_gid_off : lid % c_w;
                DIM_TYPE o_h = (bitmap & (1 << 1)) ? o_h_gid_off : (lid / o_h_div) % c_h;
                DIM_TYPE o_c = (bitmap & (1 << 2)) ? o_c_gid_off : (lid / o_c_div) % c_c;
                DIM_TYPE o_n = (bitmap & (1 << 3)) ? o_n_gid_off : lid / o_n_div;

                DIM_TYPE aindex = o_n * a_nstride + o_c * a_cstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex = o_n * c_nstride + o_c * c_cstride + o_h * c_hstride + o_w;
                c_off[cindex]   = MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand);

                lid += blockDim.x;
            }
        }
    }
    else
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            DIM_TYPE o_h_div = (bitmap & (1 << 0)) ? 1 : c_w;
            DIM_TYPE o_c_div = o_h_div * ((bitmap & (1 << 1)) ? 1 : c_h);
            DIM_TYPE o_n_div = o_c_div * ((bitmap & (1 << 2)) ? 1 : c_c);

            DIM_TYPE o_w_gid_off = gid % b_w;
            DIM_TYPE o_h_gid_off = (gid / b_w) % b_h;
            DIM_TYPE o_c_gid_off = (gid / b_w / b_h) % b_c;
            DIM_TYPE o_n_gid_off = (gid / b_w / b_h) / b_c;

            DIM_TYPE bindex = o_n_gid_off * b_nstride + o_c_gid_off * b_cstride +
                              o_h_gid_off * b_hstride + o_w_gid_off;
            MIOPEN_TYPE operand = b_off[bindex] * alpha1;

            while(lid < work_per_wg)
            {
                DIM_TYPE o_w = (bitmap & (1 << 0)) ? o_w_gid_off : lid % c_w;
                DIM_TYPE o_h = (bitmap & (1 << 1)) ? o_h_gid_off : (lid / o_h_div) % c_h;
                DIM_TYPE o_c = (bitmap & (1 << 2)) ? o_c_gid_off : (lid / o_c_div) % c_c;
                DIM_TYPE o_n = (bitmap & (1 << 3)) ? o_n_gid_off : lid / o_n_div;

                DIM_TYPE aindex = o_n * a_nstride + o_c * a_cstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex = o_n * c_nstride + o_c * c_cstride + o_h * c_hstride + o_w;
                c_off[cindex] =
                    MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand) + beta * c_off[cindex];

                lid += blockDim.x;
            }
        }
    }
}
#endif

#ifdef USE_4D_TENSOR_LITE
extern "C" __global__ void Op4dTensorLite(const MIOPEN_TYPE* a,
                                          const MIOPEN_TYPE* b,
                                          MIOPEN_TYPE* c,
                                          const MIOPEN_TYPE alpha0,
                                          const MIOPEN_TYPE alpha1,
                                          const MIOPEN_TYPE beta,
                                          const int64_t Aoffset,
                                          const int64_t Boffset,
                                          const int64_t Coffset,
                                          const int64_t total_work,
                                          const int use_beta)
{
    DIM_TYPE gid0        = blockIdx.x * blockDim.x + threadIdx.x;
    DIM_TYPE global_size = gridDim.x * blockDim.x;

    MIOPEN_TYPE a_dat[RD_BLCK];
    MIOPEN_TYPE b_dat[RD_BLCK];
    MIOPEN_TYPE c_dat[RD_BLCK];

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
    if(beta == static_cast<MIOPEN_TYPE>(0))
#pragma clang diagnostic pop
    {
        for(; gid0 < total_work; gid0 += global_size)
        {
            DIM_TYPE index = gid0 * RD_BLCK;

            for(int i = 0; i < RD_BLCK; ++i)
            {
                c_dat[i] = static_cast<MIOPEN_TYPE>(0);
            }

            *(reinterpret_cast<READ_TYPE*>(a_dat)) =
                *(reinterpret_cast<const READ_TYPE*>(a + index + Aoffset));
            *(reinterpret_cast<READ_TYPE*>(b_dat)) =
                *(reinterpret_cast<const READ_TYPE*>(b + index + Boffset));
            if(use_beta == 1)
            {
                *(reinterpret_cast<READ_TYPE*>(c_dat)) =
                    *(reinterpret_cast<const READ_TYPE*>(c + index + Coffset));
            }

            for(int i = 0; i < RD_BLCK; ++i)
            {
                if(use_beta == 1)
                {
                    c_dat[i] = static_cast<MIOPEN_TYPE>(0);
                }
                c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i] * alpha0, b_dat[i] * alpha1);
            }

            *(reinterpret_cast<READ_TYPE*>(c + index + Coffset)) =
                *(reinterpret_cast<READ_TYPE*>(c_dat));
        }
    }
    else
    {
        for(; gid0 < total_work; gid0 += global_size)
        {
            DIM_TYPE index = gid0 * RD_BLCK;

            for(int i = 0; i < RD_BLCK; ++i)
            {
                c_dat[i] = (MIOPEN_TYPE)0;
            }

            *(reinterpret_cast<READ_TYPE*>(a_dat)) =
                *(reinterpret_cast<const READ_TYPE*>(a + index + Aoffset));
            *(reinterpret_cast<READ_TYPE*>(b_dat)) =
                *(reinterpret_cast<const READ_TYPE*>(b + index + Boffset));
            if(use_beta == 1)
            {
                *(reinterpret_cast<READ_TYPE*>(c_dat)) =
                    *(reinterpret_cast<const READ_TYPE*>(c + index + Coffset));
            }

            for(int i = 0; i < RD_BLCK; ++i)
            {
                if(use_beta == 1)
                {
                    c_dat[i] *= beta;
                }
                c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i] * alpha0, b_dat[i] * alpha1);
            }

            *(reinterpret_cast<READ_TYPE*>(c + index + Coffset)) =
                *(reinterpret_cast<READ_TYPE*>(c_dat));
        }
    }
}
#endif

#ifdef USE_FWD_BIAS
extern "C" __global__ void OpTensorFwdBias(MIOPEN_TYPE* a,
                                           MIOPEN_TYPE* b,
                                           const DIM_TYPE b_c,
                                           MIOPEN_TYPE* c,
                                           const DIM_TYPE c_n,
                                           const DIM_TYPE c_nstride,
                                           const DIM_TYPE c_cstride,
                                           const DIM_TYPE work_per_wg,
                                           const MIOPEN_TYPE alpha0,
                                           const MIOPEN_TYPE alpha1,
                                           const MIOPEN_TYPE beta,
                                           const uint64_t Aoffset,
                                           const uint64_t Boffset,
                                           const uint64_t Coffset,
                                           const DIM_TYPE num_wg,
                                           const DIM_TYPE incr_wg)
{
    MIOPEN_TYPE* a_off = a + Aoffset;
    MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off = c + Coffset;

    DIM_TYPE gid = blockIdx.x;

    // num_wg: the number of workgroups should be launched
    // MAX_NUM_WG: the maximum number of workgroups actually launched

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
    if(beta == static_cast<MIOPEN_TYPE>(0))
#pragma clang diagnostic pop
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            DIM_TYPE o_c        = incr_wg == 1 ? (gid % b_c) : gid;
            MIOPEN_TYPE operand = b_off[o_c] * alpha1;

            // each workgroup computes N*H*W for each C (bias-term)
            // number of workgroups = c_c (b_c)
            while(lid < work_per_wg)
            {
                DIM_TYPE o_hw  = incr_wg == 0 ? (lid % (work_per_wg / c_n)) : lid;
                DIM_TYPE o_n   = incr_wg == 0 ? (lid / (work_per_wg / c_n)) : (gid / b_c);
                DIM_TYPE index = o_n * c_nstride + o_c * c_cstride + o_hw;
                c_off[index]   = MIOPEN_TENSOR_OP(a_off[index] * alpha0, operand);

                lid += blockDim.x;
            }
        }
    }
    else
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            DIM_TYPE o_c        = incr_wg == 1 ? (gid % b_c) : gid;
            MIOPEN_TYPE operand = b_off[o_c] * alpha1;

            // each workgroup computes N*H*W for each C (bias-term)
            // number of workgroups = c_c (b_c)
            while(lid < work_per_wg)
            {
                DIM_TYPE o_hw  = incr_wg == 0 ? (lid % (work_per_wg / c_n)) : lid;
                DIM_TYPE o_n   = incr_wg == 0 ? (lid / (work_per_wg / c_n)) : (gid / b_c);
                DIM_TYPE index = o_n * c_nstride + o_c * c_cstride + o_hw;
                c_off[index] =
                    MIOPEN_TENSOR_OP(a_off[index] * alpha0, operand) + beta * c_off[index];

                lid += blockDim.x;
            }
        }
    }
}
#endif

#ifdef USE_FWD_BIAS_GENERIC
extern "C" __global__ void OpTensorFwdBiasGeneric(MIOPEN_TYPE* a,
                                                  const DIM_TYPE a_nstride,
                                                  const DIM_TYPE a_cstride,
                                                  const DIM_TYPE a_hstride,
                                                  MIOPEN_TYPE* b,
                                                  const DIM_TYPE b_c,
                                                  const DIM_TYPE b_cstride,
                                                  MIOPEN_TYPE* c,
                                                  const DIM_TYPE c_n,
                                                  const DIM_TYPE c_w,
                                                  const DIM_TYPE c_nstride,
                                                  const DIM_TYPE c_cstride,
                                                  const DIM_TYPE c_hstride,
                                                  const MIOPEN_TYPE alpha0,
                                                  const MIOPEN_TYPE alpha1,
                                                  const MIOPEN_TYPE beta,
                                                  const DIM_TYPE work_per_wg,
                                                  const uint64_t Aoffset,
                                                  const uint64_t Boffset,
                                                  const uint64_t Coffset,
                                                  const DIM_TYPE num_wg,
                                                  const DIM_TYPE incr_wg)
{
    DIM_TYPE gid = blockIdx.x;

    MIOPEN_TYPE* a_off = a + Aoffset;
    MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off = c + Coffset;

    // num_wg: the number of workgroups should be launched
    // MAX_NUM_WG: the maximum number of workgroups actually launched

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
    if(beta == static_cast<MIOPEN_TYPE>(0))
#pragma clang diagnostic pop
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            // each workgroup computes N*H*W for each C (bias-term)
            // number of workgroups = c_c (b_c)
            DIM_TYPE o_c        = (incr_wg == 1) ? (gid % b_c) : gid;
            MIOPEN_TYPE operand = b_off[o_c * b_cstride] * alpha1;

            while(lid < work_per_wg)
            {
                DIM_TYPE o_n    = (incr_wg == 1) ? (gid / b_c) : (lid % c_n);
                DIM_TYPE o_h    = (incr_wg == 1) ? (lid / c_w) : ((lid / c_n) / c_w);
                DIM_TYPE o_w    = (incr_wg == 1) ? (lid % c_w) : ((lid / c_n) % c_w);
                DIM_TYPE aindex = o_n * a_nstride + o_c * a_cstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex = o_n * c_nstride + o_c * c_cstride + o_h * c_hstride + o_w;
                c_off[cindex]   = MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand);

                lid += blockDim.x;
            }
        }
    }
    else
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            // each workgroup computes N*H*W for each C (bias-term)
            // number of workgroups = c_c (b_c)
            DIM_TYPE o_c        = (incr_wg == 1) ? (gid % b_c) : gid;
            MIOPEN_TYPE operand = b_off[o_c * b_cstride] * alpha1;

            while(lid < work_per_wg)
            {
                DIM_TYPE o_n    = (incr_wg == 1) ? (gid / b_c) : (lid % c_n);
                DIM_TYPE o_h    = (incr_wg == 1) ? (lid / c_w) : ((lid / c_n) / c_w);
                DIM_TYPE o_w    = (incr_wg == 1) ? (lid % c_w) : ((lid / c_n) % c_w);
                DIM_TYPE aindex = o_n * a_nstride + o_c * a_cstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex = o_n * c_nstride + o_c * c_cstride + o_h * c_hstride + o_w;
                c_off[cindex] =
                    MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand) + beta * c_off[cindex];

                lid += blockDim.x;
            }
        }
    }
}
#endif

#ifdef USE_2D_TENSOR_LITE
extern "C" __global__ void Op2dTensorLite(const MIOPEN_TYPE* a,
                                          const DIM_TYPE a_nstride,
                                          const MIOPEN_TYPE* b,
                                          const DIM_TYPE b_nstride,
                                          MIOPEN_TYPE* c,
                                          const DIM_TYPE c_nstride,
                                          const MIOPEN_TYPE alpha0,
                                          const MIOPEN_TYPE alpha1,
                                          const MIOPEN_TYPE beta,
                                          const uint64_t Aoffset,
                                          const uint64_t Boffset,
                                          const uint64_t Coffset,
                                          const size_t total_work,
                                          const size_t total_work2,
                                          const int use_beta,
                                          const int use_bias)
{
    DIM_TYPE gid0 = blockIdx.x * blockDim.x + threadIdx.x;
    DIM_TYPE gid1 = blockIdx.y * blockDim.y + threadIdx.y;

    MIOPEN_TYPE a_dat[RD_BLCK];
    MIOPEN_TYPE b_dat[RD_BLCK];
    MIOPEN_TYPE c_dat[RD_BLCK];

    if(gid0 < total_work)
    {
        if(use_bias == 1)
        {
            DIM_TYPE b_index     = gid0 * RD_BLCK;
            *((READ_TYPE*)b_dat) = *((const READ_TYPE*)(b + Boffset + b_index));
        }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
        if(beta == static_cast<MIOPEN_TYPE>(0))
#pragma clang diagnostic pop
        {
            for(; gid1 < total_work2; gid1 += gridDim.y * blockDim.y)
            {
                for(int i = 0; i < RD_BLCK; ++i)
                {
                    c_dat[i] = (MIOPEN_TYPE)0;
                }

                DIM_TYPE a_index = gid1 * a_nstride + gid0 * RD_BLCK;
                DIM_TYPE c_index = gid1 * c_nstride + gid0 * RD_BLCK;

                *((READ_TYPE*)a_dat) = *((const READ_TYPE*)(a + Aoffset + a_index));
                if(use_beta == 1)
                {
                    *((READ_TYPE*)c_dat) = *((const READ_TYPE*)(c + Coffset + c_index));
                }

                if(use_bias == 0)
                {
                    DIM_TYPE b_index     = gid1 * b_nstride + gid0 * RD_BLCK;
                    *((READ_TYPE*)b_dat) = *((const READ_TYPE*)(b + Boffset + b_index));
                }

                for(int i = 0; i < RD_BLCK; ++i)
                {
                    if(use_beta == 1)
                    {
                        c_dat[i] = (MIOPEN_TYPE)0;
                    }
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i] * alpha0, b_dat[i] * alpha1);
                }

                *((READ_TYPE*)(c + Coffset + c_index)) = *((READ_TYPE*)c_dat);
            }
        }
        else
        {
            for(; gid1 < total_work2; gid1 += gridDim.y * blockDim.y)
            {
                for(int i = 0; i < RD_BLCK; ++i)
                {
                    c_dat[i] = (MIOPEN_TYPE)0;
                }

                DIM_TYPE a_index = gid1 * a_nstride + gid0 * RD_BLCK;
                DIM_TYPE c_index = gid1 * c_nstride + gid0 * RD_BLCK;

                *((READ_TYPE*)a_dat) = *((const READ_TYPE*)(a + Aoffset + a_index));
                if(use_beta == 1)
                {
                    *((READ_TYPE*)c_dat) = *((const READ_TYPE*)(c + Coffset + c_index));
                }

                if(use_bias == 0)
                {
                    DIM_TYPE b_index     = gid1 * b_nstride + gid0 * RD_BLCK;
                    *((READ_TYPE*)b_dat) = *((const READ_TYPE*)(b + Boffset + b_index));
                }

                for(int i = 0; i < RD_BLCK; ++i)
                {
                    if(use_beta == 1)
                    {
                        c_dat[i] *= beta;
                    }
                    c_dat[i] += MIOPEN_TENSOR_OP(a_dat[i] * alpha0, b_dat[i] * alpha1);
                }

                *((READ_TYPE*)(c + Coffset + c_index)) = *((READ_TYPE*)c_dat);
            }
        }
    }
}
#endif

#ifdef USE_LEADING_ONES
extern "C" __global__ void OpTensorLeadingOnes(const MIOPEN_TYPE* a,
                                               const MIOPEN_TYPE* b,
                                               MIOPEN_TYPE* c,
                                               const DIM_TYPE c_c,
                                               const DIM_TYPE c_h,
                                               const DIM_TYPE c_w,
                                               const DIM_TYPE c_nstride,
                                               const DIM_TYPE c_cstride,
                                               const DIM_TYPE work_per_wg,
                                               const MIOPEN_TYPE alpha0,
                                               const MIOPEN_TYPE alpha1,
                                               const MIOPEN_TYPE beta,
                                               const int64_t Aoffset,
                                               const int64_t Boffset,
                                               const int64_t Coffset,
                                               const DIM_TYPE num_wg,
                                               const unsigned int bitmap)
{
    const MIOPEN_TYPE* a_off = a + Aoffset;
    const MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off       = c + Coffset;

    DIM_TYPE gid = (bitmap == 0xF) ? (blockIdx.x * blockDim.x + threadIdx.x) : blockIdx.x;

    if(beta == (MIOPEN_TYPE)0)
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid        = (bitmap == 0xF) ? 0 : threadIdx.x;
            DIM_TYPE lcl_sz     = (bitmap == 0xF) ? work_per_wg : blockDim.x;
            MIOPEN_TYPE operand = b_off[gid] * alpha1;

            DIM_TYPE o_w = (bitmap & (1 << 0)) ? (gid % c_w) : 0;
            DIM_TYPE o_h =
                (bitmap & (1 << 1)) ? ((gid / ((bitmap & (1 << 0)) ? c_w : 1)) % c_h) : 0;
            DIM_TYPE o_c =
                (bitmap & (1 << 2))
                    ? ((gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1))) %
                       c_c)
                    : 0;
            DIM_TYPE o_n =
                gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1) *
                       ((bitmap & (1 << 2)) ? c_c : 1));

            while(lid < work_per_wg)
            {
                DIM_TYPE index = o_n * c_nstride + o_c * c_cstride + o_h * c_w + o_w + lid;
                c_off[index]   = MIOPEN_TENSOR_OP(a_off[index] * alpha0, operand);
                lid += lcl_sz;
            }
        }
    }
    else
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid        = (bitmap == 0xF) ? 0 : threadIdx.x;
            DIM_TYPE lcl_sz     = (bitmap == 0xF) ? work_per_wg : blockDim.x;
            MIOPEN_TYPE operand = b_off[gid] * alpha1;

            DIM_TYPE o_w = (bitmap & (1 << 0)) ? (gid % c_w) : 0;
            DIM_TYPE o_h =
                (bitmap & (1 << 1)) ? ((gid / ((bitmap & (1 << 0)) ? c_w : 1)) % c_h) : 0;
            DIM_TYPE o_c =
                (bitmap & (1 << 2))
                    ? ((gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1))) %
                       c_c)
                    : 0;
            DIM_TYPE o_n =
                gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1) *
                       ((bitmap & (1 << 2)) ? c_c : 1));

            while(lid < work_per_wg)
            {
                DIM_TYPE index = o_n * c_nstride + o_c * c_cstride + o_h * c_w + o_w + lid;
                c_off[index] =
                    MIOPEN_TENSOR_OP(a_off[index] * alpha0, operand) + beta * c_off[index];
                lid += lcl_sz;
            }
        }
    }
}
#endif

#ifdef USE_LEADING_ONES_GENERIC
extern "C" __global__ void OpTensorLeadingOnesGeneric(const MIOPEN_TYPE* a,
                                                      const DIM_TYPE a_nstride,
                                                      const DIM_TYPE a_cstride,
                                                      const DIM_TYPE a_hstride,
                                                      const MIOPEN_TYPE* b,
                                                      const DIM_TYPE b_nstride,
                                                      const DIM_TYPE b_cstride,
                                                      const DIM_TYPE b_hstride,
                                                      MIOPEN_TYPE* c,
                                                      const DIM_TYPE c_c,
                                                      const DIM_TYPE c_h,
                                                      const DIM_TYPE c_w,
                                                      const DIM_TYPE c_nstride,
                                                      const DIM_TYPE c_cstride,
                                                      const DIM_TYPE c_hstride,
                                                      const MIOPEN_TYPE alpha0,
                                                      const MIOPEN_TYPE alpha1,
                                                      const MIOPEN_TYPE beta,
                                                      const DIM_TYPE work_per_wg,
                                                      const int64_t Aoffset,
                                                      const int64_t Boffset,
                                                      const int64_t Coffset,
                                                      const DIM_TYPE num_wg,
                                                      const unsigned int bitmap)
{
    const MIOPEN_TYPE* a_off = a + Aoffset;
    const MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off       = c + Coffset;

    DIM_TYPE gid = (bitmap == 0xF) ? (blockIdx.x * blockDim.x + threadIdx.x) : blockIdx.x;

    if(beta == (MIOPEN_TYPE)0)
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid    = (bitmap == 0xF) ? 0 : threadIdx.x;
            DIM_TYPE lcl_sz = (bitmap == 0xF) ? work_per_wg : blockDim.x;

            DIM_TYPE o_w = (bitmap & (1 << 0)) ? (gid % c_w) : 0;
            DIM_TYPE o_h =
                (bitmap & (1 << 1)) ? ((gid / ((bitmap & (1 << 0)) ? c_w : 1)) % c_h) : 0;
            DIM_TYPE o_c =
                (bitmap & (1 << 2))
                    ? ((gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1))) %
                       c_c)
                    : 0;
            DIM_TYPE o_n =
                gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1) *
                       ((bitmap & (1 << 2)) ? c_c : 1));

            DIM_TYPE bindex     = o_n * b_nstride + o_c * b_cstride + o_h * b_hstride + o_w;
            MIOPEN_TYPE operand = b_off[bindex] * alpha1;

            while(lid < work_per_wg)
            {
                o_c             = (bitmap & (1 << 2)) ? o_c : (lid % c_c);
                o_h             = (bitmap & (1 << 1))
                                      ? o_h
                                      : ((bitmap & (1 << 2)) ? (lid / c_w) : ((lid / c_c) % c_h));
                o_w             = (bitmap & (1 << 0))
                                      ? o_w
                                      : ((bitmap & (1 << 1))
                                             ? lid
                                             : ((bitmap & (1 << 2)) ? (lid % c_w) : ((lid / c_c) / c_h)));
                DIM_TYPE aindex = o_n * a_nstride + o_c * a_cstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex = o_n * c_nstride + o_c * c_cstride + o_h * c_hstride + o_w;
                c_off[cindex]   = MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand);

                lid += lcl_sz;
            }
        }
    }
    else
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid    = (bitmap == 0xF) ? 0 : threadIdx.x;
            DIM_TYPE lcl_sz = (bitmap == 0xF) ? work_per_wg : blockDim.x;

            DIM_TYPE o_w = (bitmap & (1 << 0)) ? (gid % c_w) : 0;
            DIM_TYPE o_h =
                (bitmap & (1 << 1)) ? ((gid / ((bitmap & (1 << 0)) ? c_w : 1)) % c_h) : 0;
            DIM_TYPE o_c =
                (bitmap & (1 << 2))
                    ? ((gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1))) %
                       c_c)
                    : 0;
            DIM_TYPE o_n =
                gid / (((bitmap & (1 << 0)) ? c_w : 1) * ((bitmap & (1 << 1)) ? c_h : 1) *
                       ((bitmap & (1 << 2)) ? c_c : 1));

            DIM_TYPE bindex     = o_n * b_nstride + o_c * b_cstride + o_h * b_hstride + o_w;
            MIOPEN_TYPE operand = b_off[bindex] * alpha1;

            while(lid < work_per_wg)
            {
                o_c             = (bitmap & (1 << 2)) ? o_c : (lid % c_c);
                o_h             = (bitmap & (1 << 1))
                                      ? o_h
                                      : ((bitmap & (1 << 2)) ? (lid / c_w) : ((lid / c_c) % c_h));
                o_w             = (bitmap & (1 << 0))
                                      ? o_w
                                      : ((bitmap & (1 << 1))
                                             ? lid
                                             : ((bitmap & (1 << 2)) ? (lid % c_w) : ((lid / c_c) / c_h)));
                DIM_TYPE aindex = o_n * a_nstride + o_c * a_cstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex = o_n * c_nstride + o_c * c_cstride + o_h * c_hstride + o_w;
                c_off[cindex] =
                    MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand) + beta * c_off[cindex];

                lid += lcl_sz;
            }
        }
    }
}
#endif

#ifdef USE_5D_TENSOR_GENERIC
extern "C" __global__ void Op5dTensorGeneric(const MIOPEN_TYPE* a,
                                             const DIM_TYPE a_nstride,
                                             const DIM_TYPE a_cstride,
                                             const DIM_TYPE a_dstride,
                                             const DIM_TYPE a_hstride,
                                             const MIOPEN_TYPE* b,
                                             const DIM_TYPE b_c,
                                             const DIM_TYPE b_d,
                                             const DIM_TYPE b_h,
                                             const DIM_TYPE b_w,
                                             const DIM_TYPE b_nstride,
                                             const DIM_TYPE b_cstride,
                                             const DIM_TYPE b_dstride,
                                             const DIM_TYPE b_hstride,
                                             MIOPEN_TYPE* c,
                                             const DIM_TYPE c_c,
                                             const DIM_TYPE c_d,
                                             const DIM_TYPE c_h,
                                             const DIM_TYPE c_w,
                                             const DIM_TYPE c_nstride,
                                             const DIM_TYPE c_cstride,
                                             const DIM_TYPE c_dstride,
                                             const DIM_TYPE c_hstride,
                                             const MIOPEN_TYPE alpha0,
                                             const MIOPEN_TYPE alpha1,
                                             const MIOPEN_TYPE beta,
                                             const unsigned int bitmap,
                                             const DIM_TYPE work_per_wg,
                                             const int64_t Aoffset,
                                             const int64_t Boffset,
                                             const int64_t Coffset,
                                             const DIM_TYPE num_wg)
{
    DIM_TYPE gid = blockIdx.x;

    const MIOPEN_TYPE* a_off = a + Aoffset;
    const MIOPEN_TYPE* b_off = b + Boffset;
    MIOPEN_TYPE* c_off       = c + Coffset;

    if(beta == (MIOPEN_TYPE)0)
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            DIM_TYPE o_h_div = (bitmap & (1 << 0)) ? 1 : c_w;
            DIM_TYPE o_d_div = o_h_div * ((bitmap & (1 << 1)) ? 1 : c_h);
            DIM_TYPE o_c_div = o_d_div * ((bitmap & (1 << 2)) ? 1 : c_d);
            DIM_TYPE o_n_div = o_c_div * ((bitmap & (1 << 3)) ? 1 : c_c);

            DIM_TYPE o_w_gid_off = gid % b_w;
            DIM_TYPE o_h_gid_off = (gid / b_w) % b_h;
            DIM_TYPE o_d_gid_off = (gid / b_w / b_h) % b_d;
            DIM_TYPE o_c_gid_off = (gid / b_w / b_h / b_d) % b_c;
            DIM_TYPE o_n_gid_off = (gid / b_w / b_h / b_d) / b_c;

            DIM_TYPE bindex = o_n_gid_off * b_nstride + o_c_gid_off * b_cstride +
                              o_d_gid_off * b_dstride + o_h_gid_off * b_hstride + o_w_gid_off;

            MIOPEN_TYPE operand = b_off[bindex] * alpha1;

            while(lid < work_per_wg)
            {
                DIM_TYPE o_w = (bitmap & (1 << 0)) ? o_w_gid_off : lid % c_w;
                DIM_TYPE o_h = (bitmap & (1 << 1)) ? o_h_gid_off : (lid / o_h_div) % c_h;
                DIM_TYPE o_d = (bitmap & (1 << 2)) ? o_d_gid_off : (lid / o_d_div) % c_d;
                DIM_TYPE o_c = (bitmap & (1 << 3)) ? o_c_gid_off : (lid / o_c_div) % c_c;
                DIM_TYPE o_n = (bitmap & (1 << 4)) ? o_n_gid_off : lid / o_n_div;

                DIM_TYPE aindex =
                    o_n * a_nstride + o_c * a_cstride + o_d * a_dstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex =
                    o_n * c_nstride + o_c * c_cstride + o_d * c_dstride + o_h * c_hstride + o_w;

                c_off[cindex] = MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand);

                lid += blockDim.x;
            }
        }
    }
    else
    {
        for(; gid < num_wg; gid += MAX_NUM_WG)
        {
            DIM_TYPE lid = threadIdx.x;

            DIM_TYPE o_h_div = (bitmap & (1 << 0)) ? 1 : c_w;
            DIM_TYPE o_d_div = o_h_div * ((bitmap & (1 << 1)) ? 1 : c_h);
            DIM_TYPE o_c_div = o_d_div * ((bitmap & (1 << 2)) ? 1 : c_d);
            DIM_TYPE o_n_div = o_c_div * ((bitmap & (1 << 3)) ? 1 : c_c);

            DIM_TYPE o_w_gid_off = gid % b_w;
            DIM_TYPE o_h_gid_off = (gid / b_w) % b_h;
            DIM_TYPE o_d_gid_off = (gid / b_w / b_h) % b_d;
            DIM_TYPE o_c_gid_off = (gid / b_w / b_h / b_d) % b_c;
            DIM_TYPE o_n_gid_off = (gid / b_w / b_h / b_d) / b_c;

            DIM_TYPE bindex = o_n_gid_off * b_nstride + o_c_gid_off * b_cstride +
                              o_d_gid_off * b_dstride + o_h_gid_off * b_hstride + o_w_gid_off;

            MIOPEN_TYPE operand = b_off[bindex] * alpha1;

            while(lid < work_per_wg)
            {
                DIM_TYPE o_w = (bitmap & (1 << 0)) ? o_w_gid_off : lid % c_w;
                DIM_TYPE o_h = (bitmap & (1 << 1)) ? o_h_gid_off : (lid / o_h_div) % c_h;
                DIM_TYPE o_d = (bitmap & (1 << 2)) ? o_d_gid_off : (lid / o_d_div) % c_d;
                DIM_TYPE o_c = (bitmap & (1 << 3)) ? o_c_gid_off : (lid / o_c_div) % c_c;
                DIM_TYPE o_n = (bitmap & (1 << 4)) ? o_n_gid_off : lid / o_n_div;

                DIM_TYPE aindex =
                    o_n * a_nstride + o_c * a_cstride + o_d * a_dstride + o_h * a_hstride + o_w;
                DIM_TYPE cindex =
                    o_n * c_nstride + o_c * c_cstride + o_d * c_dstride + o_h * c_hstride + o_w;

                c_off[cindex] =
                    MIOPEN_TENSOR_OP(a_off[aindex] * alpha0, operand) + beta * c_off[cindex];

                lid += blockDim.x;
            }
        }
    }
}
#endif
