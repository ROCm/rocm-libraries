/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2017 Advanced Micro Devices, Inc.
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
#include "float_types.h"
#include "miopen_cstdint.hpp"

#ifndef LAYOUT_NHWC
#define LAYOUT_NHWC 0
#endif

#if MIOPEN_USE_FP16
#define ACCUMULATOR_NEEDS_CONVERSION 1
#elif MIOPEN_USE_BFP16
#define ACCUMULATOR_NEEDS_CONVERSION 1
#elif MIOPEN_USE_FP32
#define ACCUMULATOR_NEEDS_CONVERSION 0
#endif

#ifndef MIOPEN_USE_64BIT_INDEX
#error "MIOPEN_USE_64BIT_INDEX must be defined"
#endif

#if MIOPEN_USE_64BIT_INDEX
using index_t = uint64_t;
#else
using index_t = uint32_t;
#endif

#if(LAYOUT_NHWC == 1)
extern "C" __global__ void Col2Im2dU(FLOAT* col,
                                     const uint32_t col_h,
                                     const uint32_t col_w,
                                     const uint32_t wei_h,
                                     const uint32_t wei_w,
                                     const uint32_t pad_h,
                                     const uint32_t pad_w,
                                     const uint32_t stride_h,
                                     const uint32_t stride_w,
                                     const uint32_t dilation_h,
                                     const uint32_t dilation_w,
                                     const uint32_t channels,
                                     const uint32_t height,
                                     const uint32_t width,
                                     FLOAT* im,
                                     const uint32_t im_offset,
                                     const uint32_t num_groups)
{
    FLOAT* im_off            = im + im_offset;
    const size_t gid         = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t global_size = blockDim.x * gridDim.x;

    uint32_t c = gid % channels; // coordinates of the image's pixel handled by this thread

    const int channels_per_group = channels / num_groups;
    const int current_group      = c / channels_per_group;
    const int channel_in_group   = c % channels_per_group;

    const index_t input_size = index_t{channels} * height * width;

    const index_t size_of_group = index_t{col_h} * col_w * (channels / num_groups) * wei_h * wei_w;

    uint32_t w = (gid / channels) % width;
    uint32_t h = gid / (channels * width);

    if(gid >= input_size)
        return;

    if(h >= height || w >= width || c >= channels)
        return;

    FLOAT_ACCUM val = (FLOAT_ACCUM)0;

    // Loop over all possible (cy, fy) and (cx, fx) such that h = cy + fy and w = cx + fx
    // cx,cy - position in the conv output (dy) -- add the filter coordinates (fx,fy) -> you get the
    // location in the image, where the filter was applied.
    // h + pad_h = cy * stride_h + fy * dilation_h  =>  cy = (h + pad_h - fy * dilation_h) /
    // stride_h
    for(uint32_t fy = 0; fy < wei_h; fy++)
    {
        int h_pad = h + pad_h - fy * dilation_h;
        if(h_pad < 0 || h_pad % stride_h != 0)
            continue;

        int cy = h_pad / stride_h;
        if(cy < 0 || cy >= col_h)
            continue;

        for(uint32_t fx = 0; fx < wei_w; fx++)
        {
            int w_pad = w + pad_w - fx * dilation_w;
            if(w_pad < 0 || w_pad % stride_w != 0)
                continue;

            int cx = w_pad / stride_w;
            if(cx < 0 || cx >= col_w)
                continue;

            const index_t col_idx =
                (((((index_t{cy} * col_w + cx) * wei_h + fy) * wei_w + fx) * channels_per_group) +
                 channel_in_group) +
                size_of_group * current_group;

            val += CVT_FLOAT2ACCUM(col[col_idx]);
        }
    }

#if ACCUMULATOR_NEEDS_CONVERSION
    im_off[gid] = val > CVT_FLOAT2ACCUM(MAX_VAL) ? MAX_VAL : CVT_ACCUM2FLOAT(val);
#else
    im_off[gid] = CVT_ACCUM2FLOAT(val);
#endif
}

#else // LAYOUT_NHWC

extern "C" __global__ void Col2Im2dU(FLOAT* col,
                                     const unsigned int col_h,
                                     const unsigned int col_w,
                                     const unsigned int wei_h,
                                     const unsigned int wei_w,
                                     const unsigned int pad_h,
                                     const unsigned int pad_w,
                                     const unsigned int stride_h,
                                     const unsigned int stride_w,
                                     const unsigned int dilation_h,
                                     const unsigned int dilation_w,
                                     const unsigned int channels,
                                     const unsigned int height,
                                     const unsigned int width,
                                     FLOAT* im,
                                     const unsigned int im_offset)
{
    FLOAT* im_off            = im + im_offset;
    unsigned int gid         = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int global_size = channels * height * width;

    unsigned int im_ch  = gid / (width * height);
    unsigned int im_pix = gid % (width * height);
    unsigned int im_h   = (im_pix / width) + pad_h;
    unsigned int im_w   = (im_pix % width) + pad_w;

    if(gid >= global_size)
        return;

    unsigned int start_h = (im_h < dilation_h * (wei_h - 1) + 1)
                               ? 0
                               : (im_h - (dilation_h * (wei_h - 1) + 1)) / stride_h + 1;
    unsigned int end_h   = min(col_h, im_h / stride_h + 1);
    unsigned int start_w = (im_w < dilation_w * (wei_w - 1) + 1)
                               ? 0
                               : (im_w - (dilation_w * (wei_w - 1) + 1)) / stride_w + 1;
    unsigned int end_w   = min(col_w, im_w / stride_w + 1);

    index_t ch_offset = (index_t)(im_ch * col_w * col_h) * (index_t)(wei_w * wei_h);
    col += ch_offset;

    FLOAT_ACCUM tmp = (FLOAT_ACCUM)0;
    for(unsigned int cy = start_h; cy < end_h; cy++)
    {
        for(unsigned int cx = start_w; cx < end_w; cx++)
        {
            if((im_h - cy * stride_h) % dilation_h == 0 && (im_w - cx * stride_w) % dilation_w == 0)
            {
                index_t col_off_y = cy + (((im_h - cy * stride_h) / dilation_h) * wei_w * col_h);
                index_t col_off_x = cx + (((im_w - cx * stride_w) / dilation_w) * col_w * col_h);

                tmp += CVT_FLOAT2ACCUM(col[col_off_y * col_w + col_off_x]);
            }
        }
    }

#if ACCUMULATOR_NEEDS_CONVERSION
    im_off[gid] = tmp > CVT_FLOAT2ACCUM(MAX_VAL) ? MAX_VAL : CVT_ACCUM2FLOAT(tmp);
#else
    im_off[gid] = tmp;
#endif
}

#endif // LAYOUT_NHWC else
