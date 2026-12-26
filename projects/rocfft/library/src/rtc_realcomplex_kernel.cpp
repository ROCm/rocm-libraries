// Copyright (C) 2022 - 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include <numeric>

#include "../../shared/arithmetic.h"
#include "../../shared/array_predicate.h"
#include "kernel_launch.h"
#include "rtc_realcomplex_gen.h"
#include "rtc_realcomplex_kernel.h"
#include "tree_node.h"

RTCKernel::RTCGenerator RTCKernelRealComplex::generate_from_node(const LeafNode&    node,
                                                                 const std::string& gpu_arch,
                                                                 CallbackType       cbtype)
{
    RTCGenerator generator;

    if(node.scheme != CS_KERNEL_COPY_R_TO_CMPLX && node.scheme != CS_KERNEL_COPY_CMPLX_TO_HERM
       && node.scheme != CS_KERNEL_COPY_HERM_TO_CMPLX && node.scheme != CS_KERNEL_COPY_CMPLX_TO_R)
    {
        return generator;
    }

    // input_size is the innermost dimension
    unsigned int input_size = node.length[0];
    // hermitian size is used for hermitian->complex copy
    if(node.scheme == CS_KERNEL_COPY_HERM_TO_CMPLX)
        input_size = node.outputLength[0] / 2 + 1;

    size_t elems = product(node.length.begin() + 1, node.length.end()) * input_size * node.batch;
    generator.gridDim
        = {static_cast<unsigned int>(DivRoundingUp<size_t>(elems, LAUNCH_BOUNDS_R2C_C2R_KERNEL)),
           1,
           1};
    generator.blockDim = {LAUNCH_BOUNDS_R2C_C2R_KERNEL, 1, 1};

    const KIntType itype = node.GetKIntType();

    RealComplexSpecs specs{itype,
                           node.scheme,
                           node.dimension,
                           node.length.size(),
                           node.precision,
                           node.inArrayType,
                           node.outArrayType,
                           cbtype,
                           node.loadOps,
                           node.storeOps};

    generator.generate_name = [=]() { return realcomplex_rtc_kernel_name(specs); };

    generator.generate_src
        = [=](const std::string& kernel_name) { return realcomplex_rtc(kernel_name, specs); };

    generator.construct_rtckernel = [=](const std::string&                       kernel_name,
                                        std::shared_future<hipModule_wrapper_t>& module,
                                        dim3                                     gridDim,
                                        dim3                                     blockDim) {
        return std::unique_ptr<RTCKernel>(
            new RTCKernelRealComplex(kernel_name, itype, module, gridDim, blockDim));
    };
    return generator;
}

RTCKernelArgs RTCKernelRealComplex::get_launch_args(DeviceCallIn& data)
{
    // explode lengths/strides out to pass to the kernel
    std::array<size_t, 3> kern_lengths{1, 1, 1};
    std::array<size_t, 4> kern_stride_in{1, 1, 1, 1};
    std::array<size_t, 4> kern_stride_out{1, 1, 1, 1};
    auto                  lensz = data.node->length.size();

    std::copy(data.node->length.begin(), data.node->length.end(), kern_lengths.begin());
    std::copy(data.node->inStride.begin(), data.node->inStride.end(), kern_stride_in.begin());
    kern_stride_in[lensz] = data.node->iDist;
    std::copy(data.node->outStride.begin(), data.node->outStride.end(), kern_stride_out.begin());
    kern_stride_out[lensz] = data.node->oDist;

    RTCKernelArgs kargs = make_launch_args();
    if(data.node->scheme == CS_KERNEL_COPY_HERM_TO_CMPLX)
    {
        // dim_0 is the innermost dimension
        kern_lengths[0]       = data.node->outputLength[0];
        size_t hermitian_size = kern_lengths[0] / 2 + 1;
        kargs.append_kint(hermitian_size);
    }
    kargs.append_kint(kern_lengths[0]);
    kargs.append_kint(kern_lengths[1]);
    kargs.append_kint(kern_lengths[2]);
    kargs.append_kint(data.node->batch);
    kargs.append_kint(kern_stride_in[0]);
    kargs.append_kint(kern_stride_in[1]);
    kargs.append_kint(kern_stride_in[2]);
    kargs.append_kint(kern_stride_in[3]);
    kargs.append_kint(kern_stride_out[0]);
    kargs.append_kint(kern_stride_out[1]);
    kargs.append_kint(kern_stride_out[2]);
    kargs.append_kint(kern_stride_out[3]);

    kargs.append_ptr(data.bufIn[0]);
    if(array_type_is_planar(data.node->inArrayType))
        kargs.append_ptr(data.bufIn[1]);
    kargs.append_ptr(data.bufOut[0]);
    if(array_type_is_planar(data.node->outArrayType))
        kargs.append_ptr(data.bufOut[1]);

    // callback params
    kargs.append_ptr(data.callbacks.load_cb_fn);
    kargs.append_ptr(data.callbacks.load_cb_data);
    kargs.append_kint(data.callbacks.load_cb_lds_bytes, KIntType::U32);
    kargs.append_ptr(data.callbacks.store_cb_fn);
    kargs.append_ptr(data.callbacks.store_cb_data);
    append_load_store_args(kargs, *data.node);

    return kargs;
}

RTCKernel::RTCGenerator RTCKernelRealComplexEven::generate_from_node(const LeafNode&    node,
                                                                     const std::string& gpu_arch,
                                                                     CallbackType       cbtype)
{
    RTCGenerator generator;

    if(node.scheme != CS_KERNEL_R_TO_CMPLX && node.scheme != CS_KERNEL_CMPLX_TO_R)
    {
        return generator;
    }

    // Input_size is the innermost dimension
    size_t half_N;
    if(node.scheme == CS_KERNEL_R_TO_CMPLX)
    {
        // The upper level provides always N/2, that is regular complex fft size
        half_N = node.length[0];
    }
    else
    {
        // Length on the node is complex fft size.  Compute half_N as
        // half of the real size.
        half_N = node.length[0] - 1;
    }
    const bool Ndiv4 = half_N % 2 == 0;

    size_t elems = std::accumulate(
        node.length.begin() + 1, node.length.end(), half_N * node.batch, std::multiplies<size_t>());
    generator.gridDim
        = {static_cast<unsigned int>(DivRoundingUp<size_t>(elems, LAUNCH_BOUNDS_R2C_C2R_KERNEL)),
           1,
           1};

    generator.blockDim = {LAUNCH_BOUNDS_R2C_C2R_KERNEL, 1, 1};

    const KIntType itype = node.GetKIntType();

    RealComplexEvenSpecs specs{{itype,
                                node.scheme,
                                node.dimension,
                                node.length.size(),
                                node.precision,
                                node.inArrayType,
                                node.outArrayType,
                                cbtype,
                                node.loadOps,
                                node.storeOps},
                               Ndiv4};

    generator.generate_name = [=]() { return realcomplex_even_rtc_kernel_name(specs); };

    generator.generate_src
        = [=](const std::string& kernel_name) { return realcomplex_even_rtc(kernel_name, specs); };

    generator.construct_rtckernel = [=](const std::string&                       kernel_name,
                                        std::shared_future<hipModule_wrapper_t>& module,
                                        dim3                                     gridDim,
                                        dim3                                     blockDim) {
        return std::unique_ptr<RTCKernel>(
            new RTCKernelRealComplexEven(kernel_name, itype, half_N, module, gridDim, blockDim));
    };
    return generator;
}

RTCKernelArgs RTCKernelRealComplexEven::get_launch_args(DeviceCallIn& data)
{
    RTCKernelArgs kargs = make_launch_args();

    kargs.append_kint(half_N);
    // lengths + strides are exploded out into separate params
    for(unsigned int i = 1; i < data.node->length.size(); ++i)
    {
        kargs.append_kint(data.node->inStride[i]);
        kargs.append_kint(data.node->outStride[i]);
        kargs.append_kint(data.node->length[i]);
    }
    kargs.append_kint(data.node->batch);
    kargs.append_ptr(data.bufIn[0]);
    if(array_type_is_planar(data.node->inArrayType))
        kargs.append_ptr(data.bufIn[1]);
    kargs.append_kint(data.node->iDist);
    kargs.append_ptr(data.bufOut[0]);
    if(array_type_is_planar(data.node->outArrayType))
        kargs.append_ptr(data.bufOut[1]);
    kargs.append_kint(data.node->oDist);
    kargs.append_ptr(data.node->twiddles);
    // callback params
    kargs.append_ptr(data.callbacks.load_cb_fn);
    kargs.append_ptr(data.callbacks.load_cb_data);
    kargs.append_kint(data.callbacks.load_cb_lds_bytes, KIntType::U32);
    kargs.append_ptr(data.callbacks.store_cb_fn);
    kargs.append_ptr(data.callbacks.store_cb_data);
    append_load_store_args(kargs, *data.node);

    return kargs;
}

namespace
{
    struct Grid3D
    {
        size_t x, y, z;
    };

    Grid3D realcomplex_even_transpose_grid(const TreeNode& node)
    {
        const size_t tileX = RealComplexEvenTransposeSpecs::TileX(node.scheme);
        const size_t tileY = RealComplexEvenTransposeSpecs::TileY();

        size_t       n   = node.length[0];
        size_t       m   = node.length[1];
        const size_t dim = node.dimension;
        const size_t gridZ
            = node.batch * product(node.length.begin() + node.dimension, node.length.end());

        size_t gridX;
        size_t gridY;
        if(node.scheme == CS_KERNEL_R_TO_CMPLX_TRANSPOSE)
        {
            // In a 3-D grid, gridX handles 2 tiles at a time, gridY handles the second
            // dimension (times the third in 3-D), and gridZ handles batches and higher dims.
            gridX = (n - 1) / tileX / 2 + 1;
            gridY = ((m - 1) / tileY + 1) * (dim > 2 ? node.length[2] : 1);
        }
        else
        {
            // In a 3-D grid, gridX handles the first dimension (times the second in 3-D),
            // and gridY handles 2 tiles at a time halfway across 'm'.
            if(dim > 2)
            {
                n *= node.length[1];
                m = node.length[2];
            }
            gridX = (n - 1) / tileX + 1;
            gridY = std::max<size_t>((((m - 1) / 2) + (tileY - 1)) / tileY, 1);
        }
        return {gridX, gridY, gridZ};
    }
}

RTCKernel::RTCGenerator RTCKernelRealComplexEvenTranspose::generate_from_node(
    const LeafNode& node, const std::string& gpu_arch, CallbackType cbtype)
{
    RTCGenerator generator;
    if(node.scheme != CS_KERNEL_R_TO_CMPLX_TRANSPOSE
       && node.scheme != CS_KERNEL_TRANSPOSE_CMPLX_TO_R)
        return generator;

    const unsigned int tileX = RealComplexEvenTransposeSpecs::TileX(node.scheme);
    const unsigned int tileY = RealComplexEvenTransposeSpecs::TileY();

    const auto [gridX, gridY, gridZ] = realcomplex_even_transpose_grid(node);
    generator.blockDim               = {tileX, tileY, 1};

    const auto launch
        = transpose_launch_grid(gridX, gridY, gridZ, generator.blockDim, node.deviceProp);
    generator.gridDim = launch.gridDim;

    const KIntType itype = node.GetKIntType();

    RealComplexEvenTransposeSpecs specs{{itype,
                                         node.scheme,
                                         node.dimension,
                                         node.length.size(),
                                         node.precision,
                                         node.inArrayType,
                                         node.outArrayType,
                                         cbtype,
                                         node.loadOps,
                                         node.storeOps,
                                         launch.mode == TransposeGridMode::Grid3D},
                                        launch.mode};

    generator.generate_name = [=]() { return realcomplex_even_transpose_rtc_kernel_name(specs); };

    generator.generate_src = [=](const std::string& kernel_name) {
        return realcomplex_even_transpose_rtc(kernel_name, specs);
    };

    generator.construct_rtckernel = [=](const std::string&                       kernel_name,
                                        std::shared_future<hipModule_wrapper_t>& module,
                                        dim3                                     gridDim,
                                        dim3                                     blockDim) {
        return std::unique_ptr<RTCKernel>(new RTCKernelRealComplexEvenTranspose(
            kernel_name, itype, launch.mode, module, gridDim, blockDim));
    };

    return generator;
}

RTCKernelArgs RTCKernelRealComplexEvenTranspose::get_launch_args(DeviceCallIn& data)
{
    RTCKernelArgs kargs = make_launch_args();

    kargs.append_kint(data.node->dimension, KIntType::U32);
    kargs.append_ptr(data.bufIn[0]);
    if(array_type_is_planar(data.node->inArrayType))
        kargs.append_ptr(data.bufIn[1]);
    kargs.append_kint(data.node->iDist);
    kargs.append_ptr(data.bufOut[0]);
    if(array_type_is_planar(data.node->outArrayType))
        kargs.append_ptr(data.bufOut[1]);
    kargs.append_kint(data.node->oDist);
    kargs.append_ptr(data.node->twiddles);
    kargs.append_ptr(data.node->devKernArg.lengths());
    kargs.append_ptr(data.node->devKernArg.stride_in());
    kargs.append_ptr(data.node->devKernArg.stride_out());
    // callback params
    kargs.append_ptr(data.callbacks.load_cb_fn);
    kargs.append_ptr(data.callbacks.load_cb_data);
    kargs.append_kint(data.callbacks.load_cb_lds_bytes, KIntType::U32);
    kargs.append_ptr(data.callbacks.store_cb_fn);
    kargs.append_ptr(data.callbacks.store_cb_data);

    // pass gridY and gridZ (plus gridX when flattened across Y/Z) to restore a 3-D GPU grid
    const auto [gridX, gridY, gridZ] = realcomplex_even_transpose_grid(*data.node);
    const KIntType grid_kint
        = gridMode == TransposeGridMode::GridFlat64 ? KIntType::U64 : KIntType::U32;
    if(gridMode == TransposeGridMode::GridFlat32 || gridMode == TransposeGridMode::GridFlat64)
        kargs.append_kint(gridX, grid_kint);
    kargs.append_kint(gridY, grid_kint);
    kargs.append_kint(gridZ, grid_kint);

    append_load_store_args(kargs, *data.node);

    return kargs;
}
