// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/datatype.hpp>
#include <miopen/float_equal.hpp>
#include <miopen/kernel_cache.hpp>
#include <miopen/logger.hpp>
#include <miopen/util.hpp>
#include <miopen/tensor.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

#define WG_SIZE (static_cast<size_t>(256))
#define MAX_ACTIVE_THREADS (64 * 4 * 64)
#define MAX_LOCAL_MEM 65536

namespace miopen {

float Im2d2ColGPU(const Handle& handle,
                  ConstData_t im,
                  const size_t im_offset,
                  const int c,
                  const int in_h,
                  const int in_w,
                  const int wei_h,
                  const int wei_w,
                  const int out_h,
                  const int out_w,
                  const int pad_h,
                  const int pad_w,
                  const int stride_h,
                  const int stride_w,
                  const int dilation_h,
                  const int dilation_w,
                  Data_t col,
                  miopenDataType_t type,
                  bool layoutNHWC,
                  const int num_groups = 1)
{
    std::string program_name = "MIOpenIm2d2Col.cpp";
    std::string kernel_name  = "Im2d2Col_v2";
    std::string layout_str   = layoutNHWC ? "NHWC" : "NCHW";

    // clang-format off
    std::string network_config =
        "c" + std::to_string(c) +
        "i" + std::to_string(in_h) +
        "_" + std::to_string(in_w) +
        "w" + std::to_string(wei_h) +
        "_" + std::to_string(wei_w) +
        "o" + std::to_string(out_h) +
        "_" + std::to_string(out_w) +
        "p" + std::to_string(pad_h) +
        "_" + std::to_string(pad_w) +
        "s" + std::to_string(stride_h) +
        "_" + std::to_string(stride_w) +
        "d" + std::to_string(dilation_h) +
        "_" + std::to_string(dilation_w) +
        "t" + std::to_string(type) +
        "g" + std::to_string(num_groups) +
        "layout" + layout_str;
    // clang-format on

    auto&& kernels = handle.GetKernels("miopenIm2d2Col", network_config);

    const int data_size_bound = c * in_h * in_w;

    // NHWC variants use the common argument list below. NCHW launch parameters are
    // shape-dependent, so rebuild that launch to supply its additional kernel arguments.
    if(!kernels.empty() && layoutNHWC)
    {
        auto kernel = kernels.front();
        kernel(data_size_bound,
               im,
               im_offset,
               in_h,
               in_w,
               wei_h,
               wei_w,
               out_h,
               out_w,
               pad_h,
               pad_w,
               stride_h,
               stride_w,
               dilation_h,
               dilation_w,
               col);
    }
    else
    {
        const int c_pack = c;

        std::string params;

        auto add_params = [&](const std::string& param) { params += param; };
        int num_ch_per_wg;
        if((out_h <= 8 && out_w <= 8) && (stride_h == 1 && stride_w == 1) && (c_pack % 4 == 0))
            num_ch_per_wg = 4;
        else
            num_ch_per_wg = 1;

        int tile_sz_x  = 32;
        int tile_sz_y  = 8;
        int num_blks_x = std::ceil(static_cast<float>(out_w) / static_cast<float>(tile_sz_x));
        int num_blks =
            num_blks_x *
            static_cast<int>(std::ceil(static_cast<float>(out_h) / static_cast<float>(tile_sz_y)));
        int local_mem_sz;
        if(num_ch_per_wg == 1)
        {
            local_mem_sz = ((tile_sz_x - 1) * stride_w + (wei_w - 1) * dilation_w + 1) *
                           ((tile_sz_y - 1) * stride_h + (wei_h - 1) * dilation_h + 1);
        }
        else
        {
            auto uprdTileX = static_cast<int>(
                std::ceil(static_cast<float>(tile_sz_x) / static_cast<float>(num_ch_per_wg)) - 1);
            auto uprdTileY = static_cast<int>(
                std::ceil(static_cast<float>(tile_sz_y) / static_cast<float>(num_ch_per_wg)) - 1);
            auto memXsize = (num_ch_per_wg * uprdTileX * stride_w + (wei_w - 1) * dilation_w + 1) *
                            ((tile_sz_y - 1) * stride_h + (wei_h - 1) * dilation_h + 1);
            auto memYsize = num_ch_per_wg *
                            ((tile_sz_x - 1) * stride_w + (wei_w - 1) * dilation_w + 1) *
                            (uprdTileY * stride_h + (wei_h - 1) * dilation_h + 1);
            local_mem_sz = static_cast<int>(std::max(memXsize, memYsize));
        }

        // adjust mapping for large kernel
        int type_size    = get_data_size(type);
        int extreme_case = num_ch_per_wg * ((wei_w - 1) * dilation_w + 1) *
                           ((wei_h - 1) * dilation_h + 1) * type_size;
        if(extreme_case > MAX_LOCAL_MEM)
        {
            if(!layoutNHWC)
            {
                add_params(" -DEXTREME_LARGE");
                add_params(" -DNUM_CH_TOTAL=" + std::to_string(c_pack));
            }
        }
        else if(!layoutNHWC)
        {
            while(local_mem_sz * type_size > MAX_LOCAL_MEM)
            {
                tile_sz_x  = tile_sz_x == 1 ? 1 : (tile_sz_y == 1 ? (tile_sz_x / 2) : tile_sz_x);
                tile_sz_y  = tile_sz_y == 1 ? 1 : (tile_sz_y / 2);
                num_blks_x = std::ceil(static_cast<float>(out_w) / static_cast<float>(tile_sz_x));
                num_blks   = num_blks_x * static_cast<int>(std::ceil(static_cast<float>(out_h) /
                                                                   static_cast<float>(tile_sz_y)));
                if(num_ch_per_wg == 1)
                {
                    local_mem_sz = ((tile_sz_x - 1) * stride_w + (wei_w - 1) * dilation_w + 1) *
                                   ((tile_sz_y - 1) * stride_h + (wei_h - 1) * dilation_h + 1);
                }
                else
                {
                    auto uprdTileX = static_cast<int>(std::ceil(static_cast<float>(tile_sz_x) /
                                                                static_cast<float>(num_ch_per_wg)) -
                                                      1);
                    auto uprdTileY = static_cast<int>(std::ceil(static_cast<float>(tile_sz_y) /
                                                                static_cast<float>(num_ch_per_wg)) -
                                                      1);
                    auto memXsize =
                        (num_ch_per_wg * uprdTileX * stride_w + (wei_w - 1) * dilation_w + 1) *
                        ((tile_sz_y - 1) * stride_h + (wei_h - 1) * dilation_h + 1);
                    auto memYsize = num_ch_per_wg *
                                    ((tile_sz_x - 1) * stride_w + (wei_w - 1) * dilation_w + 1) *
                                    (uprdTileY * stride_h + (wei_h - 1) * dilation_h + 1);
                    local_mem_sz = static_cast<int>(std::max(memXsize, memYsize));
                }
            }
        }
        if(!layoutNHWC)
            add_params(" -DLOCAL_MEM_SIZE=" + std::to_string(local_mem_sz));
        add_params(" -DSTRIDE_GT_1=" + std::to_string(static_cast<int>(stride_h * stride_w > 1)));
        add_params(" -DNUM_IM_BLKS_EQ_1=" + std::to_string(static_cast<int>(num_blks == 1)));
        add_params(" -DUSE_IM_OFF_GUARD=1"); // always one

        params += GetDataTypeKernelParams(type, handle.GetDeviceName());

        add_params(" -DLAYOUT_NHWC=" + std::to_string(static_cast<int>(layoutNHWC)));
        const int group_size_x = 256;
        size_t group_cnt = std::max(1, (c_pack / num_ch_per_wg)) * static_cast<size_t>(num_blks);

        size_t global_threads = group_size_x * group_cnt;

        bool use_64bit_buffer_index = false;
        use_64bit_buffer_index |= group_cnt > INT32_MAX;

        if(extreme_case > MAX_LOCAL_MEM)
        {
            // check get_global_id
            use_64bit_buffer_index |= global_threads > INT32_MAX;

            const size_t in_chw = 1LL * in_h * in_w * c_pack;
            use_64bit_buffer_index |= in_chw > INT32_MAX;

            const size_t out_hw = 1LL * out_h * out_w;
            use_64bit_buffer_index |= out_hw > INT32_MAX;

            const size_t col_row = 1LL * wei_w * wei_h * c_pack;

            const size_t tid = col_row * out_hw;
            use_64bit_buffer_index |= tid > INT32_MAX;
        }
        else
        {
            if(num_blks == 1 && stride_h * stride_w == 1)
            {
                const size_t im_off_id = 1LL * group_cnt * num_ch_per_wg * in_h * in_w;
                use_64bit_buffer_index |= im_off_id > INT32_MAX;

                const size_t col_y =
                    (1LL * group_cnt * num_ch_per_wg) * out_h * out_w * wei_h * wei_w;
                use_64bit_buffer_index |= col_y > INT32_MAX;

                // col_x= out_y * out_w + out_x;
                // out_y = group_size_x/out_w; out_x = group_size_x % out_w;
                //  = 255 / out_w * out_w + 255 % out_w;
                int col_x            = 255 + 255;
                const size_t col_off = col_y + col_x + (1LL * wei_h * wei_w) * out_h * out_w;
                use_64bit_buffer_index |= col_off > INT32_MAX;
            }
            else
            {
                const size_t im_off_id = 1LL * (group_cnt / num_blks) * in_h * in_w;
                use_64bit_buffer_index |= im_off_id > INT32_MAX;

                const size_t col_x = 1LL * (out_h + 256) * out_w + 256;
                use_64bit_buffer_index |= col_x > INT32_MAX;

                const size_t col_y = 1LL * c * out_h * out_w * wei_h * wei_w;
                use_64bit_buffer_index |= col_y > INT32_MAX;

                const size_t col_off = col_y + col_x + (1LL * wei_h * wei_w) * out_h * out_w;
                use_64bit_buffer_index |= col_off > INT32_MAX;
            }
        }

        if(use_64bit_buffer_index)
        {
            add_params(" -DUSE_LARGE_BUFFER_INDEX");
        }

        const std::vector<size_t> vld{group_size_x, 1, 1};
        if(layoutNHWC)
        {
            const bool use_aligned       = num_groups == 1;
            const bool use_channel_based = !use_aligned;

            add_params(" -DWEI_H=" + std::to_string(wei_h));
            add_params(" -DWEI_W=" + std::to_string(wei_w));
            add_params(" -DCHANNELS=" + std::to_string(c));
            add_params(" -DGROUPS=" + std::to_string(num_groups));

            std::vector<size_t> vgd;

            const int bytes_per_pixel = c * get_data_size(type);
            // The many-channel kernel processes 16, 8, or 4 contiguous bytes per thread.
            // Require the pixel stride to support the widest vectorization candidate.
            const int min_aligned_bytes = 16;

            bool selected = false;

            if(use_channel_based)
            {
                const int tile_out_h            = 16;
                const int tile_out_w            = 16;
                const int max_local_memory_size = MAX_LOCAL_MEM;

                const int im_rows_wg = (tile_out_h - 1) * stride_h + (wei_h - 1) * dilation_h + 1;
                const int im_cols_wg = (tile_out_w - 1) * stride_w + (wei_w - 1) * dilation_w + 1;
                const int local_memory_elements = im_rows_wg * im_cols_wg;
                const int local_memory_size     = local_memory_elements * get_data_size(type);

                if(local_memory_size > max_local_memory_size)
                {
                    // use output pixel based fallback
                    selected = false;
                }
                else
                {
                    add_params(" -DUSE_CHANNEL_BASED");
                    add_params(" -DLOCAL_MEM_SIZE=" + std::to_string(local_memory_elements));
                    add_params(" -DTILE_OUT_H=" + std::to_string(tile_out_h));
                    add_params(" -DTILE_OUT_W=" + std::to_string(tile_out_w));

                    const int tiles_out_h = integer_division_ceil(out_h, tile_out_h);
                    const int tiles_out_w = integer_division_ceil(out_w, tile_out_w);

                    vgd = {
                        c * std::size_t{group_size_x}, tiles_out_h, tiles_out_w}; // channel based
                    selected = true;
                }
            }
            else if(use_aligned && bytes_per_pixel >= min_aligned_bytes &&
                    bytes_per_pixel % min_aligned_bytes == 0)
            {

                // Keep enough independent blocks to occupy every CU before reducing
                // the amount of channel data processed by each thread.
                const size_t min_blocks = handle.GetMaxComputeUnits();

                int items_per_thread = 0;
                int threads_per_ch   = 0;
                bool flatten_k_w     = false;
                bool flatten_k_h     = false;
                size_t blocks        = 0;

                // Vary the bytes per thread so that we can reduce it if we don't have
                // enough blocks.
                for(int bytes_per_thread : {16, 8, 4})
                {
                    if(bytes_per_thread < get_data_size(type))
                    {
                        // Note: If the data type is too large for a single thread,
                        // just use the last configuration. This loop and the flatten k_h/k_w
                        // conditions are structured such that the block size should only
                        // increase, so if we exit here we either have no valid kernel (if the
                        // datatype size is larger than 16 bytes) or have a valid kernel of a
                        // larger bytes-per-thread count (otherwise).
                        break;
                    }

                    assert(bytes_per_pixel % bytes_per_thread == 0);
                    assert(min_aligned_bytes % bytes_per_thread == 0);

                    items_per_thread = bytes_per_thread / get_data_size(type);
                    assert(c % items_per_thread == 0);
                    threads_per_ch = c / items_per_thread;

                    vgd = {static_cast<size_t>(threads_per_ch) * out_w * out_h,
                           1,
                           1}; // outputpixel based, many channels

                    vgd[0] = integer_division_ceil(vgd[0], vld[0]) * vld[0];
                    blocks = integer_division_ceil(vgd[0], vld[0]);

                    flatten_k_w = false;
                    flatten_k_h = false;

                    // If we don't have enough blocks, flatten one of the kernel dimensions.
                    // Note: Flatten W first since its the inner loop.
                    if(blocks < min_blocks)
                    {
                        flatten_k_w = true;
                        vgd[1]      = wei_w;
                        blocks *= integer_division_ceil(vgd[1], vld[1]);
                    }

                    // If we STILL don't have enough blocks, flatten the other dimension
                    if(blocks < min_blocks)
                    {
                        flatten_k_h = true;
                        vgd[2]      = wei_h;
                        blocks *= integer_division_ceil(vgd[2], vld[2]);
                    }

                    if(blocks >= min_blocks)
                    {
                        break;
                    }
                }

                if(items_per_thread == 0)
                {
                    // We didn't manage to find a kernel that applies at all
                    // fall back to another implementation.
                    selected = false;
                }
                else
                {
                    add_params(" -DMANY_CHANNELS");

                    add_params(" -DITEMS_PER_THREAD=" + std::to_string(items_per_thread));
                    add_params(" -DTHREADS_PER_CH=" + std::to_string(threads_per_ch));

                    if(flatten_k_h)
                    {
                        add_params(" -DFLATTEN_WEI_H");
                    }

                    if(flatten_k_w)
                    {
                        add_params(" -DFLATTEN_WEI_W");
                    }

                    selected = true;
                }
            }

            if(!selected)
            {
                // OUTPUT PIXEL BASED VERSION
                vgd = {
                    static_cast<size_t>(out_h) * out_w * group_size_x, 1, 1}; // outputpixel based
            }

            assert(vgd.size() == 3);

            handle.AddKernel(
                "miopenIm2d2Col", network_config, program_name, kernel_name, vld, vgd, params)(
                data_size_bound,
                im,
                im_offset,
                in_h,
                in_w,
                wei_h,
                wei_w,
                out_h,
                out_w,
                pad_h,
                pad_w,
                stride_h,
                stride_w,
                dilation_h,
                dilation_w,
                col);
        }
        //}

        else
        {
            const std::vector<size_t> vgd{global_threads, 1, 1};
            handle.AddKernel(
                "miopenIm2d2Col", network_config, program_name, kernel_name, vld, vgd, params)(
                data_size_bound,
                im,
                im_offset,
                in_h,
                in_w,
                wei_h,
                wei_w,
                out_h,
                out_w,
                pad_h,
                pad_w,
                stride_h,
                stride_w,
                dilation_h,
                dilation_w,
                col,
                num_ch_per_wg,
                num_blks_x,
                num_blks,
                tile_sz_x,
                tile_sz_y);
        }
    }
    return handle.GetKernelTime();
}

float Im3d2ColGPU(const Handle& handle,
                  ConstData_t im,
                  const int im_offset,
                  const int im_c,
                  const int im_d,
                  const int im_h,
                  const int im_w,
                  const int wei_d,
                  const int wei_h,
                  const int wei_w,
                  const int out_d,
                  const int out_h,
                  const int out_w,
                  const int pad_d,
                  const int pad_h,
                  const int pad_w,
                  const int stride_d,
                  const int stride_h,
                  const int stride_w,
                  const int dilation_d,
                  const int dilation_h,
                  const int dilation_w,
                  Data_t col,
                  miopenDataType_t type,
                  bool layoutNHWC,
                  int num_groups)
{
    std::string program_name = "MIOpenIm3d2Col.cpp";
    std::string kernel_name  = "Im3d2Col";
    std::string layout_str   = layoutNHWC ? "NHWC" : "NCHW";
    // clang-format off
    std::string network_config =
        "c" + std::to_string(im_c) +
        "i" + std::to_string(im_d) +
        "_" + std::to_string(im_h) +
        "_" + std::to_string(im_w) +
        "w" + std::to_string(wei_d) +
        "_" + std::to_string(wei_h) +
        "_" + std::to_string(wei_w) +
        "p" + std::to_string(pad_d) +
        "_" + std::to_string(pad_h) +
        "_" + std::to_string(pad_w) +
        "s" + std::to_string(stride_d) +
        "_" + std::to_string(stride_h) +
        "_" + std::to_string(stride_w) +
        "d" + std::to_string(dilation_d) +
        "_" + std::to_string(dilation_h) +
        "_" + std::to_string(dilation_w) +
        "t" + std::to_string(type) +
        "g" + std::to_string(num_groups) +
        "layout" + layout_str;

    // clang-format on

    auto&& kernels = handle.GetKernels("miopenIm3d2Col", network_config);

    const uint64_t im_offset_pack  = im_offset;
    const uint64_t im_c_pack       = im_c;
    const uint64_t im_d_pack       = im_d;
    const uint64_t im_h_pack       = im_h;
    const uint64_t im_w_pack       = im_w;
    const uint64_t wei_d_pack      = wei_d;
    const uint64_t wei_h_pack      = wei_h;
    const uint64_t wei_w_pack      = wei_w;
    const uint64_t out_d_pack      = out_d;
    const uint64_t out_h_pack      = out_h;
    const uint64_t out_w_pack      = out_w;
    const uint64_t pad_d_pack      = pad_d;
    const uint64_t pad_h_pack      = pad_h;
    const uint64_t pad_w_pack      = pad_w;
    const uint64_t stride_d_pack   = stride_d;
    const uint64_t stride_h_pack   = stride_h;
    const uint64_t stride_w_pack   = stride_w;
    const uint64_t dilation_d_pack = dilation_d;
    const uint64_t dilation_h_pack = dilation_h;
    const uint64_t dilation_w_pack = dilation_w;

    if(!kernels.empty())
    {
        auto kernel = kernels.front();
        kernel(im,
               im_offset_pack,
               im_c_pack,
               im_d_pack,
               im_h_pack,
               im_w_pack,
               wei_d_pack,
               wei_h_pack,
               wei_w_pack,
               out_d_pack,
               out_h_pack,
               out_w_pack,
               pad_d_pack,
               pad_h_pack,
               pad_w_pack,
               stride_d_pack,
               stride_h_pack,
               stride_w_pack,
               dilation_d_pack,
               dilation_h_pack,
               dilation_w_pack,
               col);
    }
    else
    {
        std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());
        auto add_params    = [&](std::string param) {
            params += param;
            network_config += param;
        };
        add_params(" -DLAYOUT_NHWC=" + std::to_string(static_cast<int>(layoutNHWC)));
        add_params(" -DGROUPS=" + std::to_string(num_groups));

        // NCDHW: one "col" row per workgroup row, threads walk the output row with 32-bit
        // indices, so only when the output size and the row count fit in 32 bits.
        const std::size_t col_row_len = static_cast<std::size_t>(out_d) * out_h * out_w;
        const std::size_t col_rows    = static_cast<std::size_t>(im_c) * wei_d * wei_h * wei_w;
        const std::size_t int_max     = std::numeric_limits<int>::max();
        const bool by_rows = !layoutNHWC && col_row_len <= int_max && col_rows <= int_max;
        add_params(" -DIM3D2COL_ROWS=" + std::to_string(static_cast<int>(by_rows)));

        std::vector<size_t> vld;
        std::vector<size_t> vgd;
        if(by_rows)
        {
            const std::size_t local_threads = 256;
            const std::size_t blocks_x      = std::min<std::size_t>(
                ((col_row_len + 3) / 4 + local_threads - 1) / local_threads, 65536);
            const std::size_t grid_y = std::min<std::size_t>(col_rows, 65535);
            vld                      = {local_threads, 1, 1};
            vgd                      = {std::max<std::size_t>(blocks_x, 1) * local_threads,
                                        std::max<std::size_t>(grid_y, 1),
                                        1};
        }
        else
        {
            size_t global_threads = std::min(256 * static_cast<std::size_t>(out_d) * out_h * out_w *
                                                 im_c * wei_d * wei_h * wei_w / 8,
                                             static_cast<std::size_t>(256) * 1024);
            const size_t local_threads = std::min(global_threads, static_cast<std::size_t>(256));
            if(global_threads % local_threads != 0)
            {
                global_threads = ((global_threads / local_threads) + 1) * local_threads;
            }
            vld = {local_threads, 1, 1};
            vgd = {global_threads, 1, 1};
        }

        handle.AddKernel(
            "miopenIm3d2Col", network_config, program_name, kernel_name, vld, vgd, params)(
            im,
            im_offset_pack,
            im_c_pack,
            im_d_pack,
            im_h_pack,
            im_w_pack,
            wei_d_pack,
            wei_h_pack,
            wei_w_pack,
            out_d_pack,
            out_h_pack,
            out_w_pack,
            pad_d_pack,
            pad_h_pack,
            pad_w_pack,
            stride_d_pack,
            stride_h_pack,
            stride_w_pack,
            dilation_d_pack,
            dilation_h_pack,
            dilation_w_pack,
            col);
    }

    return handle.GetKernelTime();
}

float Col2Im2dGPU(const Handle& handle,
                  ConstData_t col,
                  const uint32_t out_h,
                  const uint32_t out_w,
                  const uint32_t wei_h,
                  const uint32_t wei_w,
                  const uint32_t pad_h,
                  const uint32_t pad_w,
                  const uint32_t stride_h,
                  const uint32_t stride_w,
                  const uint32_t dilation_h,
                  const uint32_t dilation_w,
                  const uint32_t in_c,
                  const uint32_t in_h,
                  const uint32_t in_w,
                  Data_t im,
                  uint32_t im_offset,
                  miopenDataType_t type,
                  bool layoutNHWC,
                  const int num_groups = 1)
{
    std::string program_name = "MIOpenCol2Im2d.cpp";
    std::string kernel_name  = "Col2Im2dU";
    std::string layout_str   = layoutNHWC ? "NHWC" : "NCHW";

    // clang-format off
    std::string network_config =
        "c" + std::to_string(in_c) +
        "in_h" + std::to_string(in_h) +
        "in_w" + std::to_string(in_w) +
        "groups" + std::to_string(num_groups) +
        "y" + std::to_string(wei_h) +
        "x" + std::to_string(wei_w) +
        "p" + std::to_string(pad_h) +
        "q" + std::to_string(pad_w) +
        "u" + std::to_string(stride_h) +
        "v" + std::to_string(stride_w) +
        "l" + std::to_string(dilation_h) +
        "j" + std::to_string(dilation_w) +
        "t" + std::to_string(type) +
        "layout" + layout_str;
    // clang-format on

    auto&& kernels = handle.GetKernels("miopenCol2Im2d", network_config);

    if(!kernels.empty())
    {
        auto kernel = kernels.front();
        kernel(col,
               out_h,
               out_w,
               wei_h,
               wei_w,
               pad_h,
               pad_w,
               stride_h,
               stride_w,
               dilation_h,
               dilation_w,
               in_c,
               in_h,
               in_w,
               im,
               im_offset);
    }
    else
    {
        std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());

        size_t global_threads = static_cast<size_t>(in_c) * in_h * in_w;
        size_t local_threads  = std::min(WG_SIZE, global_threads);
        if(global_threads % local_threads != 0)
        {
            global_threads = ((global_threads / local_threads) + 1) * local_threads;
        }
        const std::vector<size_t> vgd{global_threads, 1, 1};
        const std::vector<size_t> vld{local_threads, 1, 1};

        auto Is64BitIndexRequired = [&]() -> int {
            const auto im_ch_max     = global_threads / static_cast<size_t>(in_w * in_h);
            const auto ch_offset_max = im_ch_max * out_w * out_h * wei_w * wei_h;
            MIOPEN_LOG_T("global_threads, out_h, out_w, wei_h, wei_w = "
                         << '{' << global_threads << ',' << out_h << ',' << out_w << ',' << wei_h
                         << ',' << wei_w << '}' << " ch_offset_max = " << ch_offset_max);
            return (ch_offset_max > 0xffffffffULL) ? 1 : 0;
        };

        params += " -DMIOPEN_USE_64BIT_INDEX=" + std::to_string(Is64BitIndexRequired());
        params += " -DLAYOUT_NHWC=" + std::to_string(static_cast<int>(layoutNHWC));
        params += " -DGROUPS=" + std::to_string(num_groups);

        handle.AddKernel(
            "miopenCol2Im2d", network_config, program_name, kernel_name, vld, vgd, params)(
            col,
            out_h,
            out_w,
            wei_h,
            wei_w,
            pad_h,
            pad_w,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
            in_c,
            in_h,
            in_w,
            im,
            im_offset);
    }
    return handle.GetKernelTime();
}

float Col2Im3dGPU(const Handle& handle,
                  ConstData_t col,
                  const uint32_t out_d,
                  const uint32_t out_h,
                  const uint32_t out_w,
                  const uint32_t wei_d,
                  const uint32_t wei_h,
                  const uint32_t wei_w,
                  const uint32_t pad_d,
                  const uint32_t pad_h,
                  const uint32_t pad_w,
                  const uint32_t stride_d,
                  const uint32_t stride_h,
                  const uint32_t stride_w,
                  const uint32_t dilation_d,
                  const uint32_t dilation_h,
                  const uint32_t dilation_w,
                  const uint32_t in_c,
                  const uint32_t in_d,
                  const uint32_t in_h,
                  const uint32_t in_w,
                  Data_t im,
                  const uint64_t im_offset,
                  miopenDataType_t type,
                  bool layoutNHWC,
                  const uint32_t num_groups)
{
    std::string layout_str   = layoutNHWC ? "NHWC" : "NCHW";
    std::string program_name = "MIOpenCol2Im3d.cpp";
    std::string kernel_name  = "Col2Im3dU";

    // clang-format off
    std::string network_config =
        "c" + std::to_string(in_c) +
        "i" + std::to_string(in_d) +
        "_" + std::to_string(in_h) +
        "_" + std::to_string(in_w) +
        "w" + std::to_string(wei_d) +
        "_" + std::to_string(wei_h) +
        "_" + std::to_string(wei_w) +
        "p" + std::to_string(pad_d) +
        "_" + std::to_string(pad_h) +
        "_" + std::to_string(pad_w) +
        "s" + std::to_string(stride_d) +
        "_" + std::to_string(stride_h) +
        "_" + std::to_string(stride_w) +
        "d" + std::to_string(dilation_d) +
        "_" + std::to_string(dilation_h) +
        "_" + std::to_string(dilation_w) +
        "g" + std::to_string(num_groups) +
        "t" + std::to_string(type) +
        "layout" + layout_str;;
    // clang-format on

    auto&& kernels = handle.GetKernels("miopenCol2Im3d", network_config);

    if(!kernels.empty())
    {
        auto kernel = kernels.front();
        kernel(col,
               out_d,
               out_h,
               out_w,
               wei_d,
               wei_h,
               wei_w,
               pad_d,
               pad_h,
               pad_w,
               stride_d,
               stride_h,
               stride_w,
               dilation_d,
               dilation_h,
               dilation_w,
               in_c,
               in_d,
               in_h,
               in_w,
               im,
               im_offset);
    }
    else
    {
        std::size_t index_size = static_cast<size_t>(in_c) * out_d * out_h * out_w * wei_d * wei_w *
                                 wei_h * sizeof(ConstData_t);

        const bool use_64_bit_index = index_size > 0xffffffffULL;

        std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());

        params += use_64_bit_index ? " -DMIOPEN_USE_64BIT_INDEX=1" : " -DMIOPEN_USE_64BIT_INDEX=0";
        params += " -DLAYOUT_NHWC=" + std::to_string(static_cast<int>(layoutNHWC));
        params += " -DGROUPS=" + std::to_string(num_groups);

        size_t global_threads = static_cast<size_t>(in_c) * in_d * in_h * in_w;
        size_t local_threads  = std::min(WG_SIZE, global_threads);
        if(global_threads % local_threads != 0)
        {
            global_threads = ((global_threads / local_threads) + 1) * local_threads;
        }
        const std::vector<size_t> vgd{global_threads, 1, 1};
        const std::vector<size_t> vld{local_threads, 1, 1};

        handle.AddKernel(
            "miopenCol2Im3d", network_config, program_name, kernel_name, vld, vgd, params)(
            col,
            out_d,
            out_h,
            out_w,
            wei_d,
            wei_h,
            wei_w,
            pad_d,
            pad_h,
            pad_w,
            stride_d,
            stride_h,
            stride_w,
            dilation_d,
            dilation_h,
            dilation_w,
            in_c,
            in_d,
            in_h,
            in_w,
            im,
            im_offset);
    }
    return handle.GetKernelTime();
}

float Col2Im3dGPUBatched(const Handle& handle,
                         ConstData_t col,
                         uint32_t out_d,
                         uint32_t out_h,
                         uint32_t out_w,
                         uint32_t wei_d,
                         uint32_t wei_h,
                         uint32_t wei_w,
                         uint32_t pad_d,
                         uint32_t pad_h,
                         uint32_t pad_w,
                         uint32_t stride_d,
                         uint32_t stride_h,
                         uint32_t stride_w,
                         uint32_t dilation_d,
                         uint32_t dilation_h,
                         uint32_t dilation_w,
                         uint32_t in_c,
                         uint32_t in_d,
                         uint32_t in_h,
                         uint32_t in_w,
                         uint32_t batch_count,
                         uint64_t col_batch_stride,
                         Data_t im,
                         uint64_t im_batch_stride,
                         uint64_t im_offset,
                         miopenDataType_t type)
{
    std::string program_name = "MIOpenCol2Im3d.cpp";
    std::string kernel_name  = "Col2Im3dUBatched";

    // clang-format off
    std::string network_config =
        "c" + std::to_string(in_c) +
        "i" + std::to_string(in_d) +
        "_" + std::to_string(in_h) +
        "_" + std::to_string(in_w) +
        "w" + std::to_string(wei_d) +
        "_" + std::to_string(wei_h) +
        "_" + std::to_string(wei_w) +
        "p" + std::to_string(pad_d) +
        "_" + std::to_string(pad_h) +
        "_" + std::to_string(pad_w) +
        "s" + std::to_string(stride_d) +
        "_" + std::to_string(stride_h) +
        "_" + std::to_string(stride_w) +
        "d" + std::to_string(dilation_d) +
        "_" + std::to_string(dilation_h) +
        "_" + std::to_string(dilation_w) +
        "t" + std::to_string(type);
    // clang-format on

    auto&& kernels = handle.GetKernels("miopenCol2Im3dBatched", network_config);

    if(!kernels.empty())
    {
        auto kernel = kernels.front();
        kernel(col,
               out_d,
               out_h,
               out_w,
               wei_d,
               wei_h,
               wei_w,
               pad_d,
               pad_h,
               pad_w,
               stride_d,
               stride_h,
               stride_w,
               dilation_d,
               dilation_h,
               dilation_w,
               in_c,
               in_d,
               in_h,
               in_w,
               batch_count,
               col_batch_stride,
               im,
               im_batch_stride,
               im_offset);
    }
    else
    {
        std::size_t index_size = static_cast<size_t>(batch_count) * in_c * out_d * out_h * out_w *
                                 wei_d * wei_w * wei_h * sizeof(ConstData_t);

        const bool use_64_bit_index = index_size > 0xffffffffULL;

        std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());
        params += use_64_bit_index ? " -DMIOPEN_USE_64BIT_INDEX=1" : " -DMIOPEN_USE_64BIT_INDEX=0";
        // Force a distinct code-object cache key for the batched entry point.
        params += " -DMIOPEN_COL2IM3D_BATCHED_VARIANT=1";

        size_t global_threads =
            static_cast<size_t>(batch_count) * static_cast<size_t>(in_c) * in_d * in_h * in_w;
        size_t local_threads = std::min(WG_SIZE, global_threads);
        if(global_threads % local_threads != 0)
        {
            global_threads = ((global_threads / local_threads) + 1) * local_threads;
        }
        const std::vector<size_t> vgd{global_threads, 1, 1};
        const std::vector<size_t> vld{local_threads, 1, 1};

        handle.AddKernel(
            "miopenCol2Im3dBatched", network_config, program_name, kernel_name, vld, vgd, params)(
            col,
            out_d,
            out_h,
            out_w,
            wei_d,
            wei_h,
            wei_w,
            pad_d,
            pad_h,
            pad_w,
            stride_d,
            stride_h,
            stride_w,
            dilation_d,
            dilation_h,
            dilation_w,
            in_c,
            in_d,
            in_h,
            in_w,
            batch_count,
            col_batch_stride,
            im,
            im_batch_stride,
            im_offset);
    }
    return handle.GetKernelTime();
}

float Im2ColGPU(const Handle& handle,
                std::size_t spatial_dim,
                ConstData_t im,
                std::size_t im_offset,
                std::size_t in_c,
                const std::vector<size_t>& in_spatial,
                const std::vector<size_t>& wei_spatial,
                const std::vector<size_t>& out_spatial,
                const std::vector<int>& pad_spatial,
                const std::vector<int>& stride_spatial,
                const std::vector<int>& dilation_spatial,
                Data_t col,
                miopenDataType_t type,
                bool layoutNHWC,
                int num_groups)
{
    switch(spatial_dim)
    {
    case 2: {
        return Im2d2ColGPU(handle,
                           im,
                           im_offset,
                           in_c,
                           in_spatial[0],
                           in_spatial[1],
                           wei_spatial[0],
                           wei_spatial[1],
                           out_spatial[0],
                           out_spatial[1],
                           pad_spatial[0],
                           pad_spatial[1],
                           stride_spatial[0],
                           stride_spatial[1],
                           dilation_spatial[0],
                           dilation_spatial[1],
                           col,
                           type,
                           layoutNHWC,
                           num_groups);
    }
    case 3: {
        return Im3d2ColGPU(handle,
                           im,
                           im_offset,
                           in_c,
                           in_spatial[0],
                           in_spatial[1],
                           in_spatial[2],
                           wei_spatial[0],
                           wei_spatial[1],
                           wei_spatial[2],
                           out_spatial[0],
                           out_spatial[1],
                           out_spatial[2],
                           pad_spatial[0],
                           pad_spatial[1],
                           pad_spatial[2],
                           stride_spatial[0],
                           stride_spatial[1],
                           stride_spatial[2],
                           dilation_spatial[0],
                           dilation_spatial[1],
                           dilation_spatial[2],
                           col,
                           type,
                           layoutNHWC,
                           num_groups);
    }
    default: {
        MIOPEN_THROW("unsupported convolution dimension");
    }
    }
}

float Col2ImGPU(const Handle& handle,
                std::size_t spatial_dim,
                ConstData_t col,
                const std::vector<size_t>& out_spatial,
                const std::vector<size_t>& wei_spatial,
                const std::vector<int>& pad_spatial,
                const std::vector<int>& stride_spatial,
                const std::vector<int>& dilation_spatial,
                std::size_t in_c,
                const std::vector<size_t>& in_spatial,
                Data_t im,
                std::size_t im_offset,
                miopenDataType_t type,
                bool layoutNHWC,
                const int num_groups)
{
    switch(spatial_dim)
    {
    case 2: {
        return Col2Im2dGPU(handle,
                           col,
                           out_spatial[0],
                           out_spatial[1],
                           wei_spatial[0],
                           wei_spatial[1],
                           static_cast<uint32_t>(pad_spatial[0]),
                           static_cast<uint32_t>(pad_spatial[1]),
                           static_cast<uint32_t>(stride_spatial[0]),
                           static_cast<uint32_t>(stride_spatial[1]),
                           static_cast<uint32_t>(dilation_spatial[0]),
                           static_cast<uint32_t>(dilation_spatial[1]),
                           in_c,
                           in_spatial[0],
                           in_spatial[1],
                           im,
                           im_offset,
                           type,
                           layoutNHWC,
                           num_groups);
    }
    case 3: {
        return Col2Im3dGPU(handle,
                           col,
                           out_spatial[0],
                           out_spatial[1],
                           out_spatial[2],
                           wei_spatial[0],
                           wei_spatial[1],
                           wei_spatial[2],
                           static_cast<uint32_t>(pad_spatial[0]),
                           static_cast<uint32_t>(pad_spatial[1]),
                           static_cast<uint32_t>(pad_spatial[2]),
                           static_cast<uint32_t>(stride_spatial[0]),
                           static_cast<uint32_t>(stride_spatial[1]),
                           static_cast<uint32_t>(stride_spatial[2]),
                           static_cast<uint32_t>(dilation_spatial[0]),
                           static_cast<uint32_t>(dilation_spatial[1]),
                           static_cast<uint32_t>(dilation_spatial[2]),
                           in_c,
                           in_spatial[0],
                           in_spatial[1],
                           in_spatial[2],
                           im,
                           im_offset,
                           type,
                           layoutNHWC,
                           num_groups);
    }
    default: {
        MIOPEN_THROW("unsupported convolution dimension");
    }
    }

    MIOPEN_THROW("unsupported convolution dimension");
}

float transpose_NCHW2CNHW(const Handle& handle,
                          int n,
                          int c,
                          int h_in,
                          int w_in,
                          int h_out,
                          int w_out,
                          ConstData_t in,
                          Data_t out,
                          std::size_t in_offset,
                          std::size_t out_offset,
                          int h_stride,
                          int w_stride,
                          miopenDataType_t type)
{

    std::string program_name = "MIOpenUtilKernels4.cpp";

    std::string network_config = "t" + std::to_string(type);

    std::string kernel_name = "transpose_NCHW2CNHW";

    std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());

    if(h_stride == 1 && w_stride == 1 && type == miopenFloat)
    {
        kernel_name += "_V1";

        int RD_BLCK   = ((h_in * w_in) % 4 == 0) ? 4 : ((h_in * w_in) % 2 == 0) ? 2 : 1;
        int HW_RD     = (h_in * w_in) / RD_BLCK;
        size_t MAP_RD = static_cast<size_t>(HW_RD) * c;
        // size_t lcl_size0 = WG_SIZE; //((MAP_RD + 63)/64 < 4) ? ((MAP_RD + 63)/64)*64 : 256;

        std::string READ_TYPE = (RD_BLCK == 1) ? "float" : "float" + std::to_string(RD_BLCK);

        const std::vector<size_t> vld{std::min(MAP_RD, WG_SIZE), 1, 1};
        std::vector<size_t> vgd{MAP_RD, 1, 1};
        if(vgd[0] % vld[0] != 0)
        {
            vgd[0] = ((vgd[0] / vld[0]) + 1) * vld[0];
        }

        if(MAP_RD < static_cast<size_t>(MAX_ACTIVE_THREADS))
        {
            vgd[1] = static_cast<size_t>(n);
            kernel_name += "_2D_WG";
        }
        else
        {
            kernel_name += "_1D_WG";
        }

        kernel_name += "_" + READ_TYPE;
        kernel_name += "_off64";

        auto&& kernels = handle.GetKernels(kernel_name, network_config);
        if(!kernels.empty())
        {
            auto kernel = kernels.front();
            kernel.SetLocalDims(vld[0], vld[1], vld[2]);
            kernel.SetGlobalDims(vgd[0], vgd[1], vgd[2]);
            kernel(in, out, in_offset, out_offset, RD_BLCK, HW_RD, n, c, h_in, w_in);
        }
        else
        {
            handle.AddKernel(
                kernel_name, network_config, program_name, kernel_name, vld, vgd, params)(
                in, out, in_offset, out_offset, RD_BLCK, HW_RD, n, c, h_in, w_in);
        }
    }
    else
    {
        kernel_name += "_V2";

        const int hw_in  = h_in * w_in;
        const int hw_out = h_out * w_out;

        size_t gd0 = static_cast<size_t>(h_out) * w_out;
        std::vector<size_t> vgd{gd0, 1, static_cast<size_t>(c)};
        const std::vector<size_t> vld{std::min(WG_SIZE, gd0), 1, 1};
        if(vgd[0] % vld[0] != 0)
        {
            vgd[0] = ((vgd[0] / vld[0]) + 1) * vld[0];
        }

        kernel_name += "_2D_WG";

        kernel_name += "_off64";

        auto&& kernels = handle.GetKernels(kernel_name, network_config);
        if(!kernels.empty())
        {
            auto kernel = kernels.front();
            kernel.SetLocalDims(vld[0], vld[1], vld[2]);
            kernel.SetGlobalDims(vgd[0], vgd[1], vgd[2]);
            kernel(in,
                   out,
                   in_offset,
                   out_offset,
                   w_in,
                   w_out,
                   n,
                   c,
                   h_stride,
                   w_stride,
                   hw_in,
                   hw_out);
        }
        else
        {
            handle.AddKernel(
                kernel_name, network_config, program_name, kernel_name, vld, vgd, params)(
                in,
                out,
                in_offset,
                out_offset,
                w_in,
                w_out,
                n,
                c,
                h_stride,
                w_stride,
                hw_in,
                hw_out);
        }
    }

    return handle.GetKernelTime();
}

float transpose_CNHW2NCHW(const Handle& handle,
                          int n,
                          int c,
                          int h_out,
                          int w_out,
                          int h_in,
                          int w_in,
                          ConstData_t in,
                          Data_t out,
                          std::size_t in_offset,
                          std::size_t out_offset,
                          int h_stride,
                          int w_stride,
                          miopenDataType_t type)
{

    std::string program_name = "MIOpenUtilKernels4.cpp";

    std::string network_config = "t" + std::to_string(type);

    std::string kernel_name = "transpose_CNHW2NCHW";

    std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());

    if(h_stride == 1 && w_stride == 1 && type == miopenFloat)
    {
        kernel_name += "_V1";

        int RD_BLCK   = ((h_out * w_out) % 4 == 0) ? 4 : ((h_out * w_out) % 2 == 0) ? 2 : 1;
        int HW_RD     = (h_out * w_out) / RD_BLCK;
        size_t MAP_RD = static_cast<size_t>(HW_RD) * c;
        // size_t lcl_size0 = WG_SIZE; //((MAP_RD + 63)/64 < 4) ? ((MAP_RD + 63)/64)*64 : 256;

        std::string READ_TYPE = (RD_BLCK == 1) ? "float" : "float" + std::to_string(RD_BLCK);

        const std::vector<size_t> vld{std::min(MAP_RD, WG_SIZE), 1, 1};
        std::vector<size_t> vgd{MAP_RD, 1, 1};
        if(vgd[0] % vld[0] != 0)
        {
            vgd[0] = ((vgd[0] / vld[0]) + 1) * vld[0];
        }

        if(MAP_RD < static_cast<size_t>(MAX_ACTIVE_THREADS))
        {
            vgd[1] = static_cast<size_t>(n);
            kernel_name += "_2D_WG";
        }
        else
        {
            kernel_name += "_1D_WG";
        }

        kernel_name += "_" + READ_TYPE;
        kernel_name += "_off64";

        auto&& kernels = handle.GetKernels(kernel_name, network_config);
        if(!kernels.empty())
        {
            auto kernel = kernels.front();
            kernel.SetLocalDims(vld[0], vld[1], vld[2]);
            kernel.SetGlobalDims(vgd[0], vgd[1], vgd[2]);
            kernel(in, out, in_offset, out_offset, RD_BLCK, HW_RD, n, c, h_out, w_out);
        }
        else
        {
            handle.AddKernel(
                kernel_name, network_config, program_name, kernel_name, vld, vgd, params)(
                in, out, in_offset, out_offset, RD_BLCK, HW_RD, n, c, h_out, w_out);
        }
    }
    else
    {
        kernel_name += "_V2";

        size_t gd0 = static_cast<size_t>(h_out) * w_out;
        const std::vector<size_t> vld{std::min(gd0, WG_SIZE), 1, 1};
        std::vector<size_t> vgd{gd0, 1, static_cast<size_t>(c)};
        if(vgd[0] % vld[0] != 0)
        {
            vgd[0] = ((vgd[0] / vld[0]) + 1) * vld[0];
        }

        kernel_name += "_2D_WG";

        /// After switching to 64-bit offsets, do not use old kernels
        /// from the binary cache that use 32-bit offsets.
        /// See https://github.com/ROCm/MIOpen/pull/2613#issuecomment-1864781888
        /// for details.
        kernel_name += "_off64";

        const int hw_in  = h_in * w_in;
        const int hw_out = h_out * w_out;

        auto&& kernels = handle.GetKernels(kernel_name, network_config);
        if(!kernels.empty())
        {
            auto kernel = kernels.front();
            kernel.SetLocalDims(vld[0], vld[1], vld[2]);
            kernel.SetGlobalDims(vgd[0], vgd[1], vgd[2]);
            kernel(in,
                   out,
                   in_offset,
                   out_offset,
                   w_in,
                   w_out,
                   n,
                   c,
                   h_stride,
                   w_stride,
                   hw_in,
                   hw_out);
        }
        else
        {
            handle.AddKernel(
                kernel_name, network_config, program_name, kernel_name, vld, vgd, params)(
                in,
                out,
                in_offset,
                out_offset,
                w_in,
                w_out,
                n,
                c,
                h_stride,
                w_stride,
                hw_in,
                hw_out);
        }
    }

    return handle.GetKernelTime();
}

// NCHW (or NCDHW) to NCHW_C4 (or NCDHW_C4)
float transpose_NCHW2Vec(const Handle& handle,
                         const std::vector<std::size_t>& lens,
                         ConstData_t in,
                         Data_t out,
                         std::size_t vec_size,
                         bool trans,
                         bool forward,
                         const void* alpha,
                         const void* beta)
{
    std::string program_name = "MIOpenUtilKernels5.cpp";

    if(!(vec_size == 2 || vec_size == 4))
    {
        MIOPEN_THROW("Only support type half and int8!");
    }

    const auto alpha_fp = *(static_cast<const float*>(alpha));
    const auto beta_fp  = *(static_cast<const float*>(beta));

    const auto n = lens[0];
    const auto c = lens[1];

    // "hw" is for any-D spatial data
    const auto hw = std::accumulate(
        lens.begin() + 2, lens.end(), std::size_t(1), std::multiplies<std::size_t>());

    // clang-format off
    std::string network_config =
        "n" + std::to_string(n) +
        "c" + std::to_string(c) +
        "hw" + std::to_string(hw) +
        "t" + std::to_string(static_cast<int>(trans)) +
        "v" + std::to_string(vec_size) +
        "f" + std::to_string(static_cast<int>(forward)) + "alp" + std::to_string(alpha_fp) + "beta" +
            std::to_string(beta_fp);
    // clang-format on

    std::string algo_name = "transpose_NCHWVecForward";

    auto&& kernels = handle.GetKernels(algo_name, network_config);

    if(!kernels.empty())
    {
        auto kernel = kernels.front();
        kernel(in, out);
    }
    else
    {
        auto n_vec = (trans && (n % vec_size != 0)) ? (n + (vec_size - n % vec_size)) : n;
        auto c_vec = (!trans && (c % vec_size != 0)) ? (c + (vec_size - c % vec_size)) : c;

        std::string kernel_name = "TransposeNCHW2Vec";

        int RD_BLCK   = ((hw) % (vec_size * 2) == 0) ? static_cast<int>(vec_size) * 2
                                                     : static_cast<int>(vec_size);
        int HW_RD     = (static_cast<int>(hw) + RD_BLCK - 1) / RD_BLCK;
        size_t MAP_RD = HW_RD * (trans ? c : (c_vec / vec_size));

        std::string READ_TYPE =
            (RD_BLCK == vec_size) ? "uint" : "uint" + std::to_string(RD_BLCK / vec_size);
        int WR_BLCK            = RD_BLCK * static_cast<int>(vec_size);
        std::string WRITE_TYPE = "uint" + std::to_string(WR_BLCK / vec_size);

        std::string params;
        params += " -DMIOPEN_DEF_FORWARD=" + std::to_string(static_cast<int>(forward));
        params += " -DMIOPEN_DEF_N=" + std::to_string(n);
        params += " -DMIOPEN_DEF_C=" + std::to_string(c);
        params += " -DMIOPEN_DEF_HW=" + std::to_string(hw);
        params += " -DMIOPEN_DEF_CHW=" + std::to_string(c * hw);
        params += " -DMIOPEN_DEF_VEC_SIZE=" + std::to_string(vec_size);
        params += vec_size == 4 ? " -DMIOPEN_DEF_DATA_TYPE=char" : " -DMIOPEN_DEF_DATA_TYPE=ushort";

        params += " -DMIOPEN_DEF_TRANS=" + std::to_string(static_cast<int>(trans));
        if(trans)
        {
            params += " -DMIOPEN_DEF_NHW_OUT=" + std::to_string(n_vec * hw);
            params += " -DMIOPEN_DEF_N_OUT=" + std::to_string(n_vec);
            params +=
                " -DMIOPEN_DEF_IS_N_ODD=" + std::to_string(static_cast<int>((n % vec_size) != 0));
        }
        else
        {
            params += " -DMIOPEN_DEF_CHW_OUT=" + std::to_string(c_vec * hw);
            params +=
                " -DMIOPEN_DEF_IS_C_ODD=" + std::to_string(static_cast<int>((c % vec_size) != 0));
        }

        params +=
            " -DMIOPEN_DEF_IS_HW_ODD=" + std::to_string(static_cast<int>(((hw) % vec_size) != 0));
        params += " -DMIOPEN_DEF_RD_BLCK=" + std::to_string(RD_BLCK);
        params += " -DMIOPEN_DEF_WR_BLCK=" + std::to_string(WR_BLCK);
        params += " -DMIOPEN_DEF_HW_RD=" + std::to_string(HW_RD);
        params += " -DMIOPEN_DEF_MAP_RD=" + std::to_string(MAP_RD);
        params += " -DMIOPEN_DEF_READ_TYPE=" + READ_TYPE;
        params += " -DMIOPEN_DEF_WRITE_TYPE=" + WRITE_TYPE;

        if(!float_equal(alpha_fp, 1.0))
            params += " -DMIOPEN_DEF_USE_ALPHA=1";

        if(!float_equal(beta_fp, 0))
            params += " -DMIOPEN_DEF_USE_BETA=1";

        const size_t gd0 = MAP_RD;
        size_t gd1;

        /// disable iteration of n due to perf degrade
        /// \to-do fix the perf issue
        // if(gd0 < MAX_ACTIVE_THREADS)
        {
            gd1 = trans ? static_cast<size_t>(n_vec / vec_size) : static_cast<size_t>(n);
            params += " -DMIOPEN_DEF_IS_2D_WG=1";
        }
        // else
        //{
        // gd1 = 1;
        // params += " -DMIOPEN_DEF_IS_2D_WG=0";
        // params += " -DMIOPEN_DEF_GD_1=" + std::to_string(gd1);
        //}

        const std::vector<size_t> vld{std::min(WG_SIZE, gd0), 1, 1};
        std::vector<size_t> vgd{
            (gd0 + vld[0] - 1) / vld[0] * vld[0], (gd1 + vld[1] - 1) / vld[1] * vld[1], 1};

        handle.AddKernel(algo_name, network_config, program_name, kernel_name, vld, vgd, params)(
            in, out, alpha_fp, beta_fp);
    }

    return handle.GetKernelTime();
}

float transpose_packed_MN2NM(const Handle& handle,
                             int m,
                             int n,
                             std::size_t in_offset,
                             std::size_t out_offset,
                             ConstData_t in,
                             Data_t out,
                             miopenDataType_t type)
{

    std::string program_name = "MIOpenUtilKernels4.cpp";

    std::string network_config = "t" + std::to_string(type);

    std::string kernel_name = "transpose_packed_MN2NM_off64";

    auto&& kernels = handle.GetKernels(kernel_name, network_config);

    std::string params = GetDataTypeKernelParams(type, handle.GetDeviceName());

    if(type != miopenInt8)
    {
        MIOPEN_THROW("transpose_packed_MN2NM only meant for int8 variants.");
    }

    size_t gd0 = static_cast<size_t>(m) * n;
    const std::vector<size_t> vld{std::min(WG_SIZE, gd0), 1, 1};
    std::vector<size_t> vgd{(((gd0 + (vld[0] - 1)) / vld[0]) * vld[0]), 1, 1};

    if(!kernels.empty())
    {
        auto kernel = kernels.front();
        kernel.SetLocalDims(vld[0], vld[1], vld[2]);
        kernel.SetGlobalDims(vgd[0], vgd[1], vgd[2]);
        kernel(in, out, n, m, in_offset, out_offset);
    }
    else
    {
        handle.AddKernel(kernel_name, network_config, program_name, kernel_name, vld, vgd, params)(
            in, out, n, m, in_offset, out_offset);
    }

    return handle.GetKernelTime();
}
} // namespace miopen
