// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "../common_test_header.hpp"

#include <rocprim/device/config_types.hpp>

#include <hip/hip_runtime.h>

using rocprim::detail::target_arch;

// all the dispatch related functions from config_types.hpp are tested in test_config_dispatch.hpp

TEST(RocprimConfigTypesTests, GetTargetGPUFromName)
{
    using rocprim::detail::get_target_gpu_from_name;
    using rocprim::detail::gpu;

    static_assert(get_target_gpu_from_name("RX 9070") == gpu::rx9070);
    static_assert(get_target_gpu_from_name("foo RX 6900 bar") == gpu::rx6900);
    static_assert(get_target_gpu_from_name("doesn't exist") == gpu::generic);
}

TEST(RocprimConfigTypesTests, GetDeviceArch)
{
    using rocprim::detail::get_device_arch;
    using rocprim::detail::target_arch;

    int device_id = test_common_utils::obtain_device_from_ctest();
    HIP_CHECK(hipSetDevice(device_id));

    rocprim::detail::target_arch arch;
    HIP_CHECK(get_device_arch(device_id, arch));

    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device_id));

    rocprim::detail::target_arch expected_arch = rocprim::detail::parse_gcn_arch(props.gcnArchName);
    ASSERT_EQ(arch, expected_arch);

    // out of bounds check
    ASSERT_NE(get_device_arch(-1, arch), hipError_t::hipSuccess);
}

TEST(RocprimConfigTypesTests, HostTargetGPU)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    HIP_CHECK(hipSetDevice(device_id));

    hipStream_t stream = hipStreamDefault;
    HIP_CHECK(hipStreamCreate(&stream));

    rocprim::detail::gpu gpu;
    HIP_CHECK(rocprim::detail::host_target_gpu(stream, gpu));

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));

    rocprim::detail::gpu expected_gpu = rocprim::detail::get_target_gpu_from_name(prop.name);
    ASSERT_EQ(gpu, expected_gpu);

    HIP_CHECK(hipStreamDestroy(stream));
}

TEST(RocprimConfigTypesTests, GetHostWarpSizeFromStream)
{
    using namespace rocprim;

    int device_id = test_common_utils::obtain_device_from_ctest();
    HIP_CHECK(hipSetDevice(device_id));

    hipStream_t stream = hipStreamDefault;
    HIP_CHECK(hipStreamCreate(&stream));

    unsigned int warp_size;
    HIP_CHECK(host_warp_size(stream, warp_size));

    unsigned int expected_warp_size;
    HIP_CHECK(host_warp_size(device_id, expected_warp_size));

    ASSERT_EQ(warp_size, expected_warp_size);

    HIP_CHECK(hipStreamDestroy(stream));
}

TEST(RocprimConfigTypesTests, BlockSizeSoftLimitPerArch)
{
    using rocprim::detail::fallback_block_size;
    using rocprim::detail::max_lds_per_block;

    static_assert(max_lds_per_block(target_arch::unknown) == 64 * 1024);
    static_assert(max_lds_per_block(target_arch::gfx942) == 64 * 1024);
    static_assert(max_lds_per_block(target_arch::gfx950) == 160 * 1024);
    static_assert(max_lds_per_block(target_arch::gfx1250) == 320 * 1024);

    // The soft limit is half the LDS: 32 KiB by default (unchanged), 80 KiB on gfx950,
    // 160 KiB on gfx1250. With 512 bytes per thread that allows 64, 128 and 256 threads.
    static_assert(fallback_block_size<256, 512, 64>::value == 64);
    static_assert(fallback_block_size<256, 512, 64, 0, target_arch::gfx942>::value == 64);
    static_assert(fallback_block_size<256, 512, 64, 0, target_arch::gfx950>::value == 128);
    static_assert(fallback_block_size<256, 512, 64, 0, target_arch::gfx1250>::value == 256);

    // Exactly at the 32 KiB default limit still fits.
    static_assert(fallback_block_size<256, 128, 64>::value == 256);
}
