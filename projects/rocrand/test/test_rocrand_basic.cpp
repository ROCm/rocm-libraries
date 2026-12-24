// Copyright (c) 2017-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include <stdio.h>
#include <string>

#include <gtest/gtest.h>

#include <hip/hip_runtime.h>
#include <rocrand/rocrand.h>

#include "test_common.hpp"
#include "test_rocrand_common.hpp"

class rocrand_basic_tests : public ::testing::TestWithParam<rocrand_rng_type>
{};

TEST(rocrand_basic_tests, rocrand_get_version_test)
{
    EXPECT_EQ(rocrand_get_version(NULL), ROCRAND_STATUS_OUT_OF_RANGE);
    int version;
    ROCRAND_CHECK(rocrand_get_version(&version));
    // The library version may be newer in backward compatibility test
    EXPECT_GE(version, ROCRAND_VERSION);
}

TEST(rocrand_basic_tests, rocrand_generator_test)
{
    rocrand_generator gen = 0;
    EXPECT_EQ(gen, static_cast<rocrand_generator>(0));
}

TEST_P(rocrand_basic_tests, rocrand_create_destroy_generator_test)
{
    const rocrand_rng_type rng_type = GetParam();

    rocrand_generator g = NULL;
    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    ROCRAND_CHECK(rocrand_destroy_generator(g));
}

TEST_P(rocrand_basic_tests, rocrand_set_stream_test)
{
    const rocrand_rng_type rng_type = GetParam();

    rocrand_generator g = NULL;
    EXPECT_EQ(rocrand_set_stream(g, NULL), ROCRAND_STATUS_NOT_CREATED);
    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    ROCRAND_CHECK(rocrand_set_stream(g, stream));
    ROCRAND_CHECK(rocrand_set_stream(g, NULL));
    HIP_CHECK(hipStreamDestroy(stream));
    ROCRAND_CHECK(rocrand_destroy_generator(g));
}

// A device generator is bound to the device of its stream at its first initialization or
// generation. Later generation on a stream of another device must return an error instead of
// faulting on state allocated on the first device.
TEST_P(rocrand_basic_tests, rocrand_generate_other_device_test)
{
    int device_count = 0;
    HIP_CHECK(hipGetDeviceCount(&device_count));
    if(device_count < 2)
    {
        GTEST_SKIP() << "Requires at least 2 HIP devices";
    }

    const rocrand_rng_type rng_type = GetParam();
    constexpr size_t       n        = 64;

    HIP_CHECK(hipSetDevice(0));
    hipStream_t   stream0 = nullptr;
    unsigned int* output0 = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream0, hipStreamNonBlocking));
    HIP_CHECK(hipMalloc(&output0, n * sizeof(unsigned int)));

    HIP_CHECK(hipSetDevice(1));
    hipStream_t   stream1 = nullptr;
    unsigned int* output1 = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream1, hipStreamNonBlocking));
    HIP_CHECK(hipMalloc(&output1, n * sizeof(unsigned int)));

    rocrand_generator g = nullptr;

    // Created on device 0, moved to a device-1 stream before first use: binds to device 1.
    HIP_CHECK(hipSetDevice(0));
    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    HIP_CHECK(hipSetDevice(1));
    ROCRAND_CHECK(rocrand_set_stream(g, stream1));
    ROCRAND_CHECK(rocrand_generate(g, output1, n));
    HIP_CHECK(hipStreamSynchronize(stream1));
    ROCRAND_CHECK(rocrand_destroy_generator(g));

    // Device-0 stream while device 1 is current: state is allocated on device 0, and
    // device 1 is still current afterwards.
    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    ROCRAND_CHECK(rocrand_set_stream(g, stream0));
    ROCRAND_CHECK(rocrand_generate(g, output0, n));
    HIP_CHECK(hipStreamSynchronize(stream0));
    int current_device = -1;
    HIP_CHECK(hipGetDevice(&current_device));
    EXPECT_EQ(current_device, 1);

    // After first use, a stream of another device is rejected at generation.
    ROCRAND_CHECK(rocrand_set_stream(g, stream1));
    EXPECT_EQ(rocrand_generate(g, output1, n), ROCRAND_STATUS_OUT_OF_RANGE);
    EXPECT_EQ(rocrand_initialize_generator(g), ROCRAND_STATUS_OUT_OF_RANGE);
    // Switching back to the bound device works again.
    ROCRAND_CHECK(rocrand_set_stream(g, stream0));
    ROCRAND_CHECK(rocrand_generate(g, output0, n));
    HIP_CHECK(hipStreamSynchronize(stream0));
    ROCRAND_CHECK(rocrand_destroy_generator(g));

    // The default stream belongs to the current device: used on device 0 first, then
    // rejected after switching to device 1.
    HIP_CHECK(hipSetDevice(0));
    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    ROCRAND_CHECK(rocrand_generate(g, output0, n));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipSetDevice(1));
    EXPECT_EQ(rocrand_generate(g, output1, n), ROCRAND_STATUS_OUT_OF_RANGE);
    ROCRAND_CHECK(rocrand_destroy_generator(g));

    HIP_CHECK(hipFree(output1));
    HIP_CHECK(hipStreamDestroy(stream1));
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipFree(output0));
    HIP_CHECK(hipStreamDestroy(stream0));
}

TEST_P(rocrand_basic_tests, rocrand_initialize_generator_test)
{
    const rocrand_rng_type rng_type = GetParam();

    rocrand_generator g = NULL;
    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    ROCRAND_CHECK(rocrand_initialize_generator(g));
    ROCRAND_CHECK(rocrand_destroy_generator(g));

    ROCRAND_CHECK(rocrand_create_generator(&g, rng_type));
    ROCRAND_CHECK(rocrand_initialize_generator(g));
    ROCRAND_CHECK(rocrand_initialize_generator(g));
    ROCRAND_CHECK(rocrand_initialize_generator(g));
    ROCRAND_CHECK(rocrand_destroy_generator(g));
}

// Name cases by RNG type (not array index) so filters survive reordering.
INSTANTIATE_TEST_SUITE_P(rocrand_basic_tests,
                         rocrand_basic_tests,
                         ::testing::ValuesIn(rng_types),
                         rocrand_rng_type_test_name);
