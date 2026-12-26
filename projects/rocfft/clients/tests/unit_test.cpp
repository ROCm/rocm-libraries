// Copyright (C) 2016 - 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "rocfft/rocfft.h"

#include "../../shared/client_except.h"
#include "../../shared/concurrency.h"
#include "../../shared/environment.h"
#include "../../shared/gpubuf.h"
#include "../../shared/params_gen.h"
#include "../../shared/precision_type.h"
#include "../../shared/reference_fft_data.h"
#include "../../shared/rocfft_complex.h"
#include "../../shared/rocfft_enums_vs_fft_enums.h"
#include "../../shared/rocfft_object_wrapper.h"
#include "hip/hip_runtime_api.h"
#include <complex>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <iomanip>
#include <limits>
#include <mutex>
#include <random>
#include <regex>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if __has_include(<filesystem>)
#include <filesystem>
#else
#include <experimental/filesystem>
namespace std
{
    namespace filesystem = experimental::filesystem;
}
#endif

namespace fs = std::filesystem;

#ifdef _WIN32
#include <windows.h>
#else
// get program_invocation_name
#include <errno.h>
#include <limits.h>
#include <unistd.h>
#endif

TEST(rocfft_UnitTest, plan_description)
{
    PROB_SKIP_UNITTEST();

    try
    {
        rocfft_plan_description desc = nullptr;
        ASSERT_TRUE(rocfft_status_success == rocfft_plan_description_create(&desc));

        rocfft_array_type in_array_type  = rocfft_array_type_complex_interleaved;
        rocfft_array_type out_array_type = rocfft_array_type_complex_interleaved;

        size_t rank = 1;

        size_t i_strides[3] = {1, 1, 1};
        size_t o_strides[3] = {1, 1, 1};

        size_t idist = 0;
        size_t odist = 0;

        rocfft_plan plan   = NULL;
        size_t      length = 8;

        ASSERT_TRUE(rocfft_status_success
                    == rocfft_plan_description_set_data_layout(desc,
                                                               in_array_type,
                                                               out_array_type,
                                                               0,
                                                               0,
                                                               rank,
                                                               i_strides,
                                                               idist,
                                                               rank,
                                                               o_strides,
                                                               odist));
        ASSERT_TRUE(rocfft_status_success
                    == rocfft_plan_create(&plan,
                                          rocfft_placement_inplace,
                                          rocfft_transform_type_complex_forward,
                                          rocfft_precision_single,
                                          rank,
                                          &length,
                                          1,
                                          desc));

        ASSERT_TRUE(rocfft_status_success == rocfft_plan_description_destroy(desc));
        ASSERT_TRUE(rocfft_status_success == rocfft_plan_destroy(plan));
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, plan_description_reuse)
{
    // check that a plan description can be reused between different
    // plans, with different layout parameters for each.

    PROB_SKIP_UNITTEST();

    try
    {
        // allocate plan description once
        rocfft_plan_description desc = nullptr;
        ASSERT_EQ(rocfft_plan_description_create(&desc), rocfft_status_success);

        std::vector<rocfft_complex<float>> output;

        // do length-8 FFTs with different strides.  first one is
        // stride-1 and we use that as our baseline to know what output
        // to expect for the rest
        const size_t length = 8;
        for(const size_t stride : {1, 2, 4})
        {
            // set layout for this stride
            ASSERT_EQ(rocfft_plan_description_set_data_layout(desc,
                                                              rocfft_array_type_complex_interleaved,
                                                              rocfft_array_type_complex_interleaved,
                                                              nullptr,
                                                              nullptr,
                                                              1,
                                                              &stride,
                                                              length * stride,
                                                              1,
                                                              &stride,
                                                              length * stride),
                      rocfft_status_success);

            static const rocfft_complex<float> input[8]{{-0.100, 0.380},
                                                        {0.0166, 0.439},
                                                        {-0.475, 0.212},
                                                        {0.440, -0.432},
                                                        {0.445, 0.0589},
                                                        {0.296, 0.164},
                                                        {-0.084, 0.077},
                                                        {0.320, 0.087}};

            // allocate host buffer.  initialize the whole thing to zero
            // but set a known input along the strides we want
            std::vector<rocfft_complex<float>> data_host(length * stride, {0.0, 0.0});
            for(size_t i = 0; i < length; ++i)
            {
                data_host[i * stride] = input[i];
            }

            // copy to device
            const size_t data_bytes = data_host.size() * sizeof(rocfft_complex<float>);
            gpubuf_t<rocfft_complex<float>> data_dev;
            ASSERT_EQ(data_dev.alloc(data_bytes), hipSuccess);
            void* data_dev_ptr = data_dev.data();
            ASSERT_EQ(hipMemcpy(data_dev_ptr, data_host.data(), data_bytes, hipMemcpyHostToDevice),
                      hipSuccess);

            // do the transform
            rocfft_plan plan = nullptr;
            ASSERT_EQ(rocfft_plan_create(&plan,
                                         rocfft_placement_inplace,
                                         rocfft_transform_type_complex_forward,
                                         rocfft_precision_single,
                                         1,
                                         &length,
                                         1,
                                         desc),
                      rocfft_status_success);
            ASSERT_EQ(rocfft_execute(plan, &data_dev_ptr, nullptr, nullptr), rocfft_status_success);
            ASSERT_EQ(hipMemcpy(data_host.data(), data_dev_ptr, data_bytes, hipMemcpyDeviceToHost),
                      hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            // save output for reference on first run
            if(output.empty())
            {
                output = data_host;
            }
            else
            {
                // check that the output matches output from the first
                // (stride-1) run.
                for(size_t i = 0; i < length; ++i)
                    ASSERT_EQ(data_host[i * stride], output[i]);
            }
            ASSERT_EQ(rocfft_plan_destroy(plan), rocfft_status_success);
        }

        ASSERT_EQ(rocfft_plan_description_destroy(desc), rocfft_status_success);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, zero_length_or_batch)
{
    // check that plan creation does not proceed with a zero length or batch.

    PROB_SKIP_UNITTEST();

    try
    {
        const rocfft_transform_type transform_types[] = {rocfft_transform_type_complex_forward,
                                                         rocfft_transform_type_complex_inverse,
                                                         rocfft_transform_type_real_forward,
                                                         rocfft_transform_type_real_inverse};

        const struct
        {
            size_t rank;
            size_t lengths[3];
            size_t number_of_transforms;
        } rejected[] = {{1, {0, 1, 1}, 1},
                        {2, {0, 8, 1}, 1},
                        {2, {8, 0, 1}, 1},
                        {3, {0, 8, 8}, 1},
                        {3, {8, 0, 8}, 1},
                        {3, {8, 8, 0}, 1},
                        {1, {8, 1, 1}, 0},
                        {3, {8, 8, 8}, 0}};

        for(const auto transform_type : transform_types)
        {
            for(const auto& [rank, lengths, number_of_transforms] : rejected)
            {
                rocfft_plan plan = nullptr;
                EXPECT_EQ(rocfft_plan_create(&plan,
                                             rocfft_placement_notinplace,
                                             transform_type,
                                             rocfft_precision_single,
                                             rank,
                                             lengths,
                                             number_of_transforms,
                                             nullptr),
                          rocfft_status_invalid_arg_value)
                    << "transform type " << transform_type << ", rank " << rank << ", batch "
                    << number_of_transforms;
                rocfft_plan_destroy(plan);
            }
        }

        // a rank outside the documented 1 to 3 range is a dimension error, not a size one
        size_t      length = 8;
        rocfft_plan plan   = nullptr;
        for(const size_t rank : {static_cast<size_t>(0), static_cast<size_t>(4)})
        {
            EXPECT_EQ(rocfft_plan_create(&plan,
                                         rocfft_placement_notinplace,
                                         rocfft_transform_type_complex_forward,
                                         rocfft_precision_single,
                                         rank,
                                         &length,
                                         1,
                                         nullptr),
                      rocfft_status_invalid_dimensions)
                << "rank " << rank;
            rocfft_plan_destroy(plan);
        }

        // a valid plan is still accepted
        plan = nullptr;
        ASSERT_EQ(rocfft_plan_create(&plan,
                                     rocfft_placement_notinplace,
                                     rocfft_transform_type_complex_forward,
                                     rocfft_precision_single,
                                     1,
                                     &length,
                                     1,
                                     nullptr),
                  rocfft_status_success);
        ASSERT_EQ(rocfft_plan_destroy(plan), rocfft_status_success);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, huge_length_or_batch)
{
    // check that plan creation returns an error, instead of hanging, with lengths or batch
    // too large to be transformed.

    PROB_SKIP_UNITTEST();

    try
    {
        const size_t max     = std::numeric_limits<size_t>::max();
        const size_t top_bit = max / 2 + 1;
        // smallest power of two whose square does not fit in size_t
        const size_t root = static_cast<size_t>(1) << (std::numeric_limits<size_t>::digits / 2);

        const struct
        {
            size_t rank;
            size_t lengths[3];
            size_t number_of_transforms;
        } unrepresentable_buffer_sizes[] = {{1, {max, 1, 1}, 1},
                                            {1, {top_bit + 1, 1, 1}, 1},
                                            {2, {60, max, 1}, max - 3},
                                            {3, {8, 8, max}, 1},
                                            {1, {8, 1, 1}, max},
                                            {2, {root, root, 1}, 1},
                                            {1, {root, 1, 1}, root}};

        // Bluestein cases with representable I/O buffer sizes (for some types), yet far too large
        const struct
        {
            size_t length;
            size_t number_of_transforms;
        } huge_bluestein_sizes[]
            = {{max / 4096 + 2, 1}, {max / 16 + 2, 1}, {max / 8 + 2, 1}, {37, top_bit / 256}};

        for(const auto transform_type : trans_type_range_full)
        {
            for(const auto placement : place_range)
            {
                for(const auto precision : precision_range_full)
                {
                    SCOPED_TRACE(testing::Message() << fft_enum_to_string(transform_type) << ", "
                                                    << fft_enum_to_string(placement) << ", "
                                                    << fft_enum_to_string(precision));
                    const auto plan_type = rocfft_transform_type_from_fftparams(transform_type);
                    const auto plan_placement = rocfft_result_placement_from_fftparams(placement);
                    const auto plan_precision = rocfft_precision_from_fftparams(precision);

                    for(const auto& [rank, lengths, number_of_transforms] :
                        unrepresentable_buffer_sizes)
                    {
                        rocfft_plan_wrapper_t plan;
                        EXPECT_EQ(plan.alloc_with_err(plan_placement,
                                                      plan_type,
                                                      plan_precision,
                                                      rank,
                                                      lengths,
                                                      number_of_transforms,
                                                      nullptr),
                                  rocfft_status_invalid_arg_value)
                            << "rank " << rank << ", lengths " << lengths[0] << " " << lengths[1]
                            << " " << lengths[2] << ", batch " << number_of_transforms;
                    }

                    for(const auto& [length, number_of_transforms] : huge_bluestein_sizes)
                    {
                        rocfft_plan_wrapper_t plan;
                        EXPECT_NE(plan.alloc_with_err(plan_placement,
                                                      plan_type,
                                                      plan_precision,
                                                      1,
                                                      &length,
                                                      number_of_transforms,
                                                      nullptr),
                                  rocfft_status_success)
                            << "length " << length << ", batch " << number_of_transforms;
                    }
                }
            }
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, nonzero_offsets)
{
    // check that plan creation does not proceed with non-zero offsets.

    PROB_SKIP_UNITTEST();

    try
    {
        size_t                  length    = 96;
        size_t                  in_offset = 2, out_offset = 1;
        rocfft_plan_description desc = nullptr;
        ASSERT_EQ(rocfft_plan_description_create(&desc), rocfft_status_success);
        // use default strides and distances
        auto rocfft_ret
            = rocfft_plan_description_set_data_layout(desc,
                                                      rocfft_array_type_real,
                                                      rocfft_array_type_hermitian_interleaved,
                                                      &in_offset,
                                                      &out_offset,
                                                      0,
                                                      nullptr,
                                                      0,
                                                      0,
                                                      nullptr,
                                                      0);
        if(rocfft_ret != rocfft_status_success)
            rocfft_plan_description_destroy(desc);
        ASSERT_EQ(rocfft_ret, rocfft_status_success);
        // Try to create the plan
        rocfft_plan plan                 = nullptr;
        const auto  plan_creation_status = rocfft_plan_create(&plan,
                                                             rocfft_placement_inplace,
                                                             rocfft_transform_type_real_forward,
                                                             rocfft_precision_single,
                                                             1,
                                                             &length,
                                                             1,
                                                             desc);
        rocfft_plan_destroy(plan);
        rocfft_plan_description_destroy(desc);
        ASSERT_EQ(plan_creation_status, rocfft_status_invalid_offset);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

struct LocalCleanup
{
    LocalCleanup(std::function<void()> f)
        : f(f)
    {
    }
    ~LocalCleanup()
    {
        f();
    }

    std::function<void()> f;
};

// TODO: use the rocFFT RAII wrappers of shared/ across tests instead of LocalCleanup
TEST(rocfft_UnitTest, planar_with_field_on_other_side)
{
    // planar array types are rejected if a field is set on either side

    PROB_SKIP_UNITTEST();

    try
    {
        const size_t length = 64;
        // column-major; the field side is never Hermitian, so the brick spans the full length
        const size_t lower[]  = {0, 0};
        const size_t upper[]  = {length, 1};
        const size_t stride[] = {1, length};

        const std::tuple<rocfft_transform_type, rocfft_array_type, rocfft_array_type> cases[] = {
            {rocfft_transform_type_complex_forward,
             rocfft_array_type_complex_interleaved,
             rocfft_array_type_complex_planar},
            {rocfft_transform_type_complex_forward,
             rocfft_array_type_complex_planar,
             rocfft_array_type_complex_interleaved},
            {rocfft_transform_type_real_forward,
             rocfft_array_type_real,
             rocfft_array_type_hermitian_planar},
            {rocfft_transform_type_real_inverse,
             rocfft_array_type_hermitian_planar,
             rocfft_array_type_real},
        };
        for(const auto& [transform_type, itype, otype] : cases)
        {
            rocfft_plan_description desc = nullptr;
            LocalCleanup desc_cleanup([&desc]() { rocfft_plan_description_destroy(desc); });
            ASSERT_EQ(rocfft_plan_description_create(&desc), rocfft_status_success);
            ASSERT_EQ(rocfft_plan_description_set_data_layout(
                          desc, itype, otype, nullptr, nullptr, 0, nullptr, 0, 0, nullptr, 0),
                      rocfft_status_success);

            rocfft_field field = nullptr;
            LocalCleanup field_cleanup([&field]() { rocfft_field_destroy(field); });
            ASSERT_EQ(rocfft_field_create(&field), rocfft_status_success);
            rocfft_brick brick = nullptr;
            LocalCleanup brick_cleanup([&brick]() { rocfft_brick_destroy(brick); });
            ASSERT_EQ(rocfft_brick_create(
                          &brick, lower, upper, stride, 2, rocfft_scoped_device::current_device()),
                      rocfft_status_success);
            ASSERT_EQ(rocfft_field_add_brick(field, brick), rocfft_status_success);
            if(array_type_is_planar(itype))
            {
                ASSERT_EQ(rocfft_plan_description_add_outfield(desc, field), rocfft_status_success);
            }
            else
            {
                ASSERT_EQ(rocfft_plan_description_add_infield(desc, field), rocfft_status_success);
            }

            rocfft_plan  plan = nullptr;
            LocalCleanup plan_cleanup([&plan]() { rocfft_plan_destroy(plan); });
            EXPECT_EQ(rocfft_plan_create(&plan,
                                         rocfft_placement_notinplace,
                                         transform_type,
                                         rocfft_precision_single,
                                         1,
                                         &length,
                                         1,
                                         desc),
                      rocfft_status_invalid_array_type)
                << "transform type " << transform_type << ", input type " << itype
                << ", output type " << otype;
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// array type combinations to try with a JIT callback, paired with
// their transform type
static const std::tuple<rocfft_transform_type, rocfft_array_type, rocfft_array_type>
    jit_callback_array_type_cases[] = {
        {rocfft_transform_type_complex_forward,
         rocfft_array_type_complex_planar,
         rocfft_array_type_complex_planar},
        {rocfft_transform_type_complex_forward,
         rocfft_array_type_complex_interleaved,
         rocfft_array_type_complex_planar},
        {rocfft_transform_type_complex_forward,
         rocfft_array_type_complex_planar,
         rocfft_array_type_complex_interleaved},
        {rocfft_transform_type_complex_forward,
         rocfft_array_type_complex_interleaved,
         rocfft_array_type_complex_interleaved},
        {rocfft_transform_type_real_forward,
         rocfft_array_type_real,
         rocfft_array_type_hermitian_planar},
        {rocfft_transform_type_real_inverse,
         rocfft_array_type_hermitian_planar,
         rocfft_array_type_real},
};

static const char* planar_callback_jit = R"(
extern "C"
__device__ float2 load_noop(float2* input, size_t offset, void* cbdata, void* sharedMem)
{
    return input[offset];
}

extern "C"
__device__ void store_noop(float2* output, size_t offset, float2 element, void* cbdata, void* sharedMem)
{
    output[offset] = element;
}
)";

TEST(rocfft_UnitTest, planar_with_jit_callback)
{
    // A planar array type is rejected at plan creation if a JIT
    // callback is set on the same side, since the planar access would
    // bypass it.  A callback on the other side is accepted.

    PROB_SKIP_UNITTEST();
    if(callback_prob_factor == 0)
        GTEST_SKIP() << "callback tests are disabled";

    try
    {
        const size_t length = 64;
        const auto   code   = compile_jit_callback(planar_callback_jit);

        const auto expect_plan_status = [&](rocfft_transform_type transform_type,
                                            rocfft_array_type     itype,
                                            rocfft_array_type     otype,
                                            bool                  load_cb,
                                            rocfft_status         expected) {
            SCOPED_TRACE(testing::Message() << "transform type " << transform_type
                                            << ", input type " << itype << ", output type " << otype
                                            << ", " << (load_cb ? "load" : "store") << " callback");

            rocfft_plan_description_wrapper_t desc;
            ASSERT_EQ(desc.alloc_with_err(), rocfft_status_success);
            ASSERT_EQ(rocfft_plan_description_set_data_layout(
                          desc, itype, otype, nullptr, nullptr, 0, nullptr, 0, 0, nullptr, 0),
                      rocfft_status_success);
            if(load_cb)
                ASSERT_EQ(rocfft_plan_description_set_load_callback(
                              desc, "load_noop", code.data(), code.size(), 0),
                          rocfft_status_success);
            else
                ASSERT_EQ(rocfft_plan_description_set_store_callback(
                              desc, "store_noop", code.data(), code.size(), 0),
                          rocfft_status_success);

            rocfft_plan_wrapper_t plan;
            EXPECT_EQ(plan.alloc_with_err(rocfft_placement_notinplace,
                                          transform_type,
                                          rocfft_precision_single,
                                          1,
                                          &length,
                                          1,
                                          desc.get_raw()),
                      expected);
        };

        for(const auto& [transform_type, itype, otype] : jit_callback_array_type_cases)
        {
            for(const bool load_cb : {true, false})
            {
                // only the callback's own side matters
                const bool planar_cb_side = array_type_is_planar(load_cb ? itype : otype);
                expect_plan_status(transform_type,
                                   itype,
                                   otype,
                                   load_cb,
                                   planar_cb_side ? rocfft_status_invalid_array_type
                                                  : rocfft_status_success);
            }
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// scaling JIT callbacks, so a transform shows whether the callback ran
static const char* planar_other_side_jit = R"(
extern "C"
__device__ float2 load_scale2(float2* input, size_t offset, void* cbdata, void* sharedMem)
{
    return float2{input[offset].x * 2.0f, input[offset].y * 2.0f};
}

extern "C"
__device__ void store_scale3(float2* output, size_t offset, float2 element, void* cbdata, void* sharedMem)
{
    output[offset] = float2{element.x * 3.0f, element.y * 3.0f};
}
)";

TEST(rocfft_UnitTest, jit_callback_opposite_planar_side)
{
    // A JIT callback on the interleaved side of a transform whose other
    // side is planar must still run.  Lengths cover a kernel that loads
    // and stores on its own, and one split across several kernels.

    PROB_SKIP_UNITTEST();
    if(callback_prob_factor == 0)
        GTEST_SKIP() << "callback tests are disabled";

    try
    {
        const auto code = compile_jit_callback(planar_other_side_jit);

        for(const bool load_cb : {true, false})
        {
            const auto itype = load_cb ? rocfft_array_type_complex_interleaved
                                       : rocfft_array_type_complex_planar;
            const auto otype = load_cb ? rocfft_array_type_complex_planar
                                       : rocfft_array_type_complex_interleaved;
            // the callbacks scale by these factors
            const float scale = load_cb ? 2.0f : 3.0f;

            for(const size_t length : {static_cast<size_t>(64), static_cast<size_t>(4096)})
            {
                SCOPED_TRACE(testing::Message()
                             << (load_cb ? "load" : "store") << " callback, length " << length);

                std::vector<std::complex<float>>      host_in(length);
                std::mt19937                          gen(static_cast<unsigned>(length));
                std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
                for(auto& x : host_in)
                    x = {dis(gen), dis(gen)};

                const size_t complex_bytes = length * sizeof(std::complex<float>);
                const size_t plane_bytes   = length * sizeof(float);

                // run the same transform with and without the callback
                std::vector<std::complex<float>> result[2];
                for(const bool with_cb : {false, true})
                {
                    rocfft_plan_description_wrapper_t desc;
                    ASSERT_EQ(desc.alloc_with_err(), rocfft_status_success);
                    ASSERT_EQ(
                        rocfft_plan_description_set_data_layout(
                            desc, itype, otype, nullptr, nullptr, 0, nullptr, 0, 0, nullptr, 0),
                        rocfft_status_success);
                    if(with_cb && load_cb)
                        ASSERT_EQ(rocfft_plan_description_set_load_callback(
                                      desc, "load_scale2", code.data(), code.size(), 0),
                                  rocfft_status_success);
                    else if(with_cb)
                        ASSERT_EQ(rocfft_plan_description_set_store_callback(
                                      desc, "store_scale3", code.data(), code.size(), 0),
                                  rocfft_status_success);

                    rocfft_plan_wrapper_t plan;
                    ASSERT_EQ(plan.alloc_with_err(rocfft_placement_notinplace,
                                                  rocfft_transform_type_complex_forward,
                                                  rocfft_precision_single,
                                                  1,
                                                  &length,
                                                  1,
                                                  desc.get_raw()),
                              rocfft_status_success);

                    // planar sides use both buffers, interleaved sides only the first
                    gpubuf in_buf[2], out_buf[2];
                    for(size_t i = 0; i < 2; ++i)
                    {
                        ASSERT_EQ(in_buf[i].alloc(complex_bytes), hipSuccess);
                        ASSERT_EQ(out_buf[i].alloc(complex_bytes), hipSuccess);
                    }

                    if(array_type_is_planar(itype))
                    {
                        std::vector<float> real(length), imag(length);
                        for(size_t i = 0; i < length; ++i)
                        {
                            real[i] = host_in[i].real();
                            imag[i] = host_in[i].imag();
                        }
                        ASSERT_EQ(
                            hipMemcpy(
                                in_buf[0].data(), real.data(), plane_bytes, hipMemcpyHostToDevice),
                            hipSuccess);
                        ASSERT_EQ(
                            hipMemcpy(
                                in_buf[1].data(), imag.data(), plane_bytes, hipMemcpyHostToDevice),
                            hipSuccess);
                    }
                    else
                    {
                        ASSERT_EQ(hipMemcpy(in_buf[0].data(),
                                            host_in.data(),
                                            complex_bytes,
                                            hipMemcpyHostToDevice),
                                  hipSuccess);
                    }

                    void* in_ptrs[]  = {in_buf[0].data(), in_buf[1].data()};
                    void* out_ptrs[] = {out_buf[0].data(), out_buf[1].data()};
                    ASSERT_EQ(rocfft_execute(plan, in_ptrs, out_ptrs, nullptr),
                              rocfft_status_success);

                    auto& host_out = result[with_cb ? 1 : 0];
                    host_out.resize(length);
                    if(array_type_is_planar(otype))
                    {
                        std::vector<float> real(length), imag(length);
                        ASSERT_EQ(
                            hipMemcpy(
                                real.data(), out_buf[0].data(), plane_bytes, hipMemcpyDeviceToHost),
                            hipSuccess);
                        ASSERT_EQ(
                            hipMemcpy(
                                imag.data(), out_buf[1].data(), plane_bytes, hipMemcpyDeviceToHost),
                            hipSuccess);
                        for(size_t i = 0; i < length; ++i)
                            host_out[i] = {real[i], imag[i]};
                    }
                    else
                    {
                        ASSERT_EQ(hipMemcpy(host_out.data(),
                                            out_buf[0].data(),
                                            complex_bytes,
                                            hipMemcpyDeviceToHost),
                                  hipSuccess);
                    }
                }

                double max_scaled = 0.0;
                double max_diff   = 0.0;
                for(size_t i = 0; i < length; ++i)
                {
                    const auto scaled = result[0][i] * scale;
                    max_scaled        = std::max(max_scaled, static_cast<double>(std::abs(scaled)));
                    max_diff
                        = std::max(max_diff, static_cast<double>(std::abs(result[1][i] - scaled)));
                }
                EXPECT_LE(max_diff,
                          type_epsilon(fft_precision_single) * max_scaled
                              * std::log2(static_cast<double>(length)));
            }
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, planar_with_funcptr_callback)
{
    // planar array types are rejected at execution if a function
    // pointer callback is set on either side.  These callbacks live on
    // the execution info, so the plan itself is created successfully.

    PROB_SKIP_UNITTEST();
    if(callback_prob_factor == 0)
        GTEST_SKIP() << "callback tests are disabled";

    try
    {
        const size_t length = 64;

        void* load_cb_fn
            = get_load_callback_funcptr(fft_array_type_complex_interleaved, fft_precision_single);
        void* store_cb_fn
            = get_store_callback_funcptr(fft_array_type_complex_interleaved, fft_precision_single);

        rocfft_plan_description_wrapper_t desc;
        ASSERT_EQ(desc.alloc_with_err(), rocfft_status_success);
        ASSERT_EQ(rocfft_plan_description_set_data_layout(desc,
                                                          rocfft_array_type_complex_planar,
                                                          rocfft_array_type_complex_planar,
                                                          nullptr,
                                                          nullptr,
                                                          0,
                                                          nullptr,
                                                          0,
                                                          0,
                                                          nullptr,
                                                          0),
                  rocfft_status_success);

        rocfft_plan_wrapper_t plan;
        ASSERT_EQ(plan.alloc_with_err(rocfft_placement_notinplace,
                                      rocfft_transform_type_complex_forward,
                                      rocfft_precision_single,
                                      1,
                                      &length,
                                      1,
                                      desc.get_raw()),
                  rocfft_status_success);

        const size_t plane_bytes = length * sizeof(float);
        gpubuf       in_real, in_imag, out_real, out_imag;
        for(auto* buf : {&in_real, &in_imag, &out_real, &out_imag})
        {
            ASSERT_EQ(buf->alloc(plane_bytes), hipSuccess);
            ASSERT_EQ(hipMemset(buf->data(), 0, plane_bytes), hipSuccess);
        }
        void* in_ptrs[]  = {in_real.data(), in_imag.data()};
        void* out_ptrs[] = {out_real.data(), out_imag.data()};

        // the planar transform itself runs without callbacks
        ASSERT_EQ(rocfft_execute(plan, in_ptrs, out_ptrs, nullptr), rocfft_status_success);

        for(const bool load_cb : {true, false})
        {
            SCOPED_TRACE(testing::Message() << (load_cb ? "load" : "store") << " callback");
            rocfft_execution_info_wrapper_t info;
            ASSERT_EQ(info.alloc_with_err(), rocfft_status_success);
            if(load_cb)
                ASSERT_EQ(rocfft_execution_info_set_load_callback(info, &load_cb_fn, nullptr, 0),
                          rocfft_status_success);
            else
                ASSERT_EQ(rocfft_execution_info_set_store_callback(info, &store_cb_fn, nullptr, 0),
                          rocfft_status_success);

            EXPECT_EQ(rocfft_execute(plan, in_ptrs, out_ptrs, info), rocfft_status_failure);
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, reuse_brick_across_plans)
{
    PROB_SKIP_UNITTEST();

    try
    {
        const size_t length   = 64;
        const size_t lower[]  = {0, 0};
        const size_t upper[]  = {length, 1};
        const size_t stride[] = {1, length};
        rocfft_brick brick    = nullptr;
        LocalCleanup brick_cleanup([&brick]() { rocfft_brick_destroy(brick); });
        ASSERT_EQ(rocfft_brick_create(
                      &brick, lower, upper, stride, 2, rocfft_scoped_device::current_device()),
                  rocfft_status_success);

        const auto create_plan = [&](rocfft_field field, rocfft_precision precision, bool real) {
            SCOPED_TRACE(testing::Message() << "precision " << precision << ", real " << real);
            const auto itype
                = real ? rocfft_array_type_real : rocfft_array_type_complex_interleaved;
            const auto              otype = real ? rocfft_array_type_hermitian_interleaved : itype;
            rocfft_plan_description desc  = nullptr;
            LocalCleanup desc_cleanup([&desc]() { rocfft_plan_description_destroy(desc); });
            ASSERT_EQ(rocfft_plan_description_create(&desc), rocfft_status_success);
            ASSERT_EQ(rocfft_plan_description_set_data_layout(
                          desc, itype, otype, nullptr, nullptr, 0, nullptr, 0, 0, nullptr, 0),
                      rocfft_status_success);
            ASSERT_EQ(rocfft_plan_description_add_infield(desc, field), rocfft_status_success);

            rocfft_plan  plan = nullptr;
            LocalCleanup plan_cleanup([&plan]() { rocfft_plan_destroy(plan); });
            EXPECT_EQ(rocfft_plan_create(&plan,
                                         rocfft_placement_notinplace,
                                         real ? rocfft_transform_type_real_forward
                                              : rocfft_transform_type_complex_forward,
                                         precision,
                                         1,
                                         &length,
                                         1,
                                         desc),
                      rocfft_status_success);
        };

        rocfft_field field = nullptr;
        LocalCleanup field_cleanup([&field]() { rocfft_field_destroy(field); });
        ASSERT_EQ(rocfft_field_create(&field), rocfft_status_success);
        ASSERT_EQ(rocfft_field_add_brick(field, brick), rocfft_status_success);
        for(const auto precision : {rocfft_precision_single, rocfft_precision_double})
            for(const bool real : {false, true})
                create_plan(field, precision, real);

        // Add the original brick again after planning, not just its copy in the first field.
        rocfft_field fresh_field = nullptr;
        LocalCleanup fresh_field_cleanup([&fresh_field]() { rocfft_field_destroy(fresh_field); });
        ASSERT_EQ(rocfft_field_create(&fresh_field), rocfft_status_success);
        ASSERT_EQ(rocfft_field_add_brick(fresh_field, brick), rocfft_status_success);
        create_plan(fresh_field, rocfft_precision_single, false);
        create_plan(fresh_field, rocfft_precision_double, true);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, huge_strides)
{
    // check that plan creation rejects strides making data span more than its buffer can
    // address, whether that buffer holds the whole data or a brick of a field.

    PROB_SKIP_UNITTEST();

    try
    {
        const size_t length      = 64;
        const size_t huge_stride = std::numeric_limits<size_t>::max() / 2;

        for(const auto transform_type : trans_type_range_full)
        {
            for(const auto placement : place_range)
            {
                for(const auto precision : precision_range_full)
                {
                    const auto plan_type = rocfft_transform_type_from_fftparams(transform_type);
                    const auto plan_placement = rocfft_result_placement_from_fftparams(placement);
                    const auto plan_precision = rocfft_precision_from_fftparams(precision);

                    for(const bool use_brick : {false, true})
                    {
                        SCOPED_TRACE(testing::Message() << fft_enum_to_string(transform_type)
                                                        << ", " << fft_enum_to_string(placement)
                                                        << ", " << fft_enum_to_string(precision)
                                                        << ", use_brick " << use_brick);

                        rocfft_plan_description_wrapper_t desc;
                        ASSERT_EQ(desc.alloc_with_err(), rocfft_status_success);
                        // unset array types take the defaults of the transform type
                        ASSERT_EQ(rocfft_plan_description_set_data_layout(desc,
                                                                          rocfft_array_type_unset,
                                                                          rocfft_array_type_unset,
                                                                          nullptr,
                                                                          nullptr,
                                                                          use_brick ? 0 : 1,
                                                                          use_brick ? nullptr
                                                                                    : &huge_stride,
                                                                          0,
                                                                          0,
                                                                          nullptr,
                                                                          0),
                                  rocfft_status_success);

                        rocfft_field_wrapper_t field;
                        rocfft_brick_wrapper_t brick;
                        if(use_brick)
                        {
                            // the brick spans the whole input, Hermitian for real inverse transforms
                            const size_t input_length
                                = transform_type == fft_transform_type_real_inverse ? length / 2 + 1
                                                                                    : length;
                            const size_t lower[]  = {0, 0};
                            const size_t upper[]  = {input_length, 1};
                            const size_t stride[] = {huge_stride, 1};
                            ASSERT_EQ(field.alloc_with_err(), rocfft_status_success);
                            ASSERT_EQ(brick.alloc_with_err(lower,
                                                           upper,
                                                           stride,
                                                           2,
                                                           rocfft_scoped_device::current_device()),
                                      rocfft_status_success);
                            ASSERT_EQ(rocfft_field_add_brick(field, brick), rocfft_status_success);
                            ASSERT_EQ(rocfft_plan_description_add_infield(desc, field),
                                      rocfft_status_success);
                        }

                        rocfft_plan_wrapper_t plan;
                        EXPECT_EQ(
                            plan.alloc_with_err(
                                plan_placement, plan_type, plan_precision, 1, &length, 1, desc),
                            rocfft_status_invalid_arg_value);
                    }
                }
            }
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// run a transform with all log levels enabled
TEST(rocfft_UnitTest, log_levels)
{
    SKIP_ON_QUICK_TESTS();
    PROB_SKIP_UNITTEST();

    try
    {
        // clean up environment and temporary file when we exit
        LocalCleanup cleanup([]() {
            rocfft_cleanup();
            // re-init logs with default logging
            rocfft_setup();
        });
        rocfft_cleanup();

        // enumerate all known log levels and direct all of the logs to nowhere
        EnvironmentSetTemp layer("ROCFFT_LAYER", std::to_string(0xffffffff).c_str());
#ifdef _WIN32
        static const char* log_output = "NUL";
#else
        static const char* log_output = "/dev/null";
#endif
        EnvironmentSetTemp log_trace_path("ROCFFT_LOG_TRACE_PATH", log_output);
        EnvironmentSetTemp log_bench_path("ROCFFT_LOG_BENCH_PATH", log_output);
        EnvironmentSetTemp log_profile_path("ROCFFT_LOG_PROFILE_PATH", log_output);
        EnvironmentSetTemp log_plan_path("ROCFFT_LOG_PLAN_PATH", log_output);
        EnvironmentSetTemp log_kernelio_path("ROCFFT_LOG_KERNELIO_PATH", log_output);
        EnvironmentSetTemp log_rtc_path("ROCFFT_LOG_RTC_PATH", log_output);
        EnvironmentSetTemp log_tuning_path("ROCFFT_LOG_TUNING_PATH", log_output);
        EnvironmentSetTemp log_graph_path("ROCFFT_LOG_GRAPH_PATH", log_output);

        rocfft_setup();

        // Test single-kernel Bluestein and a multi-kernel plan
        //
        // TODO: add fused L1D Bluestein case like 8191, as that does weird
        // things with buffers
        for(const size_t length : {
                37,
                64,
                32768,
            })
        {
            for(const auto type : {rocfft_transform_type_complex_forward,
                                   rocfft_transform_type_real_forward,
                                   rocfft_transform_type_real_inverse})
            {
                for(const auto precision :
                    {rocfft_precision_single, rocfft_precision_double, rocfft_precision_half})
                {
                    rocfft_plan plan = nullptr;
                    ASSERT_EQ(rocfft_plan_create(&plan,
                                                 rocfft_placement_inplace,
                                                 type,
                                                 precision,
                                                 1,
                                                 &length,
                                                 1,
                                                 nullptr),
                              rocfft_status_success);

                    // assume transform uses complex, will overallocate for real
                    // transforms but we only care about logging
                    gpubuf data_dev;
                    ASSERT_EQ(data_dev.alloc(
                                  element_size(precision, rocfft_array_type_complex_interleaved)
                                  * length),
                              hipSuccess);

                    void* data_dev_ptr = data_dev.data();
                    ASSERT_EQ(rocfft_execute(plan, &data_dev_ptr, nullptr, nullptr),
                              rocfft_status_success);

                    rocfft_plan_destroy(plan);
                }
            }
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, setup_cleanup_counter)
{
    PROB_SKIP_UNITTEST();
    try
    {
        LocalCleanup cleanup([]() {
            rocfft_cleanup();
            rocfft_setup();
        });
        rocfft_cleanup();

        constexpr size_t nsetups = 4;
        for(auto ncleanups : {nsetups, nsetups + 1})
        {
            std::vector<std::thread>   setup_threads, cleanup_threads;
            std::vector<rocfft_status> setup_statuses(nsetups, rocfft_status_failure);
            std::vector<rocfft_status> cleanup_statuses(ncleanups, rocfft_status_failure);
            for(size_t i = 0; i < nsetups; i++)
                setup_threads.emplace_back([&, i]() { setup_statuses[i] = rocfft_setup(); });

            for(auto& t : setup_threads)
                t.join();

            EXPECT_TRUE(
                std::all_of(setup_statuses.begin(), setup_statuses.end(), [](rocfft_status status) {
                    return status == rocfft_status_success;
                }));

            for(size_t i = 0; i < ncleanups; i++)
                cleanup_threads.emplace_back([&, i]() { cleanup_statuses[i] = rocfft_cleanup(); });

            for(auto& t : cleanup_threads)
                t.join();

            EXPECT_EQ(
                std::any_of(cleanup_statuses.begin(),
                            cleanup_statuses.end(),
                            [](rocfft_status status) { return status != rocfft_status_success; }),
                ncleanups > nsetups);
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS
}

// check that a multi-dimensional real transform gets its own twiddle table when
// a plain complex kernel of the same size already has one cached.  A real
// transform runs on a complex kernel with fused pre/post-processing, which needs
// a half-N section appended that the complex kernel does not use; if the cache
// hands it the complex kernel's shorter table it returns wrong numbers.  Both
// the forward (R2C, post-processing) and inverse (C2R, pre-processing) direction
// hit the same 2D kernel, so run both.
TEST(rocfft_UnitTest, twiddle_cache_2D_real_after_complex)
{
    PROB_SKIP_UNITTEST();
    try
    {
        LocalCleanup restore([]() {
            rocfft_cleanup();
            rocfft_setup();
        });

        // a real length of 8 on one dimension and 4 on the other decomposes to
        // a 4x4 complex kernel whichever dimension is the fastest, so it
        // collides with the complex transform below either way
        const std::vector<size_t> real_lengths{8, 4};
        const std::vector<size_t> complex_lengths{4, 4};

        // both sides as float counts: the real side is one float per element,
        // the Hermitian side is a complex (two-float) element per element
        const size_t real_floats = real_lengths[0] * real_lengths[1];
        const size_t herm_floats = (real_lengths[0] / 2 + 1) * real_lengths[1] * 2;

        // run a real transform and return its output as floats
        auto run_real_transform = [&](rocfft_transform_type     real_dft_type,
                                      const std::vector<float>& input) {
            const size_t output_floats
                = real_dft_type == rocfft_transform_type_real_forward ? herm_floats : real_floats;
            const size_t    ibytes = input.size() * sizeof(float);
            const size_t    obytes = output_floats * sizeof(float);
            gpubuf_t<float> idev;
            gpubuf_t<float> odev;
            EXPECT_EQ(idev.alloc(ibytes), hipSuccess);
            EXPECT_EQ(odev.alloc(obytes), hipSuccess);
            EXPECT_EQ(hipMemcpy(idev.data(), input.data(), ibytes, hipMemcpyHostToDevice),
                      hipSuccess);

            rocfft_plan plan = nullptr;
            EXPECT_EQ(rocfft_plan_create(&plan,
                                         rocfft_placement_notinplace,
                                         real_dft_type,
                                         rocfft_precision_single,
                                         real_lengths.size(),
                                         real_lengths.data(),
                                         1,
                                         nullptr),
                      rocfft_status_success);
            void* ibuf = idev.data();
            void* obuf = odev.data();
            EXPECT_EQ(rocfft_execute(plan, &ibuf, &obuf, nullptr), rocfft_status_success);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

            std::vector<float> output(output_floats);
            EXPECT_EQ(hipMemcpy(output.data(), obuf, obytes, hipMemcpyDeviceToHost), hipSuccess);
            EXPECT_EQ(rocfft_plan_destroy(plan), rocfft_status_success);
            return output;
        };

        // both directions hit the same 2D kernel; the float counts follow from
        // the direction (R2C is real -> Hermitian, C2R the reverse)
        for(const auto type :
            {rocfft_transform_type_real_forward, rocfft_transform_type_real_inverse})
        {
            const bool   forward      = type == rocfft_transform_type_real_forward;
            const size_t input_floats = forward ? real_floats : herm_floats;

            // the input pattern is arbitrary (need not be Hermitian-symmetric) -
            // the property under test is only that the same input gives the same
            // output
            std::vector<float> input(input_floats);
            for(size_t i = 0; i < input.size(); ++i)
                input[i] = static_cast<float>(i % 7) - 3.0f;

            // baseline, with nothing else in the twiddle cache
            rocfft_cleanup();
            rocfft_setup();
            const std::vector<float> expected = run_real_transform(type, input);

            // again, but after a complex transform of the colliding lengths whose
            // plan, and so whose cached twiddle table, is still alive
            rocfft_cleanup();
            rocfft_setup();

            rocfft_plan complex_plan = nullptr;
            ASSERT_EQ(rocfft_plan_create(&complex_plan,
                                         rocfft_placement_inplace,
                                         rocfft_transform_type_complex_forward,
                                         rocfft_precision_single,
                                         complex_lengths.size(),
                                         complex_lengths.data(),
                                         1,
                                         nullptr),
                      rocfft_status_success);
            // hold the plan for the rest of the iteration, however it exits
            LocalCleanup destroy_complex_plan(
                [&]() { EXPECT_EQ(rocfft_plan_destroy(complex_plan), rocfft_status_success); });

            const size_t complex_bytes
                = complex_lengths[0] * complex_lengths[1] * sizeof(rocfft_complex<float>);
            gpubuf_t<rocfft_complex<float>> complex_dev;
            ASSERT_EQ(complex_dev.alloc(complex_bytes), hipSuccess);
            ASSERT_EQ(hipMemset(complex_dev.data(), 0, complex_bytes), hipSuccess);
            void* complex_buf = complex_dev.data();
            ASSERT_EQ(rocfft_execute(complex_plan, &complex_buf, nullptr, nullptr),
                      rocfft_status_success);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

            const std::vector<float> actual = run_real_transform(type, input);

            ASSERT_EQ(actual.size(), expected.size());
            for(size_t i = 0; i < expected.size(); ++i)
                ASSERT_FLOAT_EQ(actual[i], expected[i])
                    << "transform type " << type << ", float " << i;
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS
}

// Check whether logs can be emitted from multiple threads properly
TEST(rocfft_UnitTest, log_multithreading)
{
    PROB_SKIP_UNITTEST();

    try
    {
        static const int   NUM_THREADS          = 10;
        static const int   NUM_ITERS_PER_THREAD = 50;
        static const char* TRACE_FILE           = "trace.log";

        // clean up environment and temporary file when we exit
        LocalCleanup cleanup([=]() {
            rocfft_cleanup();
            remove(TRACE_FILE);
            // re-init logs with default logging
            rocfft_setup();
        });

        // ask for trace logging, since that's the easiest to trigger
        rocfft_cleanup();
        EnvironmentSetTemp layer("ROCFFT_LAYER", "1");
        EnvironmentSetTemp tracepath("ROCFFT_LOG_TRACE_PATH", TRACE_FILE);

        rocfft_setup();

        // run a whole bunch of threads in parallel, each one doing
        // something small that will write to the trace log
        std::vector<std::thread> threads;
        threads.reserve(NUM_THREADS);
        for(int i = 0; i < NUM_THREADS; ++i)
        {
            threads.emplace_back([]() {
                for(int j = 0; j < NUM_ITERS_PER_THREAD; ++j)
                {
                    rocfft_plan_description desc;
                    rocfft_plan_description_create(&desc);
                    rocfft_plan_description_destroy(desc);
                }
            });
        }

        for(auto& t : threads)
        {
            t.join();
        }

        rocfft_cleanup();

        // now verify that the trace log has one message per line, with nothing garbled
        std::ifstream trace_log(TRACE_FILE);
        std::string   line;
        std::regex validator("^rocfft_(setup,[0-9]+\\.[0-9]+\\.[0-9]+\\.([0-9a-fA-F]+(-dirty)?)?|"
                             "cleanup|plan_description_(create|destroy),description,"
                             "[x0-9a-fA-F]+)$");

        while(std::getline(trace_log, line))
        {
            bool res = std::regex_match(line, validator);
            ASSERT_TRUE(res) << "line contains invalid content: " << line;
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// a function that accepts a plan's requested size on input, and
// returns the size to actually allocate for the test
typedef std::function<size_t(size_t)> workmem_sizer;

void workmem_test(workmem_sizer sizer,
                  rocfft_status exec_status_expected,
                  bool          give_null_work_buf = false)
{
    // Prime size requires Bluestein, which guarantees work memory.
    size_t      length = 8191;
    rocfft_plan plan   = NULL;

    ASSERT_EQ(rocfft_plan_create(&plan,
                                 rocfft_placement_inplace,
                                 rocfft_transform_type_complex_forward,
                                 rocfft_precision_single,
                                 1,
                                 &length,
                                 1,
                                 nullptr),
              rocfft_status_success);

    size_t requested_work_size = 0;
    ASSERT_EQ(rocfft_plan_get_work_buffer_size(plan, &requested_work_size), rocfft_status_success);
    ASSERT_GT(requested_work_size, 0U);

    rocfft_execution_info info;
    ASSERT_EQ(rocfft_execution_info_create(&info), rocfft_status_success);

    size_t alloc_work_size = sizer(requested_work_size);
    gpubuf work_buffer;
    if(alloc_work_size)
    {
        ASSERT_EQ(work_buffer.alloc(alloc_work_size), hipSuccess);

        void*         work_buffer_ptr;
        rocfft_status set_work_expected_status;
        if(give_null_work_buf)
        {
            work_buffer_ptr          = nullptr;
            set_work_expected_status = rocfft_status_invalid_work_buffer;
        }
        else
        {
            work_buffer_ptr          = work_buffer.data();
            set_work_expected_status = rocfft_status_success;
        }
        ASSERT_EQ(rocfft_execution_info_set_work_buffer(info, work_buffer_ptr, alloc_work_size),
                  set_work_expected_status);
    }

    // allocate 2x length for complex
    std::vector<float> data_host(length * 2, 1.0f);
    gpubuf             data_device;
    auto               data_size_bytes = data_host.size() * sizeof(float);

    ASSERT_EQ(data_device.alloc(data_size_bytes), hipSuccess);
    ASSERT_EQ(
        hipMemcpy(data_device.data(), data_host.data(), data_size_bytes, hipMemcpyHostToDevice),
        hipSuccess);
    std::vector<void*> ibuffers(1, static_cast<void*>(data_device.data()));

    ASSERT_EQ(rocfft_execute(plan, ibuffers.data(), nullptr, info), exec_status_expected);

    rocfft_execution_info_destroy(info);
    rocfft_plan_destroy(plan);
}

// check what happens if work memory is required but is not provided
// - library should allocate
TEST(rocfft_UnitTest, workmem_missing)
{
    PROB_SKIP_UNITTEST();

    try
    {
        workmem_test([](size_t) { return 0; }, rocfft_status_success);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// check what happens if work memory is required but not enough is provided
TEST(rocfft_UnitTest, workmem_small)
{
    PROB_SKIP_UNITTEST();

    try
    {
        workmem_test([](size_t requested) { return requested / 2; },
                     rocfft_status_invalid_work_buffer);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// hard to imagine this being a problem, but try giving too much as well
TEST(rocfft_UnitTest, workmem_big)
{
    PROB_SKIP_UNITTEST();

    try
    {
        workmem_test([](size_t requested) { return requested * 2; }, rocfft_status_success);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// check if a user explicitly gives a null pointer - set work buffer
// should fail, but transform should succeed because library
// allocates
TEST(rocfft_UnitTest, workmem_null)
{
    PROB_SKIP_UNITTEST();

    try
    {
        workmem_test([](size_t requested) { return requested; }, rocfft_status_success, true);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

static const size_t RTC_PROBLEM_SIZE = 2304;
// runtime compilation cache tests main loop
void rtc_cache_main()
{
    PROB_SKIP_UNITTEST();

    // PRECONDITIONS

    // - set cache location to custom path, requires uninitializing
    //   the lib and reinitializing with some env vars
    // - also enable RTC logging so we can tell when something was
    //   actually compiled
    const std::string rtc_cache_path = std::tmpnam(nullptr);
    const std::string rtc_log_path   = std::tmpnam(nullptr);

    void*  empty_cache           = nullptr;
    size_t empty_cache_bytes     = 0;
    void*  onekernel_cache       = nullptr;
    size_t onekernel_cache_bytes = 0;

    // cleanup
    LocalCleanup cleanup([=]() {
        // close log file handles
        rocfft_cleanup();
        remove(rtc_cache_path.c_str());
        remove(rtc_log_path.c_str());
        // re-init lib now that the env vars are gone
        rocfft_setup();
        if(empty_cache)
            rocfft_cache_buffer_free(empty_cache);
        if(onekernel_cache)
            rocfft_cache_buffer_free(onekernel_cache);
    });

    rocfft_cleanup();
    EnvironmentSetTemp cache_env("ROCFFT_RTC_CACHE_PATH", rtc_cache_path.c_str());
    EnvironmentSetTemp layer_env("ROCFFT_LAYER", "32");
    EnvironmentSetTemp log_env("ROCFFT_LOG_RTC_PATH", rtc_log_path.c_str());
    rocfft_setup();

    // - serialize empty cache as baseline
    ASSERT_EQ(rocfft_cache_serialize(&empty_cache, &empty_cache_bytes), rocfft_status_success);

    // END PRECONDITIONS

    // pick a length that's runtime compiled
    auto build_plan = [&]() {
        rocfft_plan plan = nullptr;
        ASSERT_TRUE(rocfft_status_success
                    == rocfft_plan_create(&plan,
                                          rocfft_placement_inplace,
                                          rocfft_transform_type_complex_forward,
                                          rocfft_precision_single,
                                          1,
                                          &RTC_PROBLEM_SIZE,
                                          1,
                                          nullptr));
        // we don't need to actually execute the plan, so we can
        // destroy it right away.  this ensures that we don't hold on
        // to a plan after we cleanup the library
        rocfft_plan_destroy(plan);
        plan = nullptr;
    };
    // check the RTC log to see if an FFT kernel got compiled
    auto fft_kernel_was_compiled = [&]() {
        // HACK: logging is done in a worker thread, so sleep for a
        // bit to give it a chance to actually write.  It at least
        // should flush after writing.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        // look for a ROCFFT_RTC_BEGIN line that indicates RTC happened
        std::ifstream logfile(rtc_log_path);
        std::string   line;
        while(std::getline(logfile, line))
        {
            if(line.find("ROCFFT_RTC_BEGIN") != std::string::npos
               && line.find("fft_") != std::string::npos)
                return true;
        }
        return false;
    };

    // build a plan that requires runtime compilation,
    // close logs and ensure a kernel was built
    build_plan();
    ASSERT_EQ(rocfft_cache_serialize(&onekernel_cache, &onekernel_cache_bytes),
              rocfft_status_success);
    rocfft_cleanup();
    ASSERT_TRUE(fft_kernel_was_compiled());

    // serialized cache should be bigger than empty cache
    ASSERT_GT(onekernel_cache_bytes, empty_cache_bytes);

    // blow away the cache, reinit the library,
    // retry building the plan again and ensure the kernel was rebuilt
    remove(rtc_cache_path.c_str());
    rocfft_setup();
    build_plan();
    rocfft_cache_buffer_free(onekernel_cache);
    onekernel_cache = nullptr;
    ASSERT_EQ(rocfft_cache_serialize(&onekernel_cache, &onekernel_cache_bytes),
              rocfft_status_success);
    rocfft_cleanup();
    ASSERT_TRUE(fft_kernel_was_compiled());
    ASSERT_GT(onekernel_cache_bytes, empty_cache_bytes);

    // re-init library without blowing away cache.  rebuild plan and
    // check that the kernel was not recompiled.
    rocfft_setup();
    build_plan();
    rocfft_cleanup();
    ASSERT_FALSE(fft_kernel_was_compiled());

    // blow away cache again, deserialize one-kernel cache.  re-init
    // library and rebuild plan - kernel should again not be
    // recompiled
    remove(rtc_cache_path.c_str());
    rocfft_setup();
    ASSERT_EQ(rocfft_cache_deserialize(onekernel_cache, onekernel_cache_bytes),
              rocfft_status_success);
    rocfft_cleanup();
    ASSERT_FALSE(fft_kernel_was_compiled());

    rocfft_setup();
    build_plan();
    rocfft_cleanup();
    ASSERT_FALSE(fft_kernel_was_compiled());

    // use the cache as a system cache and make the user one an empty
    // in-memory cache.  kernel should still not be recompiled.
    EnvironmentSetTemp cache_sys_env("ROCFFT_RTC_SYS_CACHE_PATH", rtc_cache_path.c_str());
    EnvironmentSetTemp cache_empty_env("ROCFFT_RTC_CACHE_PATH", ":memory:");
    rocfft_setup();
    build_plan();
    rocfft_cleanup();
    ASSERT_FALSE(fft_kernel_was_compiled());

    // check that the system cache is not written to, even if it's
    // writable by the current user.  after removing the cache, the
    // kernel should always be recompiled since rocFFT has no durable
    // place to write it to.
    remove(rtc_cache_path.c_str());
    rocfft_setup();
    build_plan();
    rocfft_cleanup();
    ASSERT_TRUE(fft_kernel_was_compiled());
    rocfft_setup();
    build_plan();
    rocfft_cleanup();
    ASSERT_TRUE(fft_kernel_was_compiled());
}

// run the main body of rtc cache tests twice to uncover potential
// problems with thread reuse between iterations
TEST(rocfft_UnitTest, rtc_cache_iter_1)
{
    try
    {
        rtc_cache_main();
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

TEST(rocfft_UnitTest, rtc_cache_iter_2)
{
    try
    {
        rtc_cache_main();
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// make sure cache API functions tolerate null pointers without crashing
TEST(rocfft_UnitTest, rtc_cache_null)
{
    PROB_SKIP_UNITTEST();

    try
    {
        void*  buf     = nullptr;
        size_t buf_len = 0;
        ASSERT_EQ(rocfft_cache_serialize(nullptr, &buf_len), rocfft_status_invalid_arg_value);
        ASSERT_EQ(rocfft_cache_serialize(&buf, nullptr), rocfft_status_invalid_arg_value);
        ASSERT_EQ(rocfft_cache_buffer_free(nullptr), rocfft_status_success);
        ASSERT_EQ(rocfft_cache_deserialize(nullptr, 12345), rocfft_status_invalid_arg_value);
        ASSERT_EQ(rocfft_cache_deserialize(&buf_len, 0), rocfft_status_invalid_arg_value);
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

static fs::path amdclangpp_exe()
{
    // look relative to current exe
#ifdef _WIN32
    char current_exe[MAX_PATH];
    auto err = GetModuleFileNameA(nullptr, current_exe, MAX_PATH);
    if(err == 0 || err == MAX_PATH)
        return {};
    static const char* amdclang_name = "amdclang++.exe";
#else
    char current_exe[PATH_MAX];
    auto err = readlink("/proc/self/exe", current_exe, PATH_MAX);
    if(err == -1 || err == PATH_MAX)
        return {};
    current_exe[err] = '\0';

    static const char* amdclang_name = "amdclang++";
#endif

    return fs::path{current_exe}.parent_path() / ".." / "lib" / "llvm" / "bin" / amdclang_name;
}

TEST(rocfft_UnitTest, rtc_test_harness)
{
    SKIP_ON_QUICK_TESTS();
    PROB_SKIP_UNITTEST();

    try
    {
        // NOTE: compiler is searched for relative to current
        // executable, so this test is expected to be skipped if not
        // run in an installed ROCm prefix
        auto compiler = amdclangpp_exe();
        if(!fs::exists(compiler))
            GTEST_SKIP() << "amdclang++ not found at " << compiler;

        rocfft_cleanup();

        LocalCleanup cleanup([]() {
            // reinit rocFFT so caching goes back to normal
            rocfft_cleanup();
            rocfft_setup();
        });

        // extra scope to control lifetime of env vars
        {
            // create a temporary directory to hold all of the temp files
            // that get created
            const fs::path tmp_path = std::tmpnam(nullptr);
            try
            {
                fs::create_directory(tmp_path);
            }
            catch(fs::filesystem_error& e)
            {
                GTEST_SKIP() << "unable to create temp dir for test harnesses: " << e.what();
            }

            // activate writing of rtc test harnesses
            EnvironmentSetTemp env_harness("ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS", "1");

            // set path for writing rtc test harnesses source files
            EnvironmentSetTemp env_harness_path("ROCFFT_DEBUG_KERNEL_HARNESS_PATH",
                                                tmp_path.string().c_str());

            // ensure every kernel gets compiled once
            EnvironmentSetTemp env_cache("ROCFFT_RTC_CACHE_PATH", ":memory:");
            EnvironmentSetTemp env_sys_cache("ROCFFT_RTC_SYS_CACHE_PATH", ":memory:");

            rocfft_setup();

            // construct a few different types of plans to try to get all
            // different kernels compiled

            auto create_destroy_plan
                = [](rocfft_transform_type type, const size_t dim, const size_t* lengths) -> void {
                rocfft_plan plan = nullptr;
                ASSERT_EQ(rocfft_plan_create(&plan,
                                             rocfft_placement_inplace,
                                             type,
                                             rocfft_precision_single,
                                             dim,
                                             lengths,
                                             1,
                                             nullptr),
                          rocfft_status_success);
                ASSERT_EQ(rocfft_plan_destroy(plan), rocfft_status_success);
                plan = nullptr;
            };
            // large 1D R2C + C2R
            const size_t L1D_PROBLEM_SIZE[1] = {16384};
            create_destroy_plan(rocfft_transform_type_real_forward, 1, L1D_PROBLEM_SIZE);
            create_destroy_plan(rocfft_transform_type_real_inverse, 1, L1D_PROBLEM_SIZE);

            // small bluestein R2C + C2R (also covers odd length)
            const size_t SMALL_BLUESTEIN_PROBLEM_SIZE[1] = {37};
            create_destroy_plan(
                rocfft_transform_type_real_forward, 1, SMALL_BLUESTEIN_PROBLEM_SIZE);
            create_destroy_plan(
                rocfft_transform_type_real_inverse, 1, SMALL_BLUESTEIN_PROBLEM_SIZE);

            // large bluestein C2C
            const size_t LARGE_BLUESTEIN_PROBLEM_SIZE[1] = {8191};
            create_destroy_plan(
                rocfft_transform_type_complex_forward, 1, LARGE_BLUESTEIN_PROBLEM_SIZE);

            // L1D_TRTRT
            const size_t L1D_TRTRT_PROBLEM_SIZE[1] = {680};
            create_destroy_plan(rocfft_transform_type_complex_forward, 1, L1D_TRTRT_PROBLEM_SIZE);

            // small 3D (exercises 2D_SINGLE)
            const size_t SMALL_3D_PROBLEM_SIZE[3] = {25, 25, 25};
            create_destroy_plan(rocfft_transform_type_complex_forward, 3, SMALL_3D_PROBLEM_SIZE);

            // larger 3D
            const size_t LARGE_3D_PROBLEM_SIZE[3] = {200, 200, 200};
            create_destroy_plan(rocfft_transform_type_complex_forward, 3, LARGE_3D_PROBLEM_SIZE);

            // now try to compile each file - they'd need hand-editing to test
            // something useful, but we can at least ensure they build.

            // enumerate all the files
            std::vector<std::pair<std::string, int>> files;
            size_t                                   i = 0;
            for(;; ++i)
            {
                // construct name of main file
                fs::path main_file
                    = tmp_path / ("rocfft_kernel_harness_" + std::to_string(i) + ".cpp");

                if(!fs::exists(main_file))
                    break;

                files.emplace_back(main_file.string(), -1);
            }

            // we should have generated at least a few kernels
            ASSERT_FALSE(files.empty());

#ifdef _OPENMP
#pragma omp parallel for num_threads(rocfft_concurrency())
#endif
            for(i = 0; i < files.size(); ++i)
            {
                std::stringstream command;
#ifdef _WIN32
                static const char* PREFIX = "cmd /S /C \"";
                // Windows headers need to be told to not break std::min
                static const char* EXTRA_DEFINES = " -DNOMINMAX";
                static const char* OUTPUT_NULL   = "NUL";
                static const char* SUFFIX        = "\"";
#else
                static const char* PREFIX        = "";
                static const char* EXTRA_DEFINES = "";
                static const char* OUTPUT_NULL   = "/dev/null";
                static const char* SUFFIX        = "";
#endif
                command << PREFIX << std::quoted(compiler.string()) << EXTRA_DEFINES
                        << " --no-offloadlib -x hip -c -std=c++20 -o " << OUTPUT_NULL << " "
                        << std::quoted(files[i].first) << SUFFIX;
                // NOTE: using system() for launching subprocesses for simplicity
                // and portability
                files[i].second = std::system(command.str().c_str());
            }

            // check that all compiles succeeded
            for(const auto& file : files)
            {
                ASSERT_EQ(file.second, 0);
            }

            // clean up temporary files
            try
            {
                fs::remove_all(tmp_path);
            }
            catch(fs::filesystem_error&)
            {
                // this should work, but ignore errors as the build
                // status is what matters for this test
            }
        }
    }
    ROCFFT_CATCH_TEST_EXCEPTIONS;
}

// Plan capacity tests are stress tests and aren't really adding
// extra code path coverage over other test cases.  ASAN can hit
// problems with address space fragmentation with a huge number of
// plans, so disable these test cases in that build.
#if !__has_feature(address_sanitizer) && !defined(__SANITIZE_ADDRESS__)

// Create M identical Bluestein plans concurrently to stress the
// hipModule refcount cache.  Plans destroyed before returning.
static void run_plan_capacity_test(size_t M)
{
    constexpr size_t length = 9973;

    std::vector<rocfft_plan> plans(M, nullptr);
    std::atomic<bool>        any_failure{false};
    std::atomic<size_t>      first_failure_idx{SIZE_MAX};
    std::atomic<int>         last_status{(int)rocfft_status_success};

    try
    {
#pragma omp parallel for num_threads(rocfft_concurrency()) schedule(dynamic, 64)
        for(size_t i = 0; i < M; ++i)
        {
            if(any_failure.load(std::memory_order_relaxed))
                continue;

            rocfft_plan p      = nullptr;
            auto        status = rocfft_plan_create(&p,
                                             rocfft_placement_inplace,
                                             rocfft_transform_type_complex_forward,
                                             rocfft_precision_single,
                                             /*dim*/ 1,
                                             &length,
                                             /*batch*/ 1,
                                             /*description*/ nullptr);
            if(status != rocfft_status_success)
            {
                size_t expected = SIZE_MAX;
                first_failure_idx.compare_exchange_strong(expected, i);
                last_status.store((int)status, std::memory_order_relaxed);
                any_failure.store(true, std::memory_order_release);
                continue;
            }
            plans[i] = p;
        }

        for(auto p : plans)
            if(p)
                EXPECT_EQ(rocfft_plan_destroy(p), rocfft_status_success);

        ASSERT_FALSE(any_failure.load())
            << "rocfft_plan_create failed at i=" << first_failure_idx.load() << " (M=" << M
            << ", status=" << last_status.load() << ")";
    }
    catch(const std::bad_alloc&)
    {
        for(auto p : plans)
            if(p)
                rocfft_plan_destroy(p);
        GTEST_SKIP() << "host memory allocation failure (M=" << M << ")";
    }
}

// Regression test for the active_modules refcount cache: pre-fix
// rocFFT fails around 65k plans due to vm.max_map_count exhaustion.
TEST(rocfft_UnitTest, plan_capacity_100k)
{
    SKIP_ON_QUICK_TESTS();
    PROB_SKIP_UNITTEST();
    run_plan_capacity_test(100'000);
}

// 1M-plan capacity test.  DISABLED_ because of runtime cost;
// run manually with --gtest_also_run_disabled_tests.
TEST(rocfft_UnitTest, DISABLED_plan_capacity_1m)
{
    SKIP_ON_QUICK_TESTS();
    PROB_SKIP_UNITTEST();
    run_plan_capacity_test(1'000'000);
}

#endif

// Test calling rocfft_destroy after any library singletons are torn down
TEST(rocfft_DeathTest, plan_destroyed_at_exit)
{
    SKIP_ON_QUICK_TESTS();
    PROB_SKIP_UNITTEST();

    struct exit_time_plan
    {
        rocfft_plan plan = nullptr;
        ~exit_time_plan()
        {
            if(plan)
                (void)rocfft_plan_destroy(plan);
        }
    };

    auto create_plan_destroyed_at_exit = []() -> void {
        // Create object with static lifetime - we're aiming to have this
        // be destroyed after any library singleton that might do device
        // memory accounting.
        static exit_time_plan holder;

        size_t length = 64;
        if(rocfft_plan_create(&holder.plan,
                              rocfft_placement_inplace,
                              rocfft_transform_type_complex_forward,
                              rocfft_precision_single,
                              1,
                              &length,
                              1,
                              nullptr)
           != rocfft_status_success)
            std::exit(2);
        std::exit(0);
    };

    // Death tests run in a fresh process, so library singletons are
    // created after the static plan holder.
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    EXPECT_EXIT(create_plan_destroyed_at_exit(), ::testing::ExitedWithCode(0), "");
}
