// MIT License
//
// Copyright (c) 2024-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include "../../common/utils_custom_type.hpp"
#include "../../common/utils_data_generation.hpp"
#include "../../common/utils_device_ptr.hpp"

// including Windows.h from test_utils_memory_check.hpp includes
// macro definitions max and min which conflict with rocPRIM code.
#define NOMINMAX

// required test headers
#include "indirect_iterator.hpp"
#include "test_seed.hpp"
#include "test_utils.hpp"
#include "test_utils_assertions.hpp"
#include "test_utils_custom_float_type.hpp"
#include "test_utils_custom_test_types.hpp"
#include "test_utils_data_generation.hpp"
#include "test_utils_hipgraphs.hpp"
#include "test_utils_memory_check.hpp"

// required rocprim headers
#include <rocprim/block/block_radix_rank.hpp>
#include <rocprim/config.hpp>
#include <rocprim/device/config_types.hpp>
#include <rocprim/device/detail/device_config_helper.hpp>
#include <rocprim/device/device_nth_element.hpp>
#include <rocprim/device/device_transform.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
#include <rocprim/functional.hpp>
#include <rocprim/types.hpp>

#include <algorithm>
#include <cstddef>
#include <stdint.h>
#include <vector>

// Params for tests
template<class KeyType,
         class CompareFunction    = rocprim::less<KeyType>,
         class Config             = rocprim::default_config,
         bool UseGraphs           = false,
         bool UseIndirectIterator = false>
struct DeviceNthelementParams
{
    using key_type                              = KeyType;
    using compare_function                      = CompareFunction;
    using config                                = Config;
    static constexpr bool use_graphs            = UseGraphs;
    static constexpr bool use_indirect_iterator = UseIndirectIterator;
};

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_cpp_14(InputVector     input,
                           OutputVector    output,
                           unsigned int    nth_element,
                           CompareFunction compare_op)
{
    using key_type = typename InputVector::value_type;

    // Calculate sorted input results on host
    std::vector<key_type> sorted_input(input);
    std::sort(sorted_input.begin(), sorted_input.end(), compare_op);

    // Calculate sorted output results on host
    std::vector<key_type> sorted_output(output);

    // Sort numbers before nth element
    std::sort(sorted_output.begin(), sorted_output.begin() + nth_element, compare_op);

    // Sort numbers after nth element
    std::sort(sorted_output.begin() + nth_element + 1, sorted_output.end(), compare_op);

    // Check if the values are the same
    ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(sorted_output, sorted_input));
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_cpp_17(InputVector     input,
                           OutputVector    output,
                           unsigned int    nth_element,
                           CompareFunction compare_op)
{
    using key_type = typename InputVector::value_type;

    std::vector<key_type> sorted_input(input);
    std::nth_element(sorted_input.begin(),
                     sorted_input.begin() + nth_element,
                     sorted_input.end(),
                     compare_op);

    // Sort numbers before nth element for input
    std::sort(sorted_input.begin(), sorted_input.begin() + nth_element, compare_op);

    // Sort numbers after nth element for input
    std::sort(sorted_input.begin() + nth_element + 1, sorted_input.end(), compare_op);

    // Calculate sorted output results on host
    std::vector<key_type> sorted_output(output);

    // Sort numbers before nth element for output
    std::sort(sorted_output.begin(), sorted_output.begin() + nth_element, compare_op);

    // Sort numbers after nth element for output
    std::sort(sorted_output.begin() + nth_element + 1, sorted_output.end(), compare_op);

    ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(sorted_output, sorted_input));
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare(InputVector     input,
                    OutputVector    output,
                    unsigned int    nth_element,
                    CompareFunction compare_op)
{
    compare_cpp_14(input, output, nth_element, compare_op);
    compare_cpp_17(input, output, nth_element, compare_op);
}

// ---------------------------------------------------------
// Test for ops taking single input value
// ---------------------------------------------------------

template<class Params>
class RocprimDeviceNthelementTests : public ::testing::Test
{
public:
    using key_type                              = typename Params::key_type;
    using compare_function                      = typename Params::compare_function;
    using config                                = typename Params::config;
    const bool            debug_synchronous     = false;
    static constexpr bool use_graphs            = Params::use_graphs;
    static constexpr bool use_indirect_iterator = Params::use_indirect_iterator;
};

using RocprimDeviceNthelementTestsParams = ::testing::Types<
    DeviceNthelementParams<unsigned short>,
    DeviceNthelementParams<signed char>,
    DeviceNthelementParams<int>,
    DeviceNthelementParams<common::custom_type<int, int, true>>,
    DeviceNthelementParams<unsigned long>,
    DeviceNthelementParams<long long>,
    DeviceNthelementParams<float>,
    DeviceNthelementParams<int8_t>,
    DeviceNthelementParams<uint8_t>,
    DeviceNthelementParams<rocprim::half, rocprim::less<rocprim::half>>,
    DeviceNthelementParams<rocprim::bfloat16, rocprim::less<rocprim::bfloat16>>,
    DeviceNthelementParams<short>,
    DeviceNthelementParams<double>,
    DeviceNthelementParams<common::custom_type<float, float, true>>,
    DeviceNthelementParams<test_utils::custom_float_type>,
    DeviceNthelementParams<test_utils::custom_test_array_type<int, 4>>,
    // DeviceNthelementParams<int, rocprim::less<int>, rocprim::default_config, true>, // Graphs currently do not work
    DeviceNthelementParams<int, rocprim::less<int>, rocprim::default_config, false, true>,
    DeviceNthelementParams<int, rocprim::greater<int>>,
    DeviceNthelementParams<
        int,
        rocprim::less<int>,
        rocprim::nth_element_config<128, 4, 32, 16, rocprim::block_radix_rank_algorithm::basic>>>;

TYPED_TEST_SUITE(RocprimDeviceNthelementTests, RocprimDeviceNthelementTestsParams);

TYPED_TEST(RocprimDeviceNthelementTests, NthelementKey)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                       = typename TestFixture::key_type;
    using compare_function               = typename TestFixture::compare_function;
    using config                         = typename TestFixture::config;
    const bool     debug_synchronous     = TestFixture::debug_synchronous;
    constexpr bool use_indirect_iterator = TestFixture::use_indirect_iterator;

    // The size loop alternates between in place and not in place
    bool in_place = false;

    for(unsigned int seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(unsigned int size : test_utils::get_sizes(seed_value))
        {
            hipStream_t stream = 0; // default
            if(TestFixture::use_graphs)
            {
                // Default stream does not support hipGraph stream capture, so create one
                HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            }

            SCOPED_TRACE(testing::Message() << "with size = " << size);

            in_place                 = !in_place;
            unsigned int nth_element = 0;
            if(size > 0)
            {
                nth_element = test_utils::get_random_value<unsigned int>(0, size - 1, seed_value);
            }

            SCOPED_TRACE(testing::Message() << "with nth_element = " << nth_element);

            // Generate data
            std::vector<key_type> input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            common::device_ptr<key_type> d_input(input);
            common::device_ptr<key_type> d_output_alloc;
            d_output_alloc.resize(in_place ? 0 : size);
            common::device_ptr<key_type>& d_output = in_place ? d_input : d_output_alloc;

            const auto input_it
                = test_utils::wrap_in_indirect_iterator<use_indirect_iterator>(d_input.get());

            // compare function
            compare_function compare_op;

            // Get size of d_temp_storage
            size_t temp_storage_size_bytes;
            if(in_place)
            {
                HIP_CHECK(rocprim::nth_element<config>(nullptr,
                                                       temp_storage_size_bytes,
                                                       input_it,
                                                       nth_element,
                                                       input.size(),
                                                       compare_op,
                                                       stream,
                                                       debug_synchronous));
            }
            else
            {
                HIP_CHECK(rocprim::nth_element<config>(nullptr,
                                                       temp_storage_size_bytes,
                                                       input_it,
                                                       d_output.get(),
                                                       nth_element,
                                                       input.size(),
                                                       compare_op,
                                                       stream,
                                                       debug_synchronous));
            }

            // temp_storage_size_bytes must be >0
            ASSERT_GT(temp_storage_size_bytes, 0);

            // allocate temporary storage
            common::device_ptr<void> d_temp_storage(temp_storage_size_bytes);

            test_utils::GraphHelper gHelper;

            if(TestFixture::use_graphs)
            {
                gHelper.startStreamCapture(stream);
            }

            if(in_place)
            {
                // Run
                HIP_CHECK(rocprim::nth_element<config>(d_temp_storage.get(),
                                                       temp_storage_size_bytes,
                                                       input_it,
                                                       nth_element,
                                                       input.size(),
                                                       compare_op,
                                                       stream,
                                                       debug_synchronous));
            }
            else
            {
                // Run
                HIP_CHECK(rocprim::nth_element<config>(d_temp_storage.get(),
                                                       temp_storage_size_bytes,
                                                       input_it,
                                                       d_output.get(),
                                                       nth_element,
                                                       input.size(),
                                                       compare_op,
                                                       stream,
                                                       debug_synchronous));
            }

            if(TestFixture::use_graphs)
            {
                gHelper.createAndLaunchGraph(stream);
            }

            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());

            // Copy output to host
            const auto output = d_output.load();

            if(size > 0)
            {
                compare(input, output, nth_element, compare_op);
            }

            if(TestFixture::use_graphs)
            {
                gHelper.cleanupGraphHelper();
                HIP_CHECK(hipStreamDestroy(stream));
            }
        }
    }
}

// This test is used to see if it does not end up in endless recursion when
// the equality bucket logic fails.
TEST(RocprimNthelementKeySameTests, NthelementKeySame)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type               = int;
    using compare_function       = rocprim::less<int>;
    const bool debug_synchronous = false;

    unsigned int seed_value = rand();
    for(unsigned int size : test_utils::get_sizes(seed_value))
    {
        hipStream_t stream = 0; // default
        SCOPED_TRACE(testing::Message() << "with size = " << size);

        auto nth_element = 0;
        SCOPED_TRACE(testing::Message() << "with nth_element = " << nth_element);

        // Generate data
        std::vector<key_type> input(size, 8);

        common::device_ptr<key_type> d_input(input);

        // compare function
        compare_function compare_op;

        // Get size of d_temp_storage
        size_t temp_storage_size_bytes;
        HIP_CHECK(rocprim::nth_element(nullptr,
                                       temp_storage_size_bytes,
                                       d_input.get(),
                                       d_input.get(),
                                       nth_element,
                                       input.size(),
                                       compare_op,
                                       stream,
                                       debug_synchronous));

        // temp_storage_size_bytes must be >0
        ASSERT_GT(temp_storage_size_bytes, 0);

        // allocate temporary storage
        common::device_ptr<void> d_temp_storage(temp_storage_size_bytes);

        // Run
        HIP_CHECK(rocprim::nth_element(d_temp_storage.get(),
                                       temp_storage_size_bytes,
                                       d_input.get(),
                                       d_input.get(),
                                       nth_element,
                                       input.size(),
                                       compare_op,
                                       stream,
                                       debug_synchronous));

        HIP_CHECK(hipGetLastError());

        // Copy output to host
        const auto output = d_input.load();

        // Check if the values are the same
        ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(input, output));
    }
}

namespace
{

struct large_nth_element_key_op
{
    ROCPRIM_HOST_DEVICE
    uint8_t operator()(const size_t i) const
    {
        return static_cast<uint8_t>(255 - (i % 256));
    }
};

// Returns the value at sorted position 'k' of the keys generated by large_nth_element_key_op.
uint8_t large_nth_element_expected(const size_t size, const size_t k)
{
    size_t end = 0;
    for(size_t value = 0; value < 256; ++value)
    {
        // Value 'v' is generated at indices i with i % 256 == 255 - v.
        const size_t residue = 255 - value;
        end += size / 256 + (residue < size % 256 ? 1 : 0);
        if(k < end)
        {
            return static_cast<uint8_t>(value);
        }
    }
    return 255;
}

} // namespace

TEST(RocprimNthelementKeyTests, LargeIndices)
{
    GTEST_SKIP_ASAN();
    GTEST_SKIP_VALGRIND();

    using key_type = uint8_t;

    const int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    hipStream_t stream            = 0;
    const bool  debug_synchronous = false;

    // Sizes around the 2^31 and 2^32 boundaries, where 32-bit offsets and prefixes overflow.
    const std::vector<size_t> sizes = {(size_t{1} << 31) - 255,
                                       (size_t{1} << 31) + 257,
                                       (size_t{1} << 32) + 1031,
                                       (size_t{1} << 33) + 3};

    for(const size_t size : sizes)
    {
        SCOPED_TRACE(testing::Message() << "with size = " << size);

        test_utils::MemCheck memcheck;

        key_type* d_keys;
        MEMCHECK_OR_BREAK_ALLOC_DEVICE_BYTES(size * sizeof(*d_keys))
        hipError_t malloc_status = common::hipMallocHelper(&d_keys, size * sizeof(*d_keys));
        if(malloc_status == hipErrorOutOfMemory)
        {
            (void)hipGetLastError(); // reset internally recorded HIP error
            std::cout << "Out of memory. Skipping size = " << size << std::endl;
            break;
        }
        HIP_CHECK(malloc_status);

        size_t temp_storage_size_bytes;
        HIP_CHECK(rocprim::nth_element(nullptr,
                                       temp_storage_size_bytes,
                                       d_keys,
                                       0,
                                       size,
                                       rocprim::less<key_type>(),
                                       stream,
                                       debug_synchronous));
        ASSERT_GT(temp_storage_size_bytes, 0);

        void* d_temp_storage = nullptr;
        if(!memcheck.alloc_device_bytes(temp_storage_size_bytes))
        {
            HIP_CHECK(hipFree(d_keys));
            break;
        }
        malloc_status = common::hipMallocHelper(&d_temp_storage, temp_storage_size_bytes);
        if(malloc_status == hipErrorOutOfMemory)
        {
            (void)hipGetLastError(); // reset internally recorded HIP error
            std::cout << "Out of memory. Skipping size = " << size << std::endl;
            HIP_CHECK(hipFree(d_keys));
            break;
        }
        HIP_CHECK(malloc_status);

        for(const size_t nth : {size / 4, size / 2, size - 1 - size / 512, size - 1})
        {
            SCOPED_TRACE(testing::Message() << "with nth = " << nth);

            HIP_CHECK(rocprim::transform(rocprim::make_counting_iterator<size_t>(0),
                                         d_keys,
                                         size,
                                         large_nth_element_key_op{},
                                         stream,
                                         debug_synchronous));

            HIP_CHECK(rocprim::nth_element(d_temp_storage,
                                           temp_storage_size_bytes,
                                           d_keys,
                                           nth,
                                           size,
                                           rocprim::less<key_type>(),
                                           stream,
                                           debug_synchronous));
            HIP_CHECK(hipDeviceSynchronize());

            // Check the nth element and a window of elements around it.
            constexpr size_t window = 4096;
            const size_t     begin  = nth >= window ? nth - window : 0;
            const size_t     end    = std::min(size, nth + window + 1);

            std::vector<key_type> output(end - begin);
            HIP_CHECK(hipMemcpy(output.data(),
                                d_keys + begin,
                                output.size() * sizeof(key_type),
                                hipMemcpyDeviceToHost));

            const key_type nth_value = output[nth - begin];
            ASSERT_EQ(nth_value, large_nth_element_expected(size, nth));
            for(size_t i = begin; i < end; ++i)
            {
                if(i < nth)
                {
                    ASSERT_LE(output[i - begin], nth_value) << "with index = " << i;
                }
                else if(i > nth)
                {
                    ASSERT_GE(output[i - begin], nth_value) << "with index = " << i;
                }
            }
        }

        HIP_CHECK(hipFree(d_keys));
        HIP_CHECK(hipFree(d_temp_storage));
    }
}
