// MIT License
//
// Copyright (c) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include "test_utils_sort_comparator.hpp"
#include "test_utils_types.hpp"

// required rocprim headers
#include <rocprim/block/block_radix_rank.hpp>
#include <rocprim/config.hpp>
#include <rocprim/device/config_types.hpp>
#include <rocprim/device/detail/device_config_helper.hpp>
#include <rocprim/device/device_partial_sort.hpp>
#include <rocprim/device/device_partial_sort_config.hpp>
#include <rocprim/device/device_transform.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
#include <rocprim/functional.hpp>
#include <rocprim/types.hpp>

#include <algorithm>
#include <cstddef>
#include <stdint.h>
#include <type_traits>
#include <vector>

// Params for tests
template<class KeyType,
         class CompareFunction    = ::rocprim::less<KeyType>,
         class Config             = ::rocprim::default_config,
         bool UseGraphs           = false,
         bool UseIndirectIterator = false,
         class Decomposer         = ::rocprim::identity_decomposer>
struct DevicePartialSortParams
{
    using key_type                              = KeyType;
    using compare_function                      = CompareFunction;
    using config                                = Config;
    using decomposer                            = Decomposer;
    static constexpr bool use_graphs            = UseGraphs;
    static constexpr bool use_indirect_iterator = UseIndirectIterator;
};

template<class Params>
class RocprimDevicePartialSortTests : public ::testing::Test
{
public:
    using key_type                              = typename Params::key_type;
    using compare_function                      = typename Params::compare_function;
    using config                                = typename Params::config;
    using decomposer                            = typename Params::decomposer;
    const bool            debug_synchronous     = false;
    static constexpr bool use_graphs            = Params::use_graphs;
    static constexpr bool use_indirect_iterator = Params::use_indirect_iterator;
};

// TODO no graph support
using RocprimDevicePartialSortTestsParams = ::testing::Types<
    DevicePartialSortParams<unsigned short>,
    DevicePartialSortParams<char>,
    DevicePartialSortParams<const int>,
    DevicePartialSortParams<common::custom_type<int, int, true>>,
    DevicePartialSortParams<unsigned long>,
    DevicePartialSortParams<long long, ::rocprim::greater<long long>>,
    DevicePartialSortParams<const float>,
    DevicePartialSortParams<int8_t>,
    DevicePartialSortParams<uint8_t>,
    DevicePartialSortParams<rocprim::half>,
    DevicePartialSortParams<rocprim::bfloat16>,
    DevicePartialSortParams<double>,
    DevicePartialSortParams<common::custom_type<float, float, true>>,
    DevicePartialSortParams<test_utils::custom_float_type>,
    DevicePartialSortParams<test_utils::custom_test_array_type<int, 4>>,
    DevicePartialSortParams<int, ::rocprim::less<int>, rocprim::default_config, false, true>,
    DevicePartialSortParams<
        int,
        ::rocprim::less<int>,
        rocprim::partial_sort_config<
            rocprim::
                nth_element_config<128, 4, 32, 16, rocprim::block_radix_rank_algorithm::basic>>>,
    DevicePartialSortParams<
        common::custom_type<int, int, true>,
        ::rocprim::less<common::custom_type<int, int, true>>,
        rocprim::default_config,
        false,
        false,
        test_utils::custom_test_type_decomposer<common::custom_type<int, int, true>>>>;

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_partial_sort_cpp_14(InputVector     input,
                                        OutputVector    output,
                                        size_t          middle,
                                        CompareFunction compare_op)
{
    using key_type = typename InputVector::value_type;

    if(input.size() == 0)
    {
        return;
    }

    // Calculate sorted input results on host
    std::vector<key_type> sorted_input(input);
    std::sort(sorted_input.begin(), sorted_input.end(), compare_op);

    // Calculate sorted output results on host
    std::vector<key_type> sorted_output(output);
    std::sort(sorted_output.begin() + middle + 1, sorted_output.end(), compare_op);

    // Check if the values are the same
    ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(sorted_output, sorted_input));
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_partial_sort_cpp_17(InputVector     input,
                                        OutputVector    output,
                                        size_t          middle,
                                        CompareFunction compare_op)
{
    using key_type = typename InputVector::value_type;

    if(input.size() == 0)
    {
        return;
    }

    // Calculate sorted input results on host
    std::vector<key_type> sorted_input(input);
    std::partial_sort(sorted_input.begin(),
                      sorted_input.begin() + middle + 1,
                      sorted_input.end(),
                      compare_op);
    std::sort(sorted_input.begin() + middle + 1, sorted_input.end(), compare_op);

    // Calculate sorted output results on host
    std::vector<key_type> sorted_output(output);
    std::sort(sorted_output.begin() + middle + 1, sorted_output.end(), compare_op);

    // Check if the values are the same
    ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(sorted_output, sorted_input));
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_partial_sort(InputVector     input,
                                 OutputVector    output,
                                 size_t          middle,
                                 CompareFunction compare_op)
{
    compare_partial_sort_cpp_14(input, output, middle, compare_op);
    compare_partial_sort_cpp_17(input, output, middle, compare_op);
}

struct RocprimDevicePartialSortTestsNameGenerator
{
    template<class T>
    static std::string type_tag_or_custom()
    {
        using U = std::remove_cv_t<T>;
        if constexpr(std::is_same_v<U, test_utils::custom_float_type>) return "CustomFloatType";
        else if constexpr(std::is_same_v<U, test_utils::custom_test_array_type<int, 4>>)
            return "ArrayInt32x4";
        else return type_tag<U>();
    }

    // A unique token per distinct config
    template<class Config>
    static std::string config_tag()
    {
        if constexpr(std::is_same_v<Config, ::rocprim::default_config>) return "";
        else if constexpr(std::is_same_v<
                              Config,
                              ::rocprim::partial_sort_config<::rocprim::nth_element_config<
                                  128,
                                  4,
                                  32,
                                  16,
                                  ::rocprim::block_radix_rank_algorithm::basic>>>)
            return "_CfgNth128";
        else
            static_assert(dependent_false<Config>::value,
                          "config_tag: add a unique token for this config");
    }

    // A unique token per distinct decomposer
    template<class Decomposer>
    static std::string decomposer_tag()
    {
        if constexpr(std::is_same_v<Decomposer, ::rocprim::identity_decomposer>) return "";
        else if constexpr(std::is_same_v<
                              Decomposer,
                              test_utils::custom_test_type_decomposer<
                                  common::custom_type<int, int, true>>>)
            return "_DecompCustomInt2";
        else
            static_assert(dependent_false<Decomposer>::value,
                          "decomposer_tag: add a unique token for this decomposer");
    }

    template<class Params>
    static std::string GetName(int /*index*/)
    {
        std::string n = type_tag_or_custom<typename Params::key_type>();
        n += config_tag<typename Params::config>();
        n += decomposer_tag<typename Params::decomposer>();
        if constexpr(Params::use_graphs) n += "_Graphs";
        if constexpr(Params::use_indirect_iterator) n += "_Indirect";
        return n;
    }
};

TYPED_TEST_SUITE(RocprimDevicePartialSortTests,
                 RocprimDevicePartialSortTestsParams,
                 RocprimDevicePartialSortTestsNameGenerator);

TYPED_TEST(RocprimDevicePartialSortTests, PartialSort)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                              = std::remove_cv_t<typename TestFixture::key_type>;
    using compare_function                      = typename TestFixture::compare_function;
    using config                                = typename TestFixture::config;
    using decomposer                            = typename TestFixture::decomposer;
    const bool            debug_synchronous     = TestFixture::debug_synchronous;
    constexpr bool        use_indirect_iterator = TestFixture::use_indirect_iterator;

    for(size_t seed_index = 0; seed_index < number_of_runs; ++seed_index)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            std::vector<size_t> middles = {0};

            if(size > 1)
            {
                middles.push_back(size - 1);
                middles.push_back(test_utils::get_random_value<size_t>(1, size - 1, seed_value));
            }

            for(size_t middle : middles)
            {
                SCOPED_TRACE(testing::Message() << "with middle = " << middle);

                hipStream_t stream = 0; // default
                if(TestFixture::use_graphs)
                {
                    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
                }

                std::vector<key_type> input = test_utils::get_random_data_wrapped<key_type>(
                    size,
                    common::generate_limits<key_type>::min(),
                    common::generate_limits<key_type>::max(),
                    seed_value);

                common::device_ptr<key_type> d_input(input);

                common::device_ptr<key_type>& d_output = d_input;

                const auto input_it
                    = test_utils::wrap_in_indirect_iterator<use_indirect_iterator>(d_input.get());

                compare_function compare_op;
                decomposer       decomposer_op;

                // Allocate temporary storage
                size_t temp_storage_size_bytes;
                HIP_CHECK(rocprim::partial_sort<config>(nullptr,
                                                        temp_storage_size_bytes,
                                                        input_it,
                                                        middle,
                                                        size,
                                                        compare_op,
                                                        stream,
                                                        debug_synchronous,
                                                        decomposer_op));

                ASSERT_GT(temp_storage_size_bytes, 0);

                common::device_ptr<void> d_temp_storage(temp_storage_size_bytes);

                test_utils::GraphHelper gHelper;
                if(TestFixture::use_graphs)
                {
                    gHelper.startStreamCapture(stream);
                }
                HIP_CHECK(rocprim::partial_sort<config>(d_temp_storage.get(),
                                                        temp_storage_size_bytes,
                                                        input_it,
                                                        middle,
                                                        size,
                                                        compare_op,
                                                        stream,
                                                        debug_synchronous));

                HIP_CHECK(hipGetLastError());

                if(TestFixture::use_graphs)
                {
                    gHelper.createAndLaunchGraph(stream);
                }

                const auto output = d_output.load();

                compare_partial_sort(input, output, middle, compare_op);

                if(TestFixture::use_graphs)
                {
                    gHelper.cleanupGraphHelper();
                    HIP_CHECK(hipStreamDestroy(stream));
                }
            }
        }
    }
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_partial_sort_copy_cpp_14(InputVector     input,
                                             OutputVector    output,
                                             OutputVector    orignal_output,
                                             size_t          middle,
                                             CompareFunction compare_op)
{
    using key_type = typename InputVector::value_type;

    if(input.size() == 0)
    {
        return;
    }
    std::vector<key_type> expected_output;
    // Calculate sorted input results on host
    std::vector<key_type> sorted_input(input);
    std::sort(sorted_input.begin(), sorted_input.end(), compare_op);

    expected_output.insert(expected_output.end(),
                           sorted_input.begin(),
                           sorted_input.begin() + std::min(middle + 1, sorted_input.size()));

    if(middle + 1 < orignal_output.size())
    {
        expected_output.insert(expected_output.end(),
                               orignal_output.begin() + middle + 1,
                               orignal_output.end());
    }

    // Check if the values are the same
    ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(output, expected_output));
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_partial_sort_copy_cpp_17(InputVector     input,
                                             OutputVector    output,
                                             OutputVector    orignal_output,
                                             size_t          middle,
                                             CompareFunction compare_op)
{
    using key_type = typename InputVector::value_type;

    if(input.size() == 0)
    {
        return;
    }

    // Calculate sorted input results on host
    std::vector<key_type> sorted_output(orignal_output);
    std::partial_sort_copy(input.begin(),
                           input.end(),
                           sorted_output.begin(),
                           sorted_output.begin() + middle + 1,
                           compare_op);

    // Check if the values are the same
    ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(sorted_output, output));
}

template<class InputVector, class OutputVector, class CompareFunction>
void inline compare_partial_sort_copy(InputVector     input,
                                      OutputVector    output,
                                      OutputVector    orignal_output,
                                      size_t          middle,
                                      CompareFunction compare_op)
{
    compare_partial_sort_copy_cpp_14(input, output, orignal_output, middle, compare_op);
    compare_partial_sort_copy_cpp_17(input, output, orignal_output, middle, compare_op);
}

TYPED_TEST(RocprimDevicePartialSortTests, PartialSortCopy)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                              = std::remove_cv_t<typename TestFixture::key_type>;
    using compare_function                      = typename TestFixture::compare_function;
    using config                                = typename TestFixture::config;
    using decomposer                            = typename TestFixture::decomposer;
    const bool            debug_synchronous     = TestFixture::debug_synchronous;
    constexpr bool        input_is_const        = std::is_const_v<typename TestFixture::key_type>;
    constexpr bool        use_indirect_iterator = TestFixture::use_indirect_iterator;

    for(size_t seed_index = 0; seed_index < number_of_runs; ++seed_index)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            std::vector<size_t> middles = {0};

            if(size > 1)
            {
                middles.push_back(size - 1);
                middles.push_back(test_utils::get_random_value<size_t>(1, size - 1, seed_value));
            }

            for(size_t middle : middles)
            {
                SCOPED_TRACE(testing::Message() << "with middle = " << middle);

                hipStream_t stream = 0; // default
                if(TestFixture::use_graphs)
                {
                    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
                }

                std::vector<key_type> input = test_utils::get_random_data_wrapped<key_type>(
                    size,
                    common::generate_limits<key_type>::min(),
                    common::generate_limits<key_type>::max(),
                    seed_value);
                std::vector<key_type> output_original
                    = test_utils::get_random_data_wrapped<key_type>(
                        size,
                        common::generate_limits<key_type>::min(),
                        common::generate_limits<key_type>::max(),
                        seed_value + 1);

                common::device_ptr<key_type> d_input(input);
                common::device_ptr<key_type> d_output(output_original);

                const auto input_it = test_utils::wrap_in_indirect_iterator<use_indirect_iterator>(
                    test_utils::wrap_in_const<input_is_const>(d_input.get()));

                compare_function compare_op;
                decomposer       decomposer_op;

                // Allocate temporary storage
                size_t temp_storage_size_bytes{};

                HIP_CHECK(rocprim::partial_sort_copy<config>(nullptr,
                                                             temp_storage_size_bytes,
                                                             input_it,
                                                             d_output.get(),
                                                             middle,
                                                             size,
                                                             compare_op,
                                                             stream,
                                                             debug_synchronous,
                                                             decomposer_op));

                ASSERT_GT(temp_storage_size_bytes, 0);

                common::device_ptr<void> d_temp_storage(temp_storage_size_bytes);

                test_utils::GraphHelper gHelper;
                if(TestFixture::use_graphs)
                {
                    gHelper.startStreamCapture(stream);
                }

                HIP_CHECK(rocprim::partial_sort_copy<config>(d_temp_storage.get(),
                                                             temp_storage_size_bytes,
                                                             input_it,
                                                             d_output.get(),
                                                             middle,
                                                             size,
                                                             compare_op,
                                                             stream,
                                                             debug_synchronous));

                HIP_CHECK(hipGetLastError());

                if(TestFixture::use_graphs)
                {
                    gHelper.createAndLaunchGraph(stream);
                }

                const auto output = d_output.load();

                compare_partial_sort_copy(input, output, output_original, middle, compare_op);

                if(TestFixture::use_graphs)
                {
                    gHelper.cleanupGraphHelper();
                    HIP_CHECK(hipStreamDestroy(stream));
                }
            }
        }
    }
}

namespace
{

struct large_partial_sort_key_op
{
    ROCPRIM_HOST_DEVICE
    uint8_t operator()(const size_t i) const
    {
        return static_cast<uint8_t>(255 - (i % 256));
    }
};

} // namespace

TEST(RocprimDevicePartialSortLargeTests, LargeIndices)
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
    const std::vector<size_t> sizes = {(size_t{1} << 31) + 257,
                                       (size_t{1} << 32) + 1031,
                                       (size_t{1} << 33) + 3};

    for(const size_t size : sizes)
    {
        SCOPED_TRACE(testing::Message() << "with size = " << size);

        test_utils::MemCheck memcheck;

        const size_t middle = size / 2;
        SCOPED_TRACE(testing::Message() << "with middle = " << middle);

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
        HIP_CHECK(rocprim::partial_sort(nullptr,
                                        temp_storage_size_bytes,
                                        d_keys,
                                        middle,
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

        HIP_CHECK(rocprim::transform(rocprim::make_counting_iterator<size_t>(0),
                                     d_keys,
                                     size,
                                     large_partial_sort_key_op{},
                                     stream,
                                     debug_synchronous));

        HIP_CHECK(rocprim::partial_sort(d_temp_storage,
                                        temp_storage_size_bytes,
                                        d_keys,
                                        middle,
                                        size,
                                        rocprim::less<key_type>(),
                                        stream,
                                        debug_synchronous));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(d_temp_storage));

        if(!memcheck.alloc_host<key_type>(size))
        {
            HIP_CHECK(hipFree(d_keys));
            break;
        }
        std::vector<key_type> output(size);
        HIP_CHECK(
            hipMemcpy(output.data(), d_keys, size * sizeof(key_type), hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_keys));

        // Count of each key value in the input. Value 'v' is generated at indices i with
        // i % 256 == 255 - v.
        std::vector<size_t> counts(256);
        for(size_t value = 0; value < 256; ++value)
        {
            counts[value] = size / 256 + ((255 - value) < size % 256 ? 1 : 0);
        }

        // [0, middle) must hold the 'middle' smallest keys in sorted order, so it must exactly
        // match the sorted input there.
        size_t index = 0;
        for(size_t value = 0; value < 256 && index < middle; ++value)
        {
            const size_t value_end = std::min(middle, index + counts[value]);
            const auto   mismatch  = std::find_if(output.begin() + index,
                                               output.begin() + value_end,
                                               [value](key_type k) { return k != value; });
            ASSERT_TRUE(mismatch == output.begin() + value_end)
                << "with index = " << (mismatch - output.begin());
            index = value_end;
        }

        // The remaining keys must not be smaller than the largest key in [0, middle).
        const key_type max_sorted = output[middle - 1];
        const auto     too_small  = std::find_if(output.begin() + middle,
                                            output.end(),
                                            [max_sorted](key_type k) { return k < max_sorted; });
        ASSERT_TRUE(too_small == output.end()) << "with index = " << (too_small - output.begin());
    }
}
