// MIT License
//
// Copyright (c) 2017-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef TEST_DEVICE_SEGMENTED_RADIX_SORT_HPP_
#define TEST_DEVICE_SEGMENTED_RADIX_SORT_HPP_

#include "../common_test_header.hpp"

#include "../../common/utils_data_generation.hpp"
#include "../../common/utils_device_ptr.hpp"

// required test headers
#include "test_seed.hpp"
#include "test_utils.hpp"
#include "test_utils_assertions.hpp"
#include "test_utils_data_generation.hpp"
#include "test_utils_memory_check.hpp"
#include "test_utils_sort_checker.hpp"
#include "test_utils_sort_comparator.hpp"

// required rocprim headers
#include <rocprim/device/config_types.hpp>
#include <rocprim/device/detail/device_config_helper.hpp>
#include <rocprim/device/device_segmented_radix_sort.hpp>
#include <rocprim/functional.hpp>
#include <rocprim/types/double_buffer.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

template<class Key,
         class Value,
         bool         Descending,
         unsigned int StartBit,
         unsigned int EndBit,
         unsigned int MinSegmentLength,
         unsigned int MaxSegmentLength,
         bool         UseGraph = false,
         class Config          = rocprim::default_config>
struct params
{
    using key_type                                   = Key;
    using value_type                                 = Value;
    static constexpr bool         descending         = Descending;
    static constexpr unsigned int start_bit          = StartBit;
    static constexpr unsigned int end_bit            = EndBit;
    static constexpr unsigned int min_segment_length = MinSegmentLength;
    static constexpr unsigned int max_segment_length = MaxSegmentLength;
    static constexpr bool         use_graph          = UseGraph;
    using config                                     = Config;
};

using config_default
    = rocprim::segmented_radix_sort_config<4, //< radix bits
                                           rocprim::kernel_config<256, //< sort block size,
                                                                  4>>; //< items per thread

using config_semi_custom
    = rocprim::segmented_radix_sort_config<3, //< radix bits
                                           rocprim::kernel_config<128, //< sort block size
                                                                  4>, //< items per thread
                                           rocprim::WarpSortConfig<16, //< logical warp size small
                                                                   8>, //< items per thread small
                                           false>; //< enable unpartitioned sort

using config_semi_custom_warp_config
    = rocprim::segmented_radix_sort_config<3, //< radix bits
                                           rocprim::kernel_config<128, //< sort block size
                                                                  4>, //< items per thread
                                           rocprim::WarpSortConfig<16, //< logical warp size small
                                                                   2, //< items per thread small
                                                                   512, //< block size small
                                                                   0>, //< partitioning threshold
                                           true>; //< enable unpartitioned sort

using config_custom
    = rocprim::segmented_radix_sort_config<3, //< radix bits
                                           rocprim::kernel_config<128, //< sort block size
                                                                  4>, //< items per thread
                                           rocprim::WarpSortConfig<16, //< logical warp size small
                                                                   2, //< items per thread small
                                                                   512, //< block size small
                                                                   0, //< partitioning threshold
                                                                   32, //< logical warp size medium
                                                                   4, //< items per thread medium
                                                                   256>, //< block size medium
                                           true>; //< enable unpartitioned sort

template<class Params>
class RocprimDeviceSegmentedRadixSort : public ::testing::Test
{
public:
    using params = Params;
};

TYPED_TEST_SUITE_P(RocprimDeviceSegmentedRadixSort);

template<typename TestFixture>
inline void sort_keys()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                           = typename TestFixture::params::key_type;
    using config                             = typename TestFixture::params::config;
    static constexpr bool         descending = TestFixture::params::descending;
    static constexpr bool         use_graphs = TestFixture::params::use_graph;
    static constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    static constexpr unsigned int end_bit    = TestFixture::params::end_bit;

    using offset_type = unsigned int;

    hipStream_t stream = 0;

    const bool debug_synchronous = false;

    std::random_device         rd;
    std::default_random_engine gen(rd());

    common::uniform_int_distribution<size_t> segment_length_dis(
        TestFixture::params::min_segment_length,
        TestFixture::params::max_segment_length);

    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<offset_type> offsets;
            unsigned int             segments_count = 0;
            size_t                   offset         = 0;
            while(offset < size)
            {
                const size_t segment_length = segment_length_dis(gen);
                offsets.push_back(offset);
                segments_count++;
                offset += segment_length;
            }
            offsets.push_back(size);

            common::device_ptr<key_type> d_keys_input(keys_input);
            common::device_ptr<key_type> d_keys_output(size);

            common::device_ptr<offset_type> d_offsets(offsets);

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_keys_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys_input.get(),
                            d_keys_output.get(),
                            size,
                            segments_count,
                            d_offsets.get(),
                            d_offsets.get() + 1,
                            start_bit,
                            end_bit,
                            stream,
                            debug_synchronous);
                    }
                    return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                      temporary_storage_bytes,
                                                                      d_keys_input.get(),
                                                                      d_keys_output.get(),
                                                                      size,
                                                                      segments_count,
                                                                      d_offsets.get(),
                                                                      d_offsets.get() + 1,
                                                                      start_bit,
                                                                      end_bit,
                                                                      stream,
                                                                      debug_synchronous);
                },
                stream,
                use_graphs);

            // Calculate expected results on host
            std::vector<key_type> expected(keys_input);
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(
                    expected.begin() + offsets[i],
                    expected.begin() + offsets[i + 1],
                    test_utils::key_comparator<key_type, descending, start_bit, end_bit>());
            }

            const auto keys_output = d_keys_output.load();

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, expected));
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

template<typename TestFixture>
inline void sort_keys_empty_data()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                           = typename TestFixture::params::key_type;
    using config                             = typename TestFixture::params::config;
    static constexpr bool         descending = TestFixture::params::descending;
    static constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    static constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool         use_graphs = TestFixture::params::use_graph;

    using offset_type = unsigned int;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const std::vector<size_t> sizes = {0, 1024};
    for(size_t size : sizes)
    {
        SCOPED_TRACE(testing::Message() << "with size = " << size);
        const std::vector<size_t> segments_counts = {0, 1};
        for(size_t segments_count : segments_counts)
        {
            unsigned int seed_value = seeds[0];
            SCOPED_TRACE(testing::Message() << "with segments_count = " << segments_count);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<offset_type> offsets(2);
            offsets[0] = 0;
            offsets[1] = 0;

            common::device_ptr<key_type> d_keys(keys_input);

            common::device_ptr<offset_type> d_offsets(offsets);

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_keys_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys.get(),
                            d_keys.get(),
                            size,
                            segments_count,
                            d_offsets.get(),
                            d_offsets.get() + 1,
                            start_bit,
                            end_bit,
                            stream);
                    }
                    else
                    {
                        return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                          temporary_storage_bytes,
                                                                          d_keys.get(),
                                                                          d_keys.get(),
                                                                          size,
                                                                          segments_count,
                                                                          d_offsets.get(),
                                                                          d_offsets.get() + 1,
                                                                          start_bit,
                                                                          end_bit,
                                                                          stream);
                    }
                },
                stream,
                use_graphs);

            const auto keys_output = d_keys.load();

            // Output should not have changed
            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, keys_input));
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

// Radix bits of the config, or 0 if they are not known at compile time (e.g. default_config).
template<class Config, class = void>
struct config_radix_bits
{
    static constexpr unsigned int value = 0;
};

template<class Config>
struct config_radix_bits<Config, std::void_t<decltype(Config::radix_bits)>>
{
    static constexpr unsigned int value = Config::radix_bits;
};

template<typename TestFixture>
inline void sort_keys_large_segments()
{
    GTEST_SKIP_ASAN();
    GTEST_SKIP_VALGRIND();

    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id= " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;
    constexpr std::size_t  uint_max   = ::std::numeric_limits<unsigned int>::max();

    // A large segment is sorted by a single block, so the runtime is proportional to the number of
    // radix passes and can be quite long. To keep it reasonable, we only sort as many bits as
    // needed to keep the parity of the number of passes, and with that every transition between
    // the input, output and temporary buffers of the full bit range: 3 passes if it is odd, 4 if
    // it is even. The last pass sorts as many bits as the last pass of the full bit range, which
    // may be fewer than radix_bits. Sorting the full bit range is covered by the other tests.
    constexpr unsigned int radix_bits = config_radix_bits<config>::value;
    constexpr unsigned int bits       = end_bit - start_bit;
    constexpr unsigned int passes     = radix_bits == 0 ? 0 : (bits + radix_bits - 1) / radix_bits;
    constexpr unsigned int sort_passes
        = passes % 2 == 1 ? std::min(passes, 3u) : std::min(passes, 4u);
    constexpr unsigned int sort_end_bit = passes == 0 ? end_bit
                                                      : start_bit + (sort_passes - 1) * radix_bits
                                                            + (bits - (passes - 1) * radix_bits);

    using offset_type = size_t;

    constexpr size_t size           = uint_max + 1;
    constexpr size_t segments_count = 1;
    constexpr size_t offsets_count  = segments_count + 1;
    // Generating the whole input on the host is slow and needs a lot of host memory. Instead,
    // a random tile is generated and repeated on the device.
    constexpr size_t tile_size = std::min(size_t{1} << 20, size);

    SCOPED_TRACE(testing::Message() << "with size= " << size);
    SCOPED_TRACE(testing::Message()
                 << "with sorted bits= [" << start_bit << ", " << sort_end_bit << ")");

    test_utils::MemCheck memcheck;
    if(!memcheck.alloc_device<key_type>(3 * size))
    {
        GTEST_SKIP() << "Not enough device memory for size = " << size;
    }

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        // Generate data
        std::vector<key_type> keys_tile = test_utils::get_random_data_wrapped<key_type>(
            tile_size,
            common::generate_limits<key_type>::min(),
            common::generate_limits<key_type>::max(),
            seed_value);

        std::vector<offset_type> offsets(offsets_count);
        offsets[0] = 0;
        offsets[1] = static_cast<offset_type>(size);

        common::device_ptr<key_type>    d_keys_input;
        common::device_ptr<key_type>    d_keys_output;
        common::device_ptr<offset_type> d_offsets;

        if(!d_keys_input.resize_with_memory_check(size)
           || !d_keys_output.resize_with_memory_check(size)
           || !d_offsets.resize_with_memory_check(offsets_count))
        {
            std::cout << "Out of memory. Skipping test for size = " << size << std::endl;
            break;
        }
        d_keys_input.store(keys_tile);
        for(size_t filled = tile_size; filled < size; filled *= 2)
        {
            HIP_CHECK(hipMemcpy(d_keys_input.get() + filled,
                                d_keys_input.get(),
                                std::min(filled, size - filled) * sizeof(key_type),
                                hipMemcpyDeviceToDevice));
        }
        // Fill the output with the unsorted input, so a sort that writes nothing is always detected
        HIP_CHECK(hipMemcpy(d_keys_output.get(),
                            d_keys_input.get(),
                            size * sizeof(key_type),
                            hipMemcpyDeviceToDevice));
        d_offsets.store(offsets);

        test_utils::test_kernel_wrapper(
            [&](void* d_temporary_storage, auto& temporary_storage_bytes)
            {
                if constexpr(descending)
                {
                    return rocprim::segmented_radix_sort_keys_desc<config>(d_temporary_storage,
                                                                           temporary_storage_bytes,
                                                                           d_keys_input.get(),
                                                                           d_keys_output.get(),
                                                                           size,
                                                                           segments_count,
                                                                           d_offsets.get(),
                                                                           d_offsets.get() + 1,
                                                                           start_bit,
                                                                           sort_end_bit,
                                                                           stream);
                }
                else
                {
                    return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                      temporary_storage_bytes,
                                                                      d_keys_input.get(),
                                                                      d_keys_output.get(),
                                                                      size,
                                                                      segments_count,
                                                                      d_offsets.get(),
                                                                      d_offsets.get() + 1,
                                                                      start_bit,
                                                                      sort_end_bit,
                                                                      stream);
                }
            },
            stream,
            use_graphs);
        if(::testing::Test::IsSkipped())
        {
            break; // not return, so the graph stream is still destroyed after the loop
        }

        bool all_blocks_sorted = true;
        for(size_t s = 0; s < segments_count; ++s)
        {
            all_blocks_sorted &= test_utils::device_sort_check(
                d_keys_output.get() + offsets[s],
                offsets[s + 1] - offsets[s],
                test_utils::key_comparator<key_type, descending, start_bit, sort_end_bit>());
        }
        ASSERT_TRUE(all_blocks_sorted);
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

// Segments that start or end beyond 2^32 elements.
template<typename TestFixture>
inline void sort_keys_large_offsets()
{
    GTEST_SKIP_ASAN();
    GTEST_SKIP_VALGRIND();

    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    constexpr std::size_t  uint_max   = ::std::numeric_limits<unsigned int>::max();

    using offset_type = size_t;

    // The first segment crosses 2^32, the others start after it. The segment lengths cover all
    // the ways a segment can be sorted (long segments are radix sorted in multiple passes).
    constexpr size_t          long_segment_length = size_t{1} << 16;
    const std::vector<size_t> segment_lengths
        = {long_segment_length, long_segment_length, 1000, 100, 10, 0, 1};

    std::vector<offset_type> offsets = {uint_max + 1 - long_segment_length / 2};
    for(const size_t segment_length : segment_lengths)
    {
        offsets.push_back(offsets.back() + segment_length);
    }
    const size_t segments_count = segment_lengths.size();
    const size_t first_offset   = offsets.front();
    const size_t size           = offsets.back();
    // Only the keys of the segments are initialized, the rest of the input is never read
    const size_t keys_count = size - first_offset;

    SCOPED_TRACE(testing::Message() << "with size = " << size);
    SCOPED_TRACE(testing::Message() << "with first_offset = " << first_offset);

    test_utils::MemCheck memcheck;
    if(!memcheck.alloc_device<key_type>(3 * size))
    {
        GTEST_SKIP() << "Not enough device memory for size = " << size;
    }

    common::device_ptr<key_type>    d_keys_input;
    common::device_ptr<key_type>    d_keys_output;
    common::device_ptr<offset_type> d_offsets;

    if(!d_keys_input.resize_with_memory_check(size) || !d_keys_output.resize_with_memory_check(size)
       || !d_offsets.resize_with_memory_check(offsets.size()))
    {
        GTEST_SKIP() << "Out of memory. Skipping test for size = " << size;
    }
    d_offsets.store(offsets);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        // Generate data
        std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
            keys_count,
            common::generate_limits<key_type>::min(),
            common::generate_limits<key_type>::max(),
            seed_value);

        d_keys_input.store(keys_input, first_offset);
        // Fill the output with the unsorted input, so a sort that writes nothing is always detected
        HIP_CHECK(hipMemcpy(d_keys_output.get() + first_offset,
                            d_keys_input.get() + first_offset,
                            keys_count * sizeof(key_type),
                            hipMemcpyDeviceToDevice));

        test_utils::test_kernel_wrapper(
            [&](void* d_temporary_storage, auto& temporary_storage_bytes)
            {
                if constexpr(descending)
                {
                    return rocprim::segmented_radix_sort_keys_desc<config>(d_temporary_storage,
                                                                           temporary_storage_bytes,
                                                                           d_keys_input.get(),
                                                                           d_keys_output.get(),
                                                                           size,
                                                                           segments_count,
                                                                           d_offsets.get(),
                                                                           d_offsets.get() + 1,
                                                                           start_bit,
                                                                           end_bit);
                }
                else
                {
                    return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                      temporary_storage_bytes,
                                                                      d_keys_input.get(),
                                                                      d_keys_output.get(),
                                                                      size,
                                                                      segments_count,
                                                                      d_offsets.get(),
                                                                      d_offsets.get() + 1,
                                                                      start_bit,
                                                                      end_bit);
                }
            },
            hipStreamDefault);
        if(::testing::Test::IsSkipped())
        {
            // Out of memory for the temporary storage
            return;
        }

        // Calculate expected results on host
        std::vector<key_type> expected(keys_input);
        for(size_t i = 0; i < segments_count; i++)
        {
            std::stable_sort(
                expected.begin() + (offsets[i] - first_offset),
                expected.begin() + (offsets[i + 1] - first_offset),
                test_utils::key_comparator<key_type, descending, start_bit, end_bit>());
        }

        std::vector<key_type> keys_output(keys_count);
        HIP_CHECK(hipMemcpy(keys_output.data(),
                            d_keys_output.get() + first_offset,
                            keys_count * sizeof(key_type),
                            hipMemcpyDeviceToHost));

        ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, expected));
    }
}

// A segment longer than 2^32 in which the count of a digit, and the start of the following digit,
// do not fit into 32 bits.
template<typename TestFixture>
inline void sort_keys_large_digit_counts()
{
    GTEST_SKIP_ASAN();
    GTEST_SKIP_VALGRIND();

    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                   = typename TestFixture::params::key_type;
    using config                     = typename TestFixture::params::config;
    constexpr bool        descending = TestFixture::params::descending;
    constexpr std::size_t uint_max   = ::std::numeric_limits<unsigned int>::max();

    static_assert(std::is_integral<key_type>::value, "The keys are built from integer values");

    using offset_type = size_t;

    // A large segment is sorted by a single block, so only the lowest bit is sorted to keep the
    // runtime reasonable. That is a single pass, with all keys but the last tail_size ones in the
    // first digit of the sort order.
    constexpr unsigned int sort_start_bit = 0;
    constexpr unsigned int sort_end_bit   = 1;
    const key_type         first_key      = descending ? 1 : 0;
    const key_type         second_key     = descending ? 0 : 1;

    constexpr size_t size           = uint_max + 1 + (size_t{1} << 20);
    constexpr size_t tail_size      = size_t{1} << 10;
    constexpr size_t segments_count = 1;
    constexpr size_t tile_size      = size_t{1} << 20;

    SCOPED_TRACE(testing::Message() << "with size = " << size);

    test_utils::MemCheck memcheck;
    if(!memcheck.alloc_device<key_type>(3 * size))
    {
        GTEST_SKIP() << "Not enough device memory for size = " << size;
    }

    const std::vector<offset_type> offsets = {0, size};

    common::device_ptr<key_type>    d_keys_input;
    common::device_ptr<key_type>    d_keys_output;
    common::device_ptr<offset_type> d_offsets;

    if(!d_keys_input.resize_with_memory_check(size) || !d_keys_output.resize_with_memory_check(size)
       || !d_offsets.resize_with_memory_check(offsets.size()))
    {
        GTEST_SKIP() << "Out of memory. Skipping test for size = " << size;
    }
    d_offsets.store(offsets);

    // The input is tail_size second keys followed by first keys, so the sorted output is
    // first keys followed by tail_size second keys.
    d_keys_input.store(std::vector<key_type>(tile_size, first_key));
    for(size_t filled = tile_size; filled < size; filled *= 2)
    {
        HIP_CHECK(hipMemcpy(d_keys_input.get() + filled,
                            d_keys_input.get(),
                            std::min(filled, size - filled) * sizeof(key_type),
                            hipMemcpyDeviceToDevice));
    }
    d_keys_input.store(std::vector<key_type>(tail_size, second_key));
    // Fill the output with the unsorted input, so a sort that writes nothing is always detected
    HIP_CHECK(hipMemcpy(d_keys_output.get(),
                        d_keys_input.get(),
                        size * sizeof(key_type),
                        hipMemcpyDeviceToDevice));

    test_utils::test_kernel_wrapper(
        [&](void* d_temporary_storage, auto& temporary_storage_bytes)
        {
            if constexpr(descending)
            {
                return rocprim::segmented_radix_sort_keys_desc<config>(d_temporary_storage,
                                                                       temporary_storage_bytes,
                                                                       d_keys_input.get(),
                                                                       d_keys_output.get(),
                                                                       size,
                                                                       segments_count,
                                                                       d_offsets.get(),
                                                                       d_offsets.get() + 1,
                                                                       sort_start_bit,
                                                                       sort_end_bit);
            }
            else
            {
                return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                  temporary_storage_bytes,
                                                                  d_keys_input.get(),
                                                                  d_keys_output.get(),
                                                                  size,
                                                                  segments_count,
                                                                  d_offsets.get(),
                                                                  d_offsets.get() + 1,
                                                                  sort_start_bit,
                                                                  sort_end_bit);
            }
        },
        hipStreamDefault);
    if(::testing::Test::IsSkipped())
    {
        // Out of memory for the temporary storage
        return;
    }

    // Check the output in chunks, so that it never needs to fit into host memory as a whole
    constexpr size_t      chunk_size = size_t{1} << 24;
    std::vector<key_type> keys_output(chunk_size);
    for(size_t chunk_begin = 0; chunk_begin < size; chunk_begin += chunk_size)
    {
        const size_t chunk_length = std::min(chunk_size, size - chunk_begin);
        HIP_CHECK(hipMemcpy(keys_output.data(),
                            d_keys_output.get() + chunk_begin,
                            chunk_length * sizeof(key_type),
                            hipMemcpyDeviceToHost));
        for(size_t i = 0; i < chunk_length; ++i)
        {
            const size_t   index    = chunk_begin + i;
            const key_type expected = index < size - tail_size ? first_key : second_key;
            if(keys_output[i] != expected)
            {
                FAIL() << "keys_output[" << index
                       << "] = " << static_cast<long long>(keys_output[i]) << ", expected "
                       << static_cast<long long>(expected);
            }
        }
    }
}

template<typename TestFixture>
inline void sort_keys_large_num_segments()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id= " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using value_type                  = rocprim::empty_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;

    using offset_type        = size_t;
    using segment_index_type = size_t;
    using segments_index_to_offset_op_t
        = test_utils::segments_index_to_offset_op<offset_type, segment_index_type>;

    constexpr size_t num_launch = 2;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const rocprim::detail::target current_target(stream);
    using Selector = rocprim::detail::segmented_radix_sort_config_selector<key_type, value_type>;
    using Config   = rocprim::default_config;
    const auto         params     = rocprim::detail::get_config<Selector>(Config{}, current_target);
    const unsigned int block_size = params.kernel_config.block_size;

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        std::default_random_engine                  gen(seed_value);
        std::uniform_int_distribution<unsigned int> segment_length_dis(
            TestFixture::params::min_segment_length,
            TestFixture::params::max_segment_length);
        const segment_index_type segments_count
            = ::std::numeric_limits<unsigned int>::max() / block_size * num_launch;
        const unsigned int           segment_length       = segment_length_dis(gen);
        constexpr segment_index_type full_segments_count  = 5U;
        const segment_index_type     empty_segments_count = segments_count - full_segments_count;
        offset_type                  size                 = full_segments_count * segment_length;

        SCOPED_TRACE(testing::Message() << "with segments_count= " << segments_count);
        SCOPED_TRACE(testing::Message() << "with segment_length= " << segment_length);
        SCOPED_TRACE(testing::Message() << "with size= " << size);

        // Generate data
        std::vector<key_type> keys_input;
        try
        {
            keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);
        }
        catch(const std::bad_alloc&)
        {
            SCOPED_TRACE(testing::Message() << "Out of (host) memory. Skipping size = " << size);
            GTEST_SKIP();
            return;
        }

        common::device_ptr<key_type> d_keys_input;
        common::device_ptr<key_type> d_keys_output;

        if(!d_keys_input.resize_with_memory_check(size)
           || !d_keys_output.resize_with_memory_check(size))
        {
            std::cout << "Out of memory. Skipping test for size = " << size << std::endl;
            break;
        }
        d_keys_input.store(keys_input);

        auto offsets
            = ::rocprim::make_transform_iterator(::rocprim::make_counting_iterator(offset_type{0}),
                                                 segments_index_to_offset_op_t{empty_segments_count,
                                                                               segments_count,
                                                                               segment_length,
                                                                               size});

        test_utils::test_kernel_wrapper(
            [&](void* d_temporary_storage, auto& temporary_storage_bytes)
            {
                if constexpr(descending)
                {
                    return rocprim::segmented_radix_sort_keys_desc<config>(d_temporary_storage,
                                                                           temporary_storage_bytes,
                                                                           d_keys_input.get(),
                                                                           d_keys_output.get(),
                                                                           size,
                                                                           segments_count,
                                                                           offsets,
                                                                           offsets + 1,
                                                                           start_bit,
                                                                           end_bit,
                                                                           stream);
                }
                else
                {
                    return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                      temporary_storage_bytes,
                                                                      d_keys_input.get(),
                                                                      d_keys_output.get(),
                                                                      size,
                                                                      segments_count,
                                                                      offsets,
                                                                      offsets + 1,
                                                                      start_bit,
                                                                      end_bit,
                                                                      stream);
                }
            },
            stream,
            use_graphs);

        bool all_blocks_sorted = true;
        for(segment_index_type s = empty_segments_count; s < segments_count; ++s)
        {
            all_blocks_sorted &= test_utils::device_sort_check(
                d_keys_output.get() + offsets[s],
                offsets[s + 1] - offsets[s],
                test_utils::key_comparator<key_type, descending, start_bit, end_bit>());
        }
        ASSERT_TRUE(all_blocks_sorted);
    }
}

template<typename TestFixture>
inline void sort_keys_unspecified_ranges()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;

    using offset_type = unsigned int;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    std::random_device         rd;
    std::default_random_engine gen(rd());

    common::uniform_int_distribution<size_t> segment_length_dis(
        TestFixture::params::min_segment_length,
        TestFixture::params::max_segment_length);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<offset_type> begin_offsets;
            unsigned int             segments_count = 0;
            size_t                   offset         = 0;
            while(offset < size)
            {
                const size_t segment_length = segment_length_dis(gen);
                begin_offsets.push_back(offset);
                segments_count++;
                offset += segment_length;
            }
            begin_offsets.push_back(size);
            std::vector<offset_type> end_offsets(begin_offsets.cbegin() + 1, begin_offsets.cend());
            begin_offsets.pop_back();

            size_t empty_segments = segments_count / 16;

            std::vector<bool> is_empty_segment(segments_count, false);
            std::fill(is_empty_segment.begin(), is_empty_segment.begin() + empty_segments, true);
            std::shuffle(is_empty_segment.begin(), is_empty_segment.end(), gen);

            for(size_t i = 0; i < segments_count; i++)
            {
                if(is_empty_segment[i])
                {
                    begin_offsets[i] = 0;
                    end_offsets[i]   = 0;
                }
            }

            common::device_ptr<key_type> d_keys_input(keys_input);
            common::device_ptr<key_type> d_keys_output(keys_input);

            common::device_ptr<offset_type> d_offsets_begin(begin_offsets);
            common::device_ptr<offset_type> d_offsets_end(end_offsets);

            size_t temporary_storage_bytes = 0;
            HIP_CHECK(rocprim::segmented_radix_sort_keys<config>(nullptr,
                                                                 temporary_storage_bytes,
                                                                 d_keys_input.get(),
                                                                 d_keys_output.get(),
                                                                 size,
                                                                 segments_count,
                                                                 d_offsets_begin.get(),
                                                                 d_offsets_end.get(),
                                                                 start_bit,
                                                                 end_bit));

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_keys_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys_input.get(),
                            d_keys_output.get(),
                            size,
                            segments_count,
                            d_offsets_begin.get(),
                            d_offsets_end.get(),
                            start_bit,
                            end_bit,
                            stream);
                    }
                    else
                    {
                        return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                          temporary_storage_bytes,
                                                                          d_keys_input.get(),
                                                                          d_keys_output.get(),
                                                                          size,
                                                                          segments_count,
                                                                          d_offsets_begin.get(),
                                                                          d_offsets_end.get(),
                                                                          start_bit,
                                                                          end_bit,
                                                                          stream);
                    }
                },
                stream,
                use_graphs);

            // Calculate expected results on host
            std::vector<key_type> expected(keys_input);
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(
                    expected.begin() + begin_offsets[i],
                    expected.begin() + end_offsets[i],
                    test_utils::key_comparator<key_type, descending, start_bit, end_bit>());
            }

            const auto keys_output = d_keys_output.load();

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, expected));
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

template<typename TestFixture>
inline void sort_pairs()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using value_type                  = typename TestFixture::params::value_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;

    using offset_type = unsigned int;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const bool debug_synchronous = false;

    std::random_device         rd;
    std::default_random_engine gen(rd());

    common::uniform_int_distribution<size_t> segment_length_dis(
        TestFixture::params::min_segment_length,
        TestFixture::params::max_segment_length);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<offset_type> offsets;
            unsigned int             segments_count = 0;
            size_t                   offset         = 0;
            while(offset < size)
            {
                const size_t segment_length = segment_length_dis(gen);
                offsets.push_back(offset);
                segments_count++;
                offset += segment_length;
            }
            offsets.push_back(size);

            std::vector<value_type> values_input(size);
            test_utils::iota(values_input.begin(), values_input.end(), 0);

            common::device_ptr<key_type> d_keys_input(keys_input);
            common::device_ptr<key_type> d_keys_output(size);

            common::device_ptr<value_type> d_values_input(values_input);
            common::device_ptr<value_type> d_values_output(size);

            common::device_ptr<offset_type> d_offsets(offsets);

            using key_value = std::pair<key_type, value_type>;

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_pairs_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys_input.get(),
                            d_keys_output.get(),
                            d_values_input.get(),
                            d_values_output.get(),
                            size,
                            segments_count,
                            d_offsets.get(),
                            d_offsets.get() + 1,
                            start_bit,
                            end_bit,
                            stream,
                            debug_synchronous);
                    }
                    else
                    {
                        return rocprim::segmented_radix_sort_pairs<config>(d_temporary_storage,
                                                                           temporary_storage_bytes,
                                                                           d_keys_input.get(),
                                                                           d_keys_output.get(),
                                                                           d_values_input.get(),
                                                                           d_values_output.get(),
                                                                           size,
                                                                           segments_count,
                                                                           d_offsets.get(),
                                                                           d_offsets.get() + 1,
                                                                           start_bit,
                                                                           end_bit,
                                                                           stream,
                                                                           debug_synchronous);
                    }
                },
                stream,
                use_graphs);

            // Calculate expected results on host
            std::vector<key_value> expected(size);
            for(size_t i = 0; i < size; i++)
            {
                expected[i] = key_value(keys_input[i], values_input[i]);
            }
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(expected.begin() + offsets[i],
                                 expected.begin() + offsets[i + 1],
                                 test_utils::key_value_comparator<key_type,
                                                                  value_type,
                                                                  descending,
                                                                  start_bit,
                                                                  end_bit>());
            }
            std::vector<key_type>   keys_expected(size);
            std::vector<value_type> values_expected(size);
            for(size_t i = 0; i < size; i++)
            {
                keys_expected[i]   = expected[i].first;
                values_expected[i] = expected[i].second;
            }

            const auto keys_output   = d_keys_output.load();
            const auto values_output = d_values_output.load();

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, keys_expected));
            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(values_output, values_expected));
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

template<typename TestFixture>
inline void sort_pairs_unspecified_ranges()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using value_type                  = typename TestFixture::params::value_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;

    using offset_type = unsigned int;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    std::random_device         rd;
    std::default_random_engine gen(rd());

    common::uniform_int_distribution<size_t> segment_length_dis(
        TestFixture::params::min_segment_length,
        TestFixture::params::max_segment_length);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<value_type> values_input(size);
            std::iota(values_input.begin(), values_input.end(), 0);

            std::vector<offset_type> begin_offsets;
            unsigned int             segments_count = 0;
            size_t                   offset         = 0;
            while(offset < size)
            {
                const size_t segment_length = segment_length_dis(gen);
                begin_offsets.push_back(offset);
                segments_count++;
                offset += segment_length;
            }
            begin_offsets.push_back(size);
            std::vector<offset_type> end_offsets(begin_offsets.cbegin() + 1, begin_offsets.cend());
            begin_offsets.pop_back();

            size_t empty_segments = segments_count / 16;

            std::vector<bool> is_empty_segment(segments_count, false);
            std::fill(is_empty_segment.begin(), is_empty_segment.begin() + empty_segments, true);
            std::shuffle(is_empty_segment.begin(), is_empty_segment.end(), gen);

            for(size_t i = 0; i < segments_count; i++)
            {
                if(is_empty_segment[i])
                {
                    begin_offsets[i] = 0;
                    end_offsets[i]   = 0;
                }
            }

            common::device_ptr<key_type> d_keys_input(keys_input);
            common::device_ptr<key_type> d_keys_output(keys_input);

            common::device_ptr<value_type> d_values_input(values_input);
            common::device_ptr<value_type> d_values_output(values_input);

            common::device_ptr<offset_type> d_offsets_begin(begin_offsets);
            common::device_ptr<offset_type> d_offsets_end(end_offsets);

            using key_value = std::pair<key_type, value_type>;

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_pairs_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys_input.get(),
                            d_keys_output.get(),
                            d_values_input.get(),
                            d_values_output.get(),
                            size,
                            segments_count,
                            d_offsets_begin.get(),
                            d_offsets_end.get(),
                            start_bit,
                            end_bit,
                            stream);
                    }
                    else
                    {
                        return rocprim::segmented_radix_sort_pairs<config>(d_temporary_storage,
                                                                           temporary_storage_bytes,
                                                                           d_keys_input.get(),
                                                                           d_keys_output.get(),
                                                                           d_values_input.get(),
                                                                           d_values_output.get(),
                                                                           size,
                                                                           segments_count,
                                                                           d_offsets_begin.get(),
                                                                           d_offsets_end.get(),
                                                                           start_bit,
                                                                           end_bit,
                                                                           stream);
                    }
                },
                stream,
                use_graphs);

            // Calculate expected results on host
            std::vector<key_value> expected(size);
            for(size_t i = 0; i < size; i++)
            {
                expected[i] = key_value(keys_input[i], values_input[i]);
            }
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(expected.begin() + begin_offsets[i],
                                 expected.begin() + end_offsets[i],
                                 test_utils::key_value_comparator<key_type,
                                                                  value_type,
                                                                  descending,
                                                                  start_bit,
                                                                  end_bit>());
            }

            const auto keys_output   = d_keys_output.load();
            const auto values_output = d_values_output.load();

            for(size_t i = 0; i < size; i++)
            {
                ASSERT_EQ(keys_output[i], expected[i].first);
                ASSERT_EQ(values_output[i], expected[i].second);
            }
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

template<typename TestFixture>
inline void sort_keys_double_buffer()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;

    using offset_type = unsigned int;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const bool debug_synchronous = false;

    std::random_device         rd;
    std::default_random_engine gen(rd());

    common::uniform_int_distribution<size_t> segment_length_dis(
        TestFixture::params::min_segment_length,
        TestFixture::params::max_segment_length);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<offset_type> offsets;
            unsigned int             segments_count = 0;
            size_t                   offset         = 0;
            while(offset < size)
            {
                const size_t segment_length = segment_length_dis(gen);
                offsets.push_back(offset);
                segments_count++;
                offset += segment_length;
            }
            offsets.push_back(size);

            common::device_ptr<key_type> d_keys_input(keys_input);
            common::device_ptr<key_type> d_keys_output(size);

            common::device_ptr<offset_type> d_offsets(offsets);

            rocprim::double_buffer<key_type> d_keys(d_keys_input.get(), d_keys_output.get());

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_keys_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys,
                            size,
                            segments_count,
                            d_offsets.get(),
                            d_offsets.get() + 1,
                            start_bit,
                            end_bit,
                            stream,
                            debug_synchronous);
                    }
                    else
                    {
                        return rocprim::segmented_radix_sort_keys<config>(d_temporary_storage,
                                                                          temporary_storage_bytes,
                                                                          d_keys,
                                                                          size,
                                                                          segments_count,
                                                                          d_offsets.get(),
                                                                          d_offsets.get() + 1,
                                                                          start_bit,
                                                                          end_bit,
                                                                          stream,
                                                                          debug_synchronous);
                    }
                },
                stream,
                use_graphs);

            // Calculate expected results on host
            std::vector<key_type> expected(keys_input);
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(
                    expected.begin() + offsets[i],
                    expected.begin() + offsets[i + 1],
                    test_utils::key_comparator<key_type, descending, start_bit, end_bit>());
            }

            std::vector<key_type> keys_output(size);
            HIP_CHECK(hipMemcpy(keys_output.data(),
                                d_keys.current(),
                                size * sizeof(key_type),
                                hipMemcpyDeviceToHost));

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, expected));
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

template<typename TestFixture>
inline void sort_pairs_double_buffer()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using key_type                    = typename TestFixture::params::key_type;
    using value_type                  = typename TestFixture::params::value_type;
    using config                      = typename TestFixture::params::config;
    constexpr bool         descending = TestFixture::params::descending;
    constexpr unsigned int start_bit  = TestFixture::params::start_bit;
    constexpr unsigned int end_bit    = TestFixture::params::end_bit;
    static constexpr bool  use_graphs = TestFixture::params::use_graph;

    using offset_type = unsigned int;

    hipStream_t stream = 0;
    if(use_graphs)
    {
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const bool debug_synchronous = false;

    std::random_device         rd;
    std::default_random_engine gen(rd());

    common::uniform_int_distribution<size_t> segment_length_dis(
        TestFixture::params::min_segment_length,
        TestFixture::params::max_segment_length);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            // Generate data
            std::vector<key_type> keys_input = test_utils::get_random_data_wrapped<key_type>(
                size,
                common::generate_limits<key_type>::min(),
                common::generate_limits<key_type>::max(),
                seed_value);

            std::vector<offset_type> offsets;
            unsigned int             segments_count = 0;
            size_t                   offset         = 0;
            while(offset < size)
            {
                const size_t segment_length = segment_length_dis(gen);
                offsets.push_back(offset);
                segments_count++;
                offset += segment_length;
            }
            offsets.push_back(size);

            std::vector<value_type> values_input(size);
            test_utils::iota(values_input.begin(), values_input.end(), 0);

            common::device_ptr<key_type> d_keys_input(keys_input);
            common::device_ptr<key_type> d_keys_output(size);

            common::device_ptr<value_type> d_values_input(values_input);
            common::device_ptr<value_type> d_values_output(size);

            common::device_ptr<offset_type> d_offsets(offsets);

            using key_value = std::pair<key_type, value_type>;

            rocprim::double_buffer<key_type>   d_keys(d_keys_input.get(), d_keys_output.get());
            rocprim::double_buffer<value_type> d_values(d_values_input.get(),
                                                        d_values_output.get());

            size_t temporary_storage_bytes = 0;
            HIP_CHECK(rocprim::segmented_radix_sort_pairs<config>(nullptr,
                                                                  temporary_storage_bytes,
                                                                  d_keys,
                                                                  d_values,
                                                                  size,
                                                                  segments_count,
                                                                  d_offsets.get(),
                                                                  d_offsets.get() + 1,
                                                                  start_bit,
                                                                  end_bit));

            test_utils::test_kernel_wrapper(
                [&](void* d_temporary_storage, auto& temporary_storage_bytes)
                {
                    if constexpr(descending)
                    {
                        return rocprim::segmented_radix_sort_pairs_desc<config>(
                            d_temporary_storage,
                            temporary_storage_bytes,
                            d_keys,
                            d_values,
                            size,
                            segments_count,
                            d_offsets.get(),
                            d_offsets.get() + 1,
                            start_bit,
                            end_bit,
                            stream,
                            debug_synchronous);
                    }
                    else
                    {
                        return rocprim::segmented_radix_sort_pairs<config>(d_temporary_storage,
                                                                           temporary_storage_bytes,
                                                                           d_keys,
                                                                           d_values,
                                                                           size,
                                                                           segments_count,
                                                                           d_offsets.get(),
                                                                           d_offsets.get() + 1,
                                                                           start_bit,
                                                                           end_bit,
                                                                           stream,
                                                                           debug_synchronous);
                    }
                },
                stream,
                use_graphs);

            // Calculate expected results on host
            std::vector<key_value> expected(size);
            for(size_t i = 0; i < size; i++)
            {
                expected[i] = key_value(keys_input[i], values_input[i]);
            }
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(expected.begin() + offsets[i],
                                 expected.begin() + offsets[i + 1],
                                 test_utils::key_value_comparator<key_type,
                                                                  value_type,
                                                                  descending,
                                                                  start_bit,
                                                                  end_bit>());
            }
            std::vector<key_type>   keys_expected(size);
            std::vector<value_type> values_expected(size);
            for(size_t i = 0; i < size; i++)
            {
                keys_expected[i]   = expected[i].first;
                values_expected[i] = expected[i].second;
            }

            std::vector<key_type> keys_output(size);
            HIP_CHECK(hipMemcpy(keys_output.data(),
                                d_keys.current(),
                                size * sizeof(key_type),
                                hipMemcpyDeviceToHost));

            std::vector<value_type> values_output(size);
            HIP_CHECK(hipMemcpy(values_output.data(),
                                d_values.current(),
                                size * sizeof(value_type),
                                hipMemcpyDeviceToHost));

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(keys_output, keys_expected));
            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(values_output, values_expected));
        }
    }

    if(use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

// Floating point keys that mix signaling and quiet NaNs must be ordered by their bits (with -0.0
// equal to +0.0). Short segments are sorted with a warp sort that uses the same comparator as the
// merge sort path of device_radix_sort, which used to compare signaling NaNs as quiet ones.
// See https://github.com/ROCm/rocm-libraries/issues/16364.
template<class Key, bool Descending>
inline void sort_pairs_mixed_nans_impl()
{
    using key_type    = Key;
    using value_type  = unsigned int;
    using offset_type = unsigned int;
    using bits_type   = typename rocprim::get_unsigned_bits_type<key_type>::unsigned_type;

    constexpr auto      bit_mask  = rocprim::traits::get<key_type>().float_bit_mask();
    constexpr bits_type exponent  = static_cast<bits_type>(bit_mask.exponent);
    constexpr bits_type mantissa  = static_cast<bits_type>(bit_mask.mantissa);
    constexpr bits_type quiet_bit = static_cast<bits_type>(mantissa ^ (mantissa >> 1));

    constexpr unsigned int start_bit = 0;
    constexpr unsigned int end_bit   = sizeof(key_type) * 8;

    hipStream_t stream = 0;

    SCOPED_TRACE(testing::Message() << "with descending = " << Descending);

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : {size_t{1000}, size_t{34567}, size_t{100000}})
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            engine_type                                       rng_engine(seed_value);
            std::uniform_int_distribution<unsigned long long> distribution;
            // Lengths 0 to 2000: short segments use the warp sort, longer ones the block sort
            std::uniform_int_distribution<size_t> segment_length_dis(0, 2000);

            // Random bit patterns; every fourth key is a NaN with a random sign and payload,
            // signaling or quiet depending on the (random) quiet bit.
            std::vector<key_type> keys_input(size);
            for(size_t i = 0; i < size; i++)
            {
                bits_type bits = static_cast<bits_type>(distribution(rng_engine));
                if(i % 4 == 0)
                {
                    bits |= exponent;
                    if((bits & mantissa & ~quiet_bit) == 0)
                    {
                        bits |= 1;
                    }
                }
                std::memcpy(&keys_input[i], &bits, sizeof(bits));
            }

            std::vector<value_type> values_input(size);
            std::iota(values_input.begin(), values_input.end(), 0);

            std::vector<offset_type> offsets;
            for(size_t offset = 0; offset < size; offset += segment_length_dis(rng_engine))
            {
                offsets.push_back(static_cast<offset_type>(offset));
            }
            offsets.push_back(static_cast<offset_type>(size));
            const unsigned int segments_count = static_cast<unsigned int>(offsets.size() - 1);

            using key_value = std::pair<key_type, value_type>;
            std::vector<key_value> expected(size);
            for(size_t i = 0; i < size; i++)
            {
                expected[i] = key_value(keys_input[i], values_input[i]);
            }
            for(size_t i = 0; i < segments_count; i++)
            {
                std::stable_sort(expected.begin() + offsets[i],
                                 expected.begin() + offsets[i + 1],
                                 test_utils::key_value_comparator<key_type,
                                                                  value_type,
                                                                  Descending,
                                                                  start_bit,
                                                                  end_bit>());
            }
            std::vector<key_type>   keys_expected(size);
            std::vector<value_type> values_expected(size);
            for(size_t i = 0; i < size; i++)
            {
                keys_expected[i]   = expected[i].first;
                values_expected[i] = expected[i].second;
            }

            common::device_ptr<key_type>    d_keys_input(keys_input);
            common::device_ptr<key_type>    d_keys_output(size);
            common::device_ptr<value_type>  d_values_input(values_input);
            common::device_ptr<value_type>  d_values_output(size);
            common::device_ptr<offset_type> d_offsets(offsets);

            const auto sort = [&](void* d_temporary_storage, size_t& temporary_storage_bytes)
            {
                if constexpr(Descending)
                {
                    return rocprim::segmented_radix_sort_pairs_desc(d_temporary_storage,
                                                                    temporary_storage_bytes,
                                                                    d_keys_input.get(),
                                                                    d_keys_output.get(),
                                                                    d_values_input.get(),
                                                                    d_values_output.get(),
                                                                    size,
                                                                    segments_count,
                                                                    d_offsets.get(),
                                                                    d_offsets.get() + 1,
                                                                    start_bit,
                                                                    end_bit,
                                                                    stream);
                }
                return rocprim::segmented_radix_sort_pairs(d_temporary_storage,
                                                           temporary_storage_bytes,
                                                           d_keys_input.get(),
                                                           d_keys_output.get(),
                                                           d_values_input.get(),
                                                           d_values_output.get(),
                                                           size,
                                                           segments_count,
                                                           d_offsets.get(),
                                                           d_offsets.get() + 1,
                                                           start_bit,
                                                           end_bit,
                                                           stream);
            };

            size_t temporary_storage_bytes = 0;
            HIP_CHECK(sort(nullptr, temporary_storage_bytes));
            ASSERT_GT(temporary_storage_bytes, 0);
            common::device_ptr<void> d_temporary_storage(temporary_storage_bytes);
            HIP_CHECK(sort(d_temporary_storage.get(), temporary_storage_bytes));

            const auto keys_output   = d_keys_output.load();
            const auto values_output = d_values_output.load();

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_bit_eq(keys_output, keys_expected));
            ASSERT_NO_FATAL_FAILURE(test_utils::assert_bit_eq(values_output, values_expected));
        }
    }
}

template<class Key>
inline void sort_pairs_mixed_nans()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    ASSERT_NO_FATAL_FAILURE((sort_pairs_mixed_nans_impl<Key, false>()));
    ASSERT_NO_FATAL_FAILURE((sort_pairs_mixed_nans_impl<Key, true>()));
}

#endif // TEST_DEVICE_SEGMENTED_RADIX_SORT_HPP_
