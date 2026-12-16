// MIT License
//
// Copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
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

// required test headers
#include "test_utils.hpp"
#include "test_utils_assertions.hpp"
#include "test_utils_data_generation.hpp"
#include "test_utils_hipgraphs.hpp"
#include "test_utils_types.hpp"

// required common headers
#include "../../common/utils_device_ptr.hpp"

// required rocprim headers
#include <rocprim/device/config_types.hpp>
#include <rocprim/device/detail/device_config_helper.hpp>
#include <rocprim/device/device_binary_search.hpp>
#include <rocprim/functional.hpp>
#include <rocprim/iterator/transform_output_iterator.hpp>
#include <rocprim/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <stdint.h>
#include <type_traits>
#include <vector>

template<class Haystack,
         class Needle,
         class Output          = size_t,
         class CompareFunction = rocprim::less<>,
         class Config          = rocprim::default_config,
         bool  UseGraphs       = false>
struct params
{
    using haystack_type = Haystack;
    using needle_type = Needle;
    using output_type = Output;
    using compare_op_type = CompareFunction;
    using config          = Config;
    static constexpr bool use_graphs = UseGraphs;
};

template<class Params>
class RocprimDeviceBinarySearch : public ::testing::Test {
public:
    using params = Params;
};

using custom_int2    = common::custom_type<int, int, true>;
using custom_double2 = common::custom_type<double, double, true>;

struct use_custom_config
{};

using Params = ::testing::Types<
    params<int, int>,
    params<unsigned long long, unsigned long long, size_t, rocprim::greater<unsigned long long>>,
    params<float, double, unsigned int, rocprim::greater<double>>,
    params<double, int>,
    params<int8_t, int8_t>,
    params<uint8_t, uint8_t>,
    params<rocprim::half, rocprim::half, size_t, rocprim::less<rocprim::half>>,
    params<rocprim::bfloat16,
           rocprim::bfloat16,
           size_t,
           rocprim::less<rocprim::bfloat16>,
           use_custom_config>,
    params<custom_int2, custom_int2>,
    params<custom_double2, custom_double2, unsigned int, rocprim::greater<custom_double2>>,
    params<int, int, size_t, rocprim::less<>, rocprim::default_config, true>>;

struct RocprimDeviceBinarySearchNameGenerator
{
    // A unique token per distinct config
    template<class Config>
    static std::string config_tag()
    {
        if constexpr(std::is_same_v<Config, ::rocprim::default_config>) return "";
        else if constexpr(std::is_same_v<Config, use_custom_config>) return "_CfgCustom";
        else
            static_assert(dependent_false<Config>::value,
                          "config_tag: add a unique token for this config");
    }

    template<class Params>
    static std::string GetName(int /*index*/)
    {
        std::string n = type_tag<typename Params::haystack_type>() + "_"
                        + type_tag<typename Params::needle_type>();
        n += config_tag<typename Params::config>();
        if constexpr(Params::use_graphs)
            n += "_Graphs";
        return n;
    }
};

TYPED_TEST_SUITE(RocprimDeviceBinarySearch, Params, RocprimDeviceBinarySearchNameGenerator);

TYPED_TEST(RocprimDeviceBinarySearch, LowerBound)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using haystack_type = typename TestFixture::params::haystack_type;
    using needle_type = typename TestFixture::params::needle_type;
    using output_type = typename TestFixture::params::output_type;
    using compare_op_type = typename TestFixture::params::compare_op_type;
    using config          = std::conditional_t<
        std::is_same<typename TestFixture::params::config, use_custom_config>::value,
        rocprim::lower_bound_config<64, 2>,
        typename TestFixture::params::config>;

    hipStream_t stream = 0;
    if (TestFixture::params::use_graphs)
    {
        // Default stream does not support hipGraph stream capture, so create one
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const bool debug_synchronous = false;

    compare_op_type compare_op;

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value = seed_index < random_seeds_count  ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            const size_t haystack_size = size;
            const size_t needles_size = (size_t)std::sqrt(size); // cast promises no data loss, silences warning
            const size_t d = haystack_size / 100;

            // Generate data
            std::vector<haystack_type> haystack
                = test_utils::get_random_data_wrapped<haystack_type>(haystack_size,
                                                                     0,
                                                                     haystack_size + 2 * d,
                                                                     seed_value);
            std::sort(haystack.begin(), haystack.end(), compare_op);

            // Use a narrower range for needles for checking out-of-haystack cases
            std::vector<needle_type> needles
                = test_utils::get_random_data_wrapped<needle_type>(needles_size,
                                                                   d,
                                                                   haystack_size + d,
                                                                   seed_value);

            common::device_ptr<haystack_type> d_haystack(haystack);
            common::device_ptr<needle_type>   d_needles(needles);
            common::device_ptr<output_type>   d_output(needles_size);

            // Calculate expected results on host
            std::vector<output_type> expected(needles_size);
            for(size_t i = 0; i < needles_size; i++)
            {
                expected[i] =
                    std::lower_bound(haystack.begin(), haystack.end(), needles[i], compare_op) -
                    haystack.begin();
            }

            size_t temporary_storage_bytes;
            HIP_CHECK(rocprim::lower_bound<config>(nullptr,
                                                   temporary_storage_bytes,
                                                   d_haystack.get(),
                                                   d_needles.get(),
                                                   d_output.get(),
                                                   haystack_size,
                                                   needles_size,
                                                   compare_op,
                                                   stream,
                                                   debug_synchronous));

            ASSERT_GT(temporary_storage_bytes, 0);

            common::device_ptr<void> d_temporary_storage(temporary_storage_bytes);

            test_utils::GraphHelper gHelper;
            if(TestFixture::params::use_graphs)
            {
                gHelper.startStreamCapture(stream);
            }

            HIP_CHECK(rocprim::lower_bound<config>(d_temporary_storage.get(),
                                                   temporary_storage_bytes,
                                                   d_haystack.get(),
                                                   d_needles.get(),
                                                   d_output.get(),
                                                   haystack_size,
                                                   needles_size,
                                                   compare_op,
                                                   stream,
                                                   debug_synchronous));

            if(TestFixture::params::use_graphs)
            {
                gHelper.createAndLaunchGraph(stream);
            }

            const auto output = d_output.load();

            if(TestFixture::params::use_graphs)
            {
                gHelper.cleanupGraphHelper();
            }

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(output, expected));
        }
    }

    if (TestFixture::params::use_graphs)
        HIP_CHECK(hipStreamDestroy(stream));
}

TYPED_TEST(RocprimDeviceBinarySearch, UpperBound)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using haystack_type = typename TestFixture::params::haystack_type;
    using needle_type = typename TestFixture::params::needle_type;
    using output_type = typename TestFixture::params::output_type;
    using compare_op_type = typename TestFixture::params::compare_op_type;
    using config          = std::conditional_t<
        std::is_same<typename TestFixture::params::config, use_custom_config>::value,
        rocprim::upper_bound_config<64, 2>,
        typename TestFixture::params::config>;

    hipStream_t stream = 0;
    if (TestFixture::params::use_graphs)
    {
        // Default stream does not support hipGraph stream capture, so create one
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const bool debug_synchronous = false;

    compare_op_type compare_op;

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        seed_type seed_value = seed_index < random_seeds_count  ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);
            const size_t haystack_size = size;
            const size_t needles_size = (size_t)std::sqrt(size); // cast promises no data loss, silences warning
            const size_t d = haystack_size / 100;

            // Generate data
            std::vector<haystack_type> haystack
                = test_utils::get_random_data_wrapped<haystack_type>(haystack_size,
                                                                     0,
                                                                     haystack_size + 2 * d,
                                                                     seed_value);
            std::sort(haystack.begin(), haystack.end(), compare_op);

            // Use a narrower range for needles for checking out-of-haystack cases
            std::vector<needle_type> needles
                = test_utils::get_random_data_wrapped<needle_type>(needles_size,
                                                                   d,
                                                                   haystack_size + d,
                                                                   seed_value);

            common::device_ptr<haystack_type> d_haystack(haystack);
            common::device_ptr<needle_type>   d_needles(needles);
            common::device_ptr<output_type>   d_output(needles_size);

            // Calculate expected results on host
            std::vector<output_type> expected(needles_size);
            for(size_t i = 0; i < needles_size; i++)
            {
                expected[i] =
                    std::upper_bound(haystack.begin(), haystack.end(), needles[i], compare_op) -
                    haystack.begin();
            }

            size_t temporary_storage_bytes;
            HIP_CHECK(rocprim::upper_bound<config>(nullptr,
                                                   temporary_storage_bytes,
                                                   d_haystack.get(),
                                                   d_needles.get(),
                                                   d_output.get(),
                                                   haystack_size,
                                                   needles_size,
                                                   compare_op,
                                                   stream,
                                                   debug_synchronous));

            ASSERT_GT(temporary_storage_bytes, 0);

            common::device_ptr<void> d_temporary_storage(temporary_storage_bytes);

            test_utils::GraphHelper gHelper;
            if(TestFixture::params::use_graphs)
            {
                gHelper.startStreamCapture(stream);
            }

            HIP_CHECK(rocprim::upper_bound<config>(d_temporary_storage.get(),
                                                   temporary_storage_bytes,
                                                   d_haystack.get(),
                                                   d_needles.get(),
                                                   d_output.get(),
                                                   haystack_size,
                                                   needles_size,
                                                   compare_op,
                                                   stream,
                                                   debug_synchronous));

            if(TestFixture::params::use_graphs)
            {
                gHelper.createAndLaunchGraph(stream);
            }

            const auto output = d_output.load();

            if(TestFixture::params::use_graphs)
            {
                gHelper.cleanupGraphHelper();
            }

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(output, expected));
        }
    }

    if(TestFixture::params::use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

TYPED_TEST(RocprimDeviceBinarySearch, BinarySearch)
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using haystack_type = typename TestFixture::params::haystack_type;
    using needle_type = typename TestFixture::params::needle_type;
    using output_type = typename TestFixture::params::output_type;
    using compare_op_type = typename TestFixture::params::compare_op_type;
    using config          = std::conditional_t<
        std::is_same<typename TestFixture::params::config, use_custom_config>::value,
        rocprim::binary_search_config<64, 2>,
        typename TestFixture::params::config>;

    hipStream_t stream = 0;
    if (TestFixture::params::use_graphs)
    {
        // Default stream does not support hipGraph stream capture, so create one
        HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    }

    const bool debug_synchronous = false;

    compare_op_type compare_op;

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        unsigned int seed_value = seed_index < random_seeds_count  ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            const size_t haystack_size = size;
            const size_t needles_size = (size_t)std::sqrt(size); // cast promises no data loss, silences warning
            const size_t d = haystack_size / 100;

            // Generate data
            std::vector<haystack_type> haystack
                = test_utils::get_random_data_wrapped<haystack_type>(haystack_size,
                                                                     0,
                                                                     haystack_size + 2 * d,
                                                                     seed_value);
            std::sort(haystack.begin(), haystack.end(), compare_op);

            // Use a narrower range for needles for checking out-of-haystack cases
            std::vector<needle_type> needles
                = test_utils::get_random_data_wrapped<needle_type>(needles_size,
                                                                   d,
                                                                   haystack_size + d,
                                                                   seed_value);

            common::device_ptr<haystack_type> d_haystack(haystack);
            common::device_ptr<needle_type>   d_needles(needles);
            common::device_ptr<output_type>   d_output(needles_size);

            // Calculate expected results on host
            std::vector<output_type> expected(needles_size);
            for(size_t i = 0; i < needles_size; i++)
            {
                expected[i] = std::binary_search(haystack.begin(), haystack.end(), needles[i], compare_op);
            }

            size_t temporary_storage_bytes;
            HIP_CHECK(rocprim::binary_search<config>(nullptr,
                                                     temporary_storage_bytes,
                                                     d_haystack.get(),
                                                     d_needles.get(),
                                                     d_output.get(),
                                                     haystack_size,
                                                     needles_size,
                                                     compare_op,
                                                     stream,
                                                     debug_synchronous));

            ASSERT_GT(temporary_storage_bytes, 0);

            common::device_ptr<void> d_temporary_storage(temporary_storage_bytes);

            test_utils::GraphHelper gHelper;
            if(TestFixture::params::use_graphs)
            {
                gHelper.startStreamCapture(stream);
            }

            HIP_CHECK(rocprim::binary_search<config>(d_temporary_storage.get(),
                                                     temporary_storage_bytes,
                                                     d_haystack.get(),
                                                     d_needles.get(),
                                                     d_output.get(),
                                                     haystack_size,
                                                     needles_size,
                                                     compare_op,
                                                     stream,
                                                     debug_synchronous));

            if(TestFixture::params::use_graphs)
            {
                gHelper.createAndLaunchGraph(stream);
            }

            const auto output = d_output.load();

            if(TestFixture::params::use_graphs)
            {
                gHelper.cleanupGraphHelper();
            }

            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(output, expected));
        }
    }

    if(TestFixture::params::use_graphs)
    {
        HIP_CHECK(hipStreamDestroy(stream));
    }
}

// Output iterators such as transform_output_iterator are write-only and have a void value_type.
// The binary search algorithms must still compile and write the correct results through them.
struct plus_one_op
{
    ROCPRIM_HOST_DEVICE
    size_t operator()(size_t x) const
    {
        return x + 1;
    }
};

enum class binary_search_kind
{
    lower_bound,
    upper_bound,
    binary_search
};

template<binary_search_kind Kind>
void test_void_value_type_output_iterator()
{
    int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    using T = int;

    for(size_t seed_index = 0; seed_index < number_of_runs; seed_index++)
    {
        seed_type seed_value
            = seed_index < random_seeds_count ? rand() : seeds[seed_index - random_seeds_count];
        SCOPED_TRACE(testing::Message() << "with seed = " << seed_value);

        for(size_t size : test_utils::get_sizes(seed_value))
        {
            SCOPED_TRACE(testing::Message() << "with size = " << size);

            const size_t haystack_size = size;
            const size_t needles_size  = (size_t)std::sqrt(size);
            const size_t d             = haystack_size / 100;

            std::vector<T> haystack = test_utils::get_random_data_wrapped<T>(haystack_size,
                                                                             0,
                                                                             haystack_size + 2 * d,
                                                                             seed_value);
            std::sort(haystack.begin(), haystack.end());
            std::vector<T> needles = test_utils::get_random_data_wrapped<T>(needles_size,
                                                                            d,
                                                                            haystack_size + d,
                                                                            seed_value);

            common::device_ptr<T>      d_haystack(haystack);
            common::device_ptr<T>      d_needles(needles);
            common::device_ptr<size_t> d_output(needles_size);

            std::vector<size_t> expected(needles_size);
            for(size_t i = 0; i < needles_size; i++)
            {
                size_t result;
                switch(Kind)
                {
                    case binary_search_kind::lower_bound:
                        result = std::lower_bound(haystack.begin(), haystack.end(), needles[i])
                                 - haystack.begin();
                        break;
                    case binary_search_kind::upper_bound:
                        result = std::upper_bound(haystack.begin(), haystack.end(), needles[i])
                                 - haystack.begin();
                        break;
                    case binary_search_kind::binary_search:
                        result = std::binary_search(haystack.begin(), haystack.end(), needles[i]);
                        break;
                }
                expected[i] = plus_one_op{}(result);
            }

            auto output = rocprim::make_transform_output_iterator(d_output.get(), plus_one_op{});
            static_assert(
                std::is_void<std::iterator_traits<decltype(output)>::value_type>::value,
                "test requires an output iterator with a void value_type");

            auto search = [&](void* temporary_storage, size_t& temporary_storage_bytes)
            {
                switch(Kind)
                {
                    case binary_search_kind::lower_bound:
                        return rocprim::lower_bound(temporary_storage,
                                                    temporary_storage_bytes,
                                                    d_haystack.get(),
                                                    d_needles.get(),
                                                    output,
                                                    haystack_size,
                                                    needles_size);
                    case binary_search_kind::upper_bound:
                        return rocprim::upper_bound(temporary_storage,
                                                    temporary_storage_bytes,
                                                    d_haystack.get(),
                                                    d_needles.get(),
                                                    output,
                                                    haystack_size,
                                                    needles_size);
                    case binary_search_kind::binary_search:
                    default:
                        return rocprim::binary_search(temporary_storage,
                                                      temporary_storage_bytes,
                                                      d_haystack.get(),
                                                      d_needles.get(),
                                                      output,
                                                      haystack_size,
                                                      needles_size);
                }
            };

            size_t temporary_storage_bytes;
            HIP_CHECK(search(nullptr, temporary_storage_bytes));
            ASSERT_GT(temporary_storage_bytes, 0);

            common::device_ptr<void> d_temporary_storage(temporary_storage_bytes);
            HIP_CHECK(search(d_temporary_storage.get(), temporary_storage_bytes));

            const auto result = d_output.load();
            ASSERT_NO_FATAL_FAILURE(test_utils::assert_eq(result, expected));
        }
    }
}

TEST(RocprimDeviceBinarySearchVoidOutput, LowerBound)
{
    test_void_value_type_output_iterator<binary_search_kind::lower_bound>();
}

TEST(RocprimDeviceBinarySearchVoidOutput, UpperBound)
{
    test_void_value_type_output_iterator<binary_search_kind::upper_bound>();
}

TEST(RocprimDeviceBinarySearchVoidOutput, BinarySearch)
{
    test_void_value_type_output_iterator<binary_search_kind::binary_search>();
}
