/*
 *  Copyright 2008-2013 NVIDIA Corporation
 *  Modifications Copyright© 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 */

#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/retag.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/mismatch.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <cstdint>
#include <new>

#include "test_param_fixtures.hpp"
#include "test_real_assertions.hpp"
#include "test_utils.hpp"

template <class Key, class Item, class CompareFunction = _THRUST_STD::less<Key>>
struct ParamsSort
{
  using key_type         = Key;
  using value_type       = Item;
  using compare_function = CompareFunction;
};

template <class ParamsSort>
class SortTests : public ::testing::Test
{
public:
  using key_type         = typename ParamsSort::key_type;
  using value_type       = typename ParamsSort::value_type;
  using compare_function = typename ParamsSort::compare_function;
};

using SortTestsParams =
  ::testing::Types<ParamsSort<unsigned short, int, _THRUST_STD::less<unsigned short>>,
                   ParamsSort<unsigned short, int, _THRUST_STD::greater<unsigned short>>,
                   ParamsSort<unsigned short, int, custom_compare_less<unsigned short>>,
                   ParamsSort<unsigned short, double>,
                   ParamsSort<int, long long>>;

TYPED_TEST_SUITE(SortTests, SortTestsParams);

TESTS_DEFINE(SortVector, FullTestsParams);
TESTS_DEFINE(SortVectorPrimitives, NumericalTestsParams);

TYPED_TEST(SortTests, Sort)
{
  using key_type         = typename TestFixture::key_type;
  using compare_function = typename TestFixture::compare_function;

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  for (auto size : get_sizes())
  {
    SCOPED_TRACE(testing::Message() << "with size = " << size);

    thrust::host_vector<key_type> h_keys;
    if (std::is_floating_point<key_type>::value)
    {
      for (auto seed : get_seeds())
      {
        SCOPED_TRACE(testing::Message() << "with seed= " << seed);

        h_keys = get_random_data<key_type>(size, (key_type) -1000, (key_type) + 1000, seed);
      }
    }
    else
    {
      for (auto seed : get_seeds())
      {
        SCOPED_TRACE(testing::Message() << "with seed= " << seed);

        h_keys = get_random_data<key_type>(
          size, get_default_limits<key_type>::min(), get_default_limits<key_type>::max(), seed);
      }
    }

    // Calculate expected results on host
    thrust::host_vector<key_type> expected(h_keys);
    thrust::sort(expected.begin(), expected.end(), compare_function());

    thrust::device_vector<key_type> d_keys(h_keys);
    thrust::sort(d_keys.begin(), d_keys.end(), compare_function());

    h_keys = d_keys;
    for (size_t i = 0; i < size; i++)
    {
      ASSERT_EQ(h_keys[i], expected[i]) << "where index = " << i;
    }
  }
}

TYPED_TEST(SortTests, SortByKey)
{
  using key_type         = typename TestFixture::key_type;
  using value_type       = typename TestFixture::value_type;
  using compare_function = typename TestFixture::compare_function;

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  for (auto size : get_sizes())
  {
    SCOPED_TRACE(testing::Message() << "with size = " << size);

    // Check if non-stable sort can be used (no equal keys with different values)
    if (size > static_cast<size_t>(std::numeric_limits<key_type>::max()))
    {
      continue;
    }

    thrust::host_vector<key_type> h_keys(size);
    std::iota(h_keys.begin(), h_keys.end(), 0);
    std::shuffle(h_keys.begin(), h_keys.end(), std::default_random_engine(std::random_device{}()));

    thrust::host_vector<value_type> h_values(size);
    std::iota(h_values.begin(), h_values.end(), 0);

    // Calculate expected results on host
    thrust::host_vector<key_type> expected_keys(h_keys);
    thrust::host_vector<value_type> expected_values(h_values);
    thrust::sort_by_key(expected_keys.begin(), expected_keys.end(), expected_values.begin(), compare_function());

    thrust::device_vector<key_type> d_keys(h_keys);
    thrust::device_vector<value_type> d_values(h_values);
    thrust::sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin(), compare_function());

    h_keys   = d_keys;
    h_values = d_values;
    for (size_t i = 0; i < size; i++)
    {
      ASSERT_EQ(h_keys[i], expected_keys[i]) << "where index = " << i;
      ASSERT_EQ(h_values[i], expected_values[i]) << "where index = " << i;
    }
  }
}

TYPED_TEST(SortTests, StableSort)
{
  using key_type         = typename TestFixture::key_type;
  using compare_function = typename TestFixture::compare_function;

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  for (auto size : get_sizes())
  {
    SCOPED_TRACE(testing::Message() << "with size = " << size);

    thrust::host_vector<key_type> h_keys;
    if (std::is_floating_point<key_type>::value)
    {
      for (auto seed : get_seeds())
      {
        SCOPED_TRACE(testing::Message() << "with seed= " << seed);

        h_keys = get_random_data<key_type>(size, (key_type) -1000, (key_type) + 1000, seed);
      }
    }
    else
    {
      for (auto seed : get_seeds())
      {
        SCOPED_TRACE(testing::Message() << "with seed= " << seed);

        h_keys = get_random_data<key_type>(
          size, get_default_limits<key_type>::min(), get_default_limits<key_type>::max(), seed);
      }
    }

    // Calculate expected results on host
    thrust::host_vector<key_type> expected(h_keys);
    thrust::stable_sort(expected.begin(), expected.end(), compare_function());

    thrust::device_vector<key_type> d_keys(h_keys);
    thrust::stable_sort(d_keys.begin(), d_keys.end(), compare_function());

    h_keys = d_keys;
    for (size_t i = 0; i < size; i++)
    {
      ASSERT_EQ(h_keys[i], expected[i]) << "where index = " << i;
    }
  }
}

TYPED_TEST(SortTests, StableSortByKey)
{
  using key_type         = typename TestFixture::key_type;
  using value_type       = typename TestFixture::value_type;
  using compare_function = typename TestFixture::compare_function;

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  for (auto size : get_sizes())
  {
    SCOPED_TRACE(testing::Message() << "with size = " << size);

    thrust::host_vector<key_type> h_keys;
    if (std::is_floating_point<key_type>::value)
    {
      for (auto seed : get_seeds())
      {
        SCOPED_TRACE(testing::Message() << "with seed= " << seed);

        h_keys = get_random_data<key_type>(size, (key_type) -1000, (key_type) + 1000, seed);
      }
    }
    else
    {
      for (auto seed : get_seeds())
      {
        SCOPED_TRACE(testing::Message() << "with seed= " << seed);

        h_keys = get_random_data<key_type>(
          size, get_default_limits<key_type>::min(), get_default_limits<key_type>::max(), seed);
      }
    }

    thrust::host_vector<value_type> h_values(size);
    std::iota(h_values.begin(), h_values.end(), 0);

    // Calculate expected results on host
    thrust::host_vector<key_type> expected_keys(h_keys);
    thrust::host_vector<value_type> expected_values(h_values);
    thrust::stable_sort_by_key(expected_keys.begin(), expected_keys.end(), expected_values.begin(), compare_function());

    thrust::device_vector<key_type> d_keys(h_keys);
    thrust::device_vector<value_type> d_values(h_values);
    thrust::stable_sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin(), compare_function());

    h_keys   = d_keys;
    h_values = d_values;
    for (size_t i = 0; i < size; i++)
    {
      ASSERT_EQ(h_keys[i], expected_keys[i]) << "where index = " << i;
      ASSERT_EQ(h_values[i], expected_values[i]) << "where index = " << i;
    }
  }
}

template <typename RandomAccessIterator>
void sort(my_system& system, RandomAccessIterator, RandomAccessIterator)
{
  system.validate_dispatch();
}

TEST(SortTests, TestSortDispatchExplicit)
{
  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  thrust::device_vector<int> vec(1);

  my_system sys(0);
  thrust::sort(sys, vec.begin(), vec.begin());

  ASSERT_EQ(true, sys.is_valid());
}

template <typename RandomAccessIterator>
void sort(my_tag, RandomAccessIterator first, RandomAccessIterator)
{
  *first = 13;
}

TEST(SortTests, TestSortDispatchImplicit)
{
  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  thrust::device_vector<int> vec(1);

  thrust::sort(thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()));

  ASSERT_EQ(13, vec.front());
}

template <class Vector>
void InitializeSimpleKeySortTest(Vector& unsorted_keys, Vector& sorted_keys)
{
  unsorted_keys.resize(7);
  unsorted_keys = {1, 3, 6, 5, 2, 0, 4};

  sorted_keys.resize(7);
  sorted_keys = {0, 1, 2, 3, 4, 5, 6};
}

TYPED_TEST(SortVector, TestSortSimple)
{
  using Vector = typename TestFixture::input_type;

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  Vector unsorted_keys;
  Vector sorted_keys;

  InitializeSimpleKeySortTest(unsorted_keys, sorted_keys);

  thrust::sort(unsorted_keys.begin(), unsorted_keys.end());

  ASSERT_EQ(unsorted_keys, sorted_keys);
}

TYPED_TEST(SortVectorPrimitives, TestSortAscendingKey)
{
  using T = typename TestFixture::input_type;

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  for (auto size : get_sizes())
  {
    SCOPED_TRACE(testing::Message() << "with size= " << size);

    for (auto seed : get_seeds())
    {
      SCOPED_TRACE(testing::Message() << "with seed= " << seed);

      thrust::host_vector<T> h_data =
        get_random_data<T>(size, get_default_limits<T>::min(), get_default_limits<T>::max(), seed);
      thrust::device_vector<T> d_data = h_data;

      thrust::sort(h_data.begin(), h_data.end(), _THRUST_STD::less<T>());
      thrust::sort(d_data.begin(), d_data.end(), _THRUST_STD::less<T>());

      ASSERT_EQ(h_data, d_data);
    }
  }
}

TEST(SortTests, TestSortDescendingKey)
{
  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  const size_t n = 10027;

  for (auto seed : get_seeds())
  {
    SCOPED_TRACE(testing::Message() << "with seed= " << seed);

    thrust::host_vector<int> h_data =
      get_random_data<int>(n, get_default_limits<int>::min(), get_default_limits<int>::max(), seed);
    thrust::device_vector<int> d_data = h_data;

    thrust::sort(h_data.begin(), h_data.end(), _THRUST_STD::greater<int>());
    thrust::sort(d_data.begin(), d_data.end(), _THRUST_STD::greater<int>());

    ASSERT_EQ(h_data, d_data);
  }
}

TEST(SortTests, TestSortBool)
{
  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  const size_t n = 10027;

  for (auto seed : get_seeds())
  {
    SCOPED_TRACE(testing::Message() << "with seed= " << seed);

    thrust::host_vector<bool> h_data =
      get_random_data<bool>(n, get_default_limits<bool>::min(), get_default_limits<bool>::max(), seed);
    thrust::device_vector<bool> d_data = h_data;

    thrust::sort(h_data.begin(), h_data.end());
    thrust::sort(d_data.begin(), d_data.end());

    ASSERT_EQ(h_data, d_data);
  }
}

TEST(SortTests, TestSortBoolDescending)
{
  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  const size_t n = 10027;

  for (auto seed : get_seeds())
  {
    SCOPED_TRACE(testing::Message() << "with seed= " << seed);

    thrust::host_vector<bool> h_data =
      get_random_data<bool>(n, get_default_limits<bool>::min(), get_default_limits<bool>::max(), seed);
    thrust::device_vector<bool> d_data = h_data;

    thrust::sort(h_data.begin(), h_data.end(), _THRUST_STD::greater<bool>());
    thrust::sort(d_data.begin(), d_data.end(), _THRUST_STD::greater<bool>());

    ASSERT_EQ(h_data, d_data);
  }
}

// See also: https://github.com/NVIDIA/cccl/issues/4919
TEST(SortTests, TestSortTrivial)
{
  thrust::host_vector<int> h_data = {1, 0, -1, -2, -3};
  thrust::host_vector<int> ref    = {-3, -2, -1, 0, 1};

  thrust::sort(h_data.begin(), h_data.end());
  ASSERT_EQ(h_data, ref);
}

#ifndef _WIN32
// TODO: refactor this test into a different set of tests
__global__ THRUST_HIP_LAUNCH_BOUNDS_DEFAULT void SortKernel(int const N, int* array)
{
  if (threadIdx.x == 0)
  {
    thrust::device_ptr<int> begin(array);
    thrust::device_ptr<int> end(array + N);
    thrust::sort(thrust::hip::par, begin, end);
  }
}

TEST(SortTests, TestSortDevice)
{
  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  for (auto size : get_sizes())
  {
    SCOPED_TRACE(testing::Message() << "with size= " << size);

    for (auto seed : get_seeds())
    {
      SCOPED_TRACE(testing::Message() << "with seed= " << seed);

      thrust::host_vector<int> h_data = get_random_data<int>(size, 0, size, seed);

      thrust::device_vector<int> d_data = h_data;

      thrust::sort(h_data.begin(), h_data.end());
      hipLaunchKernelGGL(SortKernel, dim3(1, 1, 1), dim3(128, 1, 1), 0, 0, size, thrust::raw_pointer_cast(&d_data[0]));
      HIP_CHECK(hipGetLastError());

      ASSERT_EQ(h_data, d_data);
    }
  }
}
#endif

#ifndef THRUST_FORCE_32_BIT_OFFSET_TYPE

// Large input tests: the element count is larger than 2^32, so any narrowing of
// the count to a 32-bit type would cause only (n mod 2^32) elements to be sorted.
// See ROCM-36346.
namespace
{
constexpr std::size_t large_sort_size = (std::size_t{1} << 32) + 104;

// Generates the input keys: key[i] = i mod 256.
struct mod_256_op
{
  THRUST_HOST_DEVICE std::uint8_t operator()(std::size_t i) const
  {
    return static_cast<std::uint8_t>(i & 0xFF);
  }
};

// Generates the input values from the keys, so that key/value pairing can be checked after sorting.
struct complement_op
{
  THRUST_HOST_DEVICE std::uint8_t operator()(std::uint8_t key) const
  {
    return static_cast<std::uint8_t>(0xFF - key);
  }
};

// Computes the key at position j of the sorted output, for input keys generated by mod_256_op.
struct sorted_mod_256_op
{
  std::size_t n;
  bool descending;

  THRUST_HOST_DEVICE std::uint8_t operator()(std::size_t j) const
  {
    if (descending)
    {
      j = n - 1 - j;
    }
    // The first r key values appear (q + 1) times, the remaining ones appear q times.
    const std::size_t q        = n / 256;
    const std::size_t r        = n % 256;
    const std::size_t boundary = r * (q + 1);
    return static_cast<std::uint8_t>(j < boundary ? j / (q + 1) : r + (j - boundary) / q);
  }
};

// Sorts large_sort_size uint8 keys (optionally with uint8 values) and checks that every element of the
// output is correct.
template <bool SortByKey, bool Stable, class CompareOp>
void TestSortLargeInput(CompareOp compare_op, bool descending)
{
#  ifdef ADDRESS_SANITIZER_BUILD
  GTEST_SKIP() << "Skipping large size test for address sanitizer build.";
#  endif

  SCOPED_TRACE(testing::Message() << "with device_id= " << test::set_device_from_ctest());

  using key_type   = std::uint8_t;
  using value_type = std::uint8_t;

  const std::size_t n = large_sort_size;
  SCOPED_TRACE(testing::Message() << "with size= " << n);

  // Input arrays, plus approximately the same amount again for the sort's temporary storage.
  const std::size_t num_arrays     = SortByKey ? 2 : 1;
  const std::size_t required_bytes = 2 * num_arrays * n * sizeof(key_type) + (std::size_t{256} << 20);
  if (!test::device_has_free_bytes(required_bytes))
  {
    GTEST_SKIP() << "Not enough free device memory for large size test (requires ~" << (required_bytes >> 20)
                 << " MiB).";
  }

  try
  {
    const auto keys_in = thrust::make_transform_iterator(thrust::make_counting_iterator<std::size_t>(0), mod_256_op{});
    thrust::device_vector<key_type> d_keys(keys_in, keys_in + n);
    thrust::device_vector<value_type> d_values;

    if (SortByKey)
    {
      d_values.resize(n);
      thrust::transform(d_keys.begin(), d_keys.end(), d_values.begin(), complement_op{});
      if (Stable)
      {
        thrust::stable_sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin(), compare_op);
      }
      else
      {
        thrust::sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin(), compare_op);
      }
    }
    else
    {
      if (Stable)
      {
        thrust::stable_sort(d_keys.begin(), d_keys.end(), compare_op);
      }
      else
      {
        thrust::sort(d_keys.begin(), d_keys.end(), compare_op);
      }
    }

    const auto expected_keys = thrust::make_transform_iterator(
      thrust::make_counting_iterator<std::size_t>(0), sorted_mod_256_op{n, descending});

    const auto keys_mismatch = thrust::mismatch(d_keys.begin(), d_keys.end(), expected_keys);
    const std::size_t first_bad_key = static_cast<std::size_t>(keys_mismatch.first - d_keys.begin());
    ASSERT_EQ(first_bad_key, n) << "first incorrect key at index " << first_bad_key;

    if (SortByKey)
    {
      const auto expected_values = thrust::make_transform_iterator(expected_keys, complement_op{});

      const auto values_mismatch = thrust::mismatch(d_values.begin(), d_values.end(), expected_values);
      const std::size_t first_bad_value = static_cast<std::size_t>(values_mismatch.first - d_values.begin());
      ASSERT_EQ(first_bad_value, n) << "first incorrect value at index " << first_bad_value;
    }
  }
  catch (const std::bad_alloc&)
  {
    GTEST_SKIP() << "Device memory allocation failed for large size test.";
  }
}
} // namespace

// Radix sort paths

TEST(SortLargeInputTests, TestSortLargeInput)
{
  TestSortLargeInput<false, false>(_THRUST_STD::less<std::uint8_t>{}, false);
}

TEST(SortLargeInputTests, TestSortDescendingLargeInput)
{
  TestSortLargeInput<false, false>(_THRUST_STD::greater<std::uint8_t>{}, true);
}

TEST(SortLargeInputTests, TestSortByKeyLargeInput)
{
  TestSortLargeInput<true, false>(_THRUST_STD::less<std::uint8_t>{}, false);
}

TEST(SortLargeInputTests, TestSortByKeyDescendingLargeInput)
{
  TestSortLargeInput<true, false>(_THRUST_STD::greater<std::uint8_t>{}, true);
}

// Merge sort paths (used for non-primitive comparators)

TEST(SortLargeInputTests, TestStableSortCustomCompareLargeInput)
{
  TestSortLargeInput<false, true>(custom_compare_less<std::uint8_t>{}, false);
}

TEST(SortLargeInputTests, TestStableSortByKeyCustomCompareLargeInput)
{
  TestSortLargeInput<true, true>(custom_compare_less<std::uint8_t>{}, false);
}

#endif // THRUST_FORCE_32_BIT_OFFSET_TYPE
