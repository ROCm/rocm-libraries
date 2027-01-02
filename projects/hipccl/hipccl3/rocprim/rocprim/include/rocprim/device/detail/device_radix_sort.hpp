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

#ifndef ROCPRIM_DEVICE_DETAIL_DEVICE_RADIX_SORT_HPP_
#define ROCPRIM_DEVICE_DETAIL_DEVICE_RADIX_SORT_HPP_

#include <iterator>
#include <limits>
#include <type_traits>

#include "../../config.hpp"
#include "../../detail/various.hpp"

#include "../../functional.hpp"
#include "../../intrinsics.hpp"
#include "../../types.hpp"

#include "../../block/block_discontinuity.hpp"
#include "../../block/block_exchange.hpp"
#include "../../block/block_load.hpp"
#include "../../block/block_load_func.hpp"
#include "../../block/block_radix_rank.hpp"
#include "../../block/block_radix_sort.hpp"
#include "../../block/block_scan.hpp"
#include "../../block/block_store_func.hpp"

#include "ordered_block_id.hpp"

BEGIN_ROCPRIM_NAMESPACE

namespace detail
{

// Wrapping functions that allow one to call proper methods (with or without values)
// (a variant with values is enabled only when Value is not empty_type)
template<bool Descending = false,
         class SortType,
         class SortKey,
         class SortValue,
         unsigned int ItemsPerThread,
         class Decomposer>
ROCPRIM_DEVICE ROCPRIM_INLINE
void sort_warp_striped_to_striped(SortType sorter,
                                  SortKey (&keys)[ItemsPerThread],
                                  SortValue (&values)[ItemsPerThread],
                                  typename SortType::storage_type& storage,
                                  Decomposer                       decomposer,
                                  unsigned int                     begin_bit,
                                  unsigned int                     end_bit)
{
    if constexpr(Descending)
    {
        sorter.sort_desc_warp_striped_to_striped(keys,
                                                 values,
                                                 storage,
                                                 begin_bit,
                                                 end_bit,
                                                 decomposer);
    }
    else
    {
        sorter.sort_warp_striped_to_striped(keys, values, storage, begin_bit, end_bit, decomposer);
    }
}

template<bool Descending = false,
         class SortType,
         class SortKey,
         unsigned int ItemsPerThread,
         class Decomposer>
ROCPRIM_DEVICE ROCPRIM_INLINE
void sort_warp_striped_to_striped(SortType sorter,
                                  SortKey (&keys)[ItemsPerThread],
                                  ::rocprim::empty_type (&values)[ItemsPerThread],
                                  typename SortType::storage_type& storage,
                                  Decomposer                       decomposer,
                                  unsigned int                     begin_bit,
                                  unsigned int                     end_bit)
{
    (void)values;
    if constexpr(Descending)
    {
        sorter.sort_desc_warp_striped_to_striped(keys, storage, begin_bit, end_bit, decomposer);
    }
    else
    {
        sorter.sort_warp_striped_to_striped(keys, storage, begin_bit, end_bit, decomposer);
    }
}

template<unsigned int WarpSize,
         unsigned int BlockSize,
         unsigned int ItemsPerThread,
         unsigned int RadixBits,
         bool         Descending>
struct radix_digit_count_helper
{
    static constexpr unsigned int radix_size     = 1 << RadixBits;
    static constexpr unsigned int warp_size      = WarpSize;
    static constexpr unsigned int atomic_stripes = 4;
    static constexpr unsigned int counters       = radix_size * atomic_stripes;

    ROCPRIM_DETAIL_DEVICE_STATIC_ASSERT(BlockSize % ::rocprim::arch::wavefront::min_size() == 0,
                                        "BlockSize must be divisible by warp size");
    static_assert(radix_size <= BlockSize, "Radix size must not exceed BlockSize");

    struct storage_type
    {
        unsigned int digit_counters[counters];
    };

    ROCPRIM_DEVICE ROCPRIM_FORCE_INLINE
    radix_digit_count_helper()
    {
        assert(BlockSize % ::rocprim::arch::wavefront::size() == 0);
    }

    ROCPRIM_DEVICE ROCPRIM_INLINE
    unsigned int get_counter(const unsigned stripe, const unsigned int digit)
    {
        return digit * atomic_stripes + stripe;
    }

    template<bool IsFull = false, class KeysInputIterator, class Offset>
    ROCPRIM_DEVICE ROCPRIM_INLINE
    void count_digits(KeysInputIterator keys_input,
                      Offset            begin_offset,
                      Offset            end_offset,
                      unsigned int      bit,
                      unsigned int      current_radix_bits,
                      storage_type&     storage,
                      Offset&           digit_count) // i-th thread will get i-th digit's value
    {
        constexpr unsigned int items_per_block = BlockSize * ItemsPerThread;
        // The shared counters are 32-bit, so the range is counted in chunks that cannot overflow
        // them, and the per-chunk totals are accumulated in Offset. A chunk ends on a block boundary.
        constexpr size_t max_chunk_size
            = ::std::numeric_limits<unsigned int>::max() / items_per_block * items_per_block;

        using key_type = typename std::iterator_traits<KeysInputIterator>::value_type;
        using key_codec
            = decltype(::rocprim::traits::get<key_type>().template radix_key_codec<Descending>());
        using bit_key_type = typename key_codec::bit_key_type;

        const unsigned int flat_id = ::rocprim::detail::block_thread_id<0>();
        const unsigned int stripe  = flat_id % atomic_stripes;

        constexpr bool block_size_divides_counters_nicely = counters % BlockSize == 0;

        digit_count = 0;

        for(Offset chunk_begin = begin_offset; chunk_begin < end_offset;)
        {
            const Offset chunk_end = static_cast<size_t>(end_offset - chunk_begin) > max_chunk_size
                                         ? static_cast<Offset>(chunk_begin + max_chunk_size)
                                         : end_offset;

            ROCPRIM_UNROLL
            for(unsigned int i = 0; i < counters; i += BlockSize)
            {
                const unsigned int offset = i + flat_id;
                if(block_size_divides_counters_nicely || offset < counters)
                {
                    storage.digit_counters[offset] = 0;
                }
            }

            ::rocprim::syncthreads();

            for(Offset block_offset = chunk_begin; block_offset < chunk_end;
                block_offset += items_per_block)
            {
                key_type     keys[ItemsPerThread];
                unsigned int valid_count;
                // Use loading into a striped arrangement because an order of items is irrelevant,
                // only totals matter
                if(IsFull || (block_offset + items_per_block <= chunk_end))
                {
                    valid_count = items_per_block;
                    block_load_direct_striped<BlockSize>(flat_id, keys_input + block_offset, keys);
                }
                else
                {
                    valid_count = chunk_end - block_offset;
                    block_load_direct_striped<BlockSize>(flat_id,
                                                         keys_input + block_offset,
                                                         keys,
                                                         valid_count);
                }

                ROCPRIM_UNROLL
                for(unsigned int i = 0; i < ItemsPerThread; i++)
                {
                    const bit_key_type bit_key = key_codec::encode(keys[i]);
                    const unsigned int digit
                        = key_codec::extract_digit(bit_key, bit, current_radix_bits);
                    const unsigned int pos = i * BlockSize + flat_id;

                    if(IsFull || pos < valid_count)
                    {
                        atomic_add(&storage.digit_counters[get_counter(stripe, digit)], 1);
                    }
                }
            }

            ::rocprim::syncthreads();

            if(flat_id < radix_size)
            {
                // Sum counters from all stripes
                ROCPRIM_UNROLL
                for(unsigned int stripe = 0; stripe < atomic_stripes; ++stripe)
                {
                    digit_count += storage.digit_counters[get_counter(stripe, flat_id)];
                }
            }

            if(chunk_end != end_offset)
            {
                // The counters are reset for the next chunk
                ::rocprim::syncthreads();
            }

            chunk_begin = chunk_end;
        }
    }
};

template<unsigned int            BlockSize,
         unsigned int            ItemsPerThread,
         bool                    Descending,
         arch::wavefront::target TargetWaveSize,
         class Key,
         class Value>
struct radix_sort_single_helper
{
    static constexpr unsigned int items_per_block = BlockSize * ItemsPerThread;

    using key_type   = Key;
    using value_type = Value;

    using sort_type
        = ::rocprim::block_radix_sort<key_type,
                                      BlockSize,
                                      ItemsPerThread,
                                      value_type,
                                      1,
                                      1,
                                      0,
                                      block_radix_rank_algorithm::default_for_radix_sort,
                                      block_padding_hint::lds_occupancy_bound,
                                      TargetWaveSize>;

    static constexpr bool with_values = !std::is_same<value_type, ::rocprim::empty_type>::value;

    struct storage_type
    {
        typename sort_type::storage_type sort;
    };

    template<class KeysInputIterator,
             class KeysOutputIterator,
             class ValuesInputIterator,
             class ValuesOutputIterator,
             class Decomposer>
    ROCPRIM_DEVICE ROCPRIM_INLINE
    void sort_single(KeysInputIterator    keys_input,
                     KeysOutputIterator   keys_output,
                     ValuesInputIterator  values_input,
                     ValuesOutputIterator values_output,
                     unsigned int         size,
                     Decomposer           decomposer,
                     unsigned int         bit,
                     unsigned int         current_radix_bits,
                     storage_type&        storage)
    {
        const unsigned int flat_id             = ::rocprim::detail::block_thread_id<0>();
        const unsigned int flat_block_id       = ::rocprim::detail::block_id<0>();
        const unsigned int block_offset        = flat_block_id * items_per_block;
        const bool         is_incomplete_block = flat_block_id == (size / items_per_block);
        const unsigned int valid_in_last_block = size - block_offset;

        using key_type = typename std::iterator_traits<KeysInputIterator>::value_type;
        using key_codec
            = decltype(::rocprim::traits::get<key_type>().template radix_key_codec<Descending>());

        key_type   keys[ItemsPerThread];
        value_type values[ItemsPerThread];
        if(!is_incomplete_block)
        {
            block_load_direct_warp_striped(flat_id, keys_input + block_offset, keys);
            if constexpr(with_values)
            {
                block_load_direct_warp_striped(flat_id, values_input + block_offset, values);
            }
        }
        else
        {
            const key_type out_of_bounds = key_codec::get_out_of_bounds_key(decomposer);
            block_load_direct_warp_striped(flat_id,
                                           keys_input + block_offset,
                                           keys,
                                           valid_in_last_block,
                                           out_of_bounds);
            if constexpr(with_values)
            {
                block_load_direct_warp_striped(flat_id,
                                               values_input + block_offset,
                                               values,
                                               valid_in_last_block);
            }
        }

        sort_warp_striped_to_striped<Descending>(sort_type(),
                                                 keys,
                                                 values,
                                                 storage.sort,
                                                 decomposer,
                                                 bit,
                                                 bit + current_radix_bits);

        // Store keys and values
        if(!is_incomplete_block)
        {
            block_store_direct_striped<BlockSize>(flat_id, keys_output + block_offset, keys);
            if constexpr(with_values)
            {
                block_store_direct_striped<BlockSize>(flat_id,
                                                      values_output + block_offset,
                                                      values);
            }
        }
        else
        {
            block_store_direct_striped<BlockSize>(flat_id,
                                                  keys_output + block_offset,
                                                  keys,
                                                  valid_in_last_block);
            if constexpr(with_values)
            {
                block_store_direct_striped<BlockSize>(flat_id,
                                                      values_output + block_offset,
                                                      values,
                                                      valid_in_last_block);
            }
        }
    }
};

template<unsigned int BlockSize,
         unsigned int ItemsPerThread,
         unsigned int RadixBits,
         bool         Descending,
         class Key,
         class Value,
         class Offset,
         arch::wavefront::target    TargetWaveSize,
         block_radix_rank_algorithm RadixRankAlgorithm = block_radix_rank_algorithm::match>
struct radix_sort_and_scatter_helper
{
    static constexpr unsigned int items_per_block   = BlockSize * ItemsPerThread;
    static constexpr unsigned int radix_size        = 1 << RadixBits;
    static constexpr unsigned int digits_per_thread = 1;
    static constexpr bool         with_values = !std::is_same<Value, ::rocprim::empty_type>::value;

    using key_codec
        = decltype(::rocprim::traits::get<Key>().template radix_key_codec<Descending>());
    using radix_rank_type = ::rocprim::block_radix_rank<BlockSize,
                                                        RadixBits,
                                                        RadixRankAlgorithm,
                                                        1,
                                                        1,
                                                        block_padding_hint::avoid_conflicts,
                                                        TargetWaveSize>;

    static constexpr bool load_warp_striped
        = RadixRankAlgorithm == block_radix_rank_algorithm::match;

    static_assert(radix_size <= BlockSize, "Radix size must not exceed BlockSize");

    struct storage_type_
    {
        Offset digit_offsets[radix_size];
        union
        {
            typename radix_rank_type::storage_type rank;

            Key   ordered_tile_keys[items_per_block];
            Value ordered_tile_values[items_per_block];
        };
    };

    ROCPRIM_DETAIL_SUPPRESS_DEPRECATION_WITH_PUSH
    using storage_type = detail::raw_storage<storage_type_>;
    ROCPRIM_DETAIL_SUPPRESS_DEPRECATION_POP

    template<bool IsFull = false,
             class KeysInputIterator,
             class KeysOutputIterator,
             class ValuesInputIterator,
             class ValuesOutputIterator>
    ROCPRIM_DEVICE ROCPRIM_INLINE
    void sort_and_scatter(KeysInputIterator    keys_input,
                          KeysOutputIterator   keys_output,
                          ValuesInputIterator  values_input,
                          ValuesOutputIterator values_output,
                          Offset               begin_offset,
                          Offset               end_offset,
                          unsigned int         bit,
                          unsigned int         current_radix_bits,
                          Offset        digit_start, // i-th thread must pass i-th digit's value
                          storage_type& storage_)
    {
        auto&              storage = storage_.get();
        const unsigned int flat_id = ::rocprim::detail::block_thread_id<0>();

        if(flat_id < radix_size)
        {
            storage.digit_offsets[flat_id] = digit_start;
        }

        for(Offset block_offset = begin_offset; block_offset < end_offset;
            block_offset += items_per_block)
        {
            Key keys[ItemsPerThread];

            unsigned int valid_items;
            if(IsFull || (block_offset + items_per_block <= end_offset))
            {
                valid_items = items_per_block;
                if constexpr(load_warp_striped)
                {
                    block_load_direct_warp_striped(flat_id, keys_input + block_offset, keys);
                }
                else
                {
                    block_load_direct_blocked(flat_id, keys_input + block_offset, keys);
                }
            }
            else
            {
                valid_items = end_offset - block_offset;
                // Fill the out-of-bounds elements of the key array with the key value with
                // the largest digit. This will make sure they are sorted (ranked) last, and
                // thus will be omitted when we compare the item offset against `valid_items` later.
                // Note that this will lead to an incorrect digit count. Since this is the very last digit,
                // it does not matter. It does cause the final digit offset to be increased past its end,
                // but again this does not matter since this is the last iteration in which it will be used anyway.
                const Key out_of_bounds = key_codec::get_out_of_bounds_key();
                if constexpr(load_warp_striped)
                {
                    block_load_direct_warp_striped(flat_id,
                                                   keys_input + block_offset,
                                                   keys,
                                                   valid_items,
                                                   out_of_bounds);
                }
                else
                {
                    block_load_direct_blocked(flat_id,
                                              keys_input + block_offset,
                                              keys,
                                              valid_items,
                                              out_of_bounds);
                }
            }

            ROCPRIM_UNROLL
            for(unsigned int i = 0; i < ItemsPerThread; ++i)
            {
                key_codec::encode_inplace(keys[i]);
            }

            unsigned int ranks[ItemsPerThread];
            unsigned int exclusive_digit_prefix[digits_per_thread];
            unsigned int digit_counts[digits_per_thread];

            radix_rank_type{}.rank_keys(
                keys,
                ranks,
                storage.rank,
                [bit, current_radix_bits](const Key& key)
                { return key_codec::extract_digit(key, bit, current_radix_bits); },
                exclusive_digit_prefix,
                digit_counts);

            ::rocprim::syncthreads();

            // Subtract the exclusive digit prefix from the digit offsets since we're ordering
            // the keys in shared memory already.
            if(flat_id < radix_size)
            {
                storage.digit_offsets[flat_id] -= exclusive_digit_prefix[0];
            }

            // Order keys in shared memory.
            ROCPRIM_UNROLL
            for(unsigned int i = 0; i < ItemsPerThread; ++i)
            {
                storage.ordered_tile_keys[ranks[i]] = keys[i];
            }

            ::rocprim::syncthreads();

            ROCPRIM_UNROLL
            for(unsigned int i = 0; i < ItemsPerThread; ++i)
            {
                const unsigned int rank = i * BlockSize + flat_id;
                if(IsFull || rank < valid_items)
                {
                    Key                key = storage.ordered_tile_keys[rank];
                    const unsigned int digit
                        = key_codec::extract_digit(key, bit, current_radix_bits);
                    key_codec::decode_inplace(key);
                    const Offset global_offset        = storage.digit_offsets[digit];
                    keys_output[rank + global_offset] = key;
                }
            }

            // Gather and scatter values if necessary
            if constexpr(with_values)
            {
                Value values[ItemsPerThread];
                if constexpr(IsFull)
                {
                    if constexpr(load_warp_striped)
                    {
                        block_load_direct_warp_striped(flat_id,
                                                       values_input + block_offset,
                                                       values);
                    }
                    else
                    {
                        block_load_direct_blocked(flat_id, values_input + block_offset, values);
                    }
                }
                else
                {
                    if constexpr(load_warp_striped)
                    {
                        block_load_direct_warp_striped(flat_id,
                                                       values_input + block_offset,
                                                       values,
                                                       valid_items);
                    }
                    else
                    {
                        block_load_direct_blocked(flat_id,
                                                  values_input + block_offset,
                                                  values,
                                                  valid_items);
                    }
                }

                // Compute digits up-front so that we can re-use shared memory between ordered_tile_keys and
                // ordered_tile_values.
                unsigned int digits[ItemsPerThread];
                ROCPRIM_UNROLL
                for(unsigned int i = 0; i < ItemsPerThread; ++i)
                {
                    const unsigned int rank = i * BlockSize + flat_id;
                    if(IsFull || rank < valid_items)
                    {
                        const Key key = storage.ordered_tile_keys[rank];
                        digits[i]     = key_codec::extract_digit(key, bit, current_radix_bits);
                    }
                }

                ::rocprim::syncthreads();

                ROCPRIM_UNROLL
                for(unsigned int i = 0; i < ItemsPerThread; ++i)
                {
                    storage.ordered_tile_values[ranks[i]] = values[i];
                }

                ::rocprim::syncthreads();

                // And scatter the values to global memory.
                ROCPRIM_UNROLL
                for(unsigned int i = 0; i < ItemsPerThread; ++i)
                {
                    const unsigned int rank = i * BlockSize + flat_id;
                    if(IsFull || rank < valid_items)
                    {
                        const Value  value                  = storage.ordered_tile_values[rank];
                        const Offset global_offset          = storage.digit_offsets[digits[i]];
                        values_output[rank + global_offset] = value;
                    }
                }
            }

            ::rocprim::syncthreads();

            // Update the digit offsets
            // Note: exclusive_digit_prefix and digit_counts are arrays of size digits_per_thread (=1),
            // so we must use index 0, not flat_id, to avoid out-of-bounds access.
            if(flat_id < radix_size)
            {
                storage.digit_offsets[flat_id]
                    += exclusive_digit_prefix[0] + digit_counts[0];
            }
        }
    }
};

template<unsigned int BlockSize,
         unsigned int ItemsPerThread,
         bool         Descending,
         arch::wavefront::target    TargetWaveSize,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Decomposer>
ROCPRIM_DEVICE ROCPRIM_FORCE_INLINE void sort_single(KeysInputIterator    keys_input,
                                                     KeysOutputIterator   keys_output,
                                                     ValuesInputIterator  values_input,
                                                     ValuesOutputIterator values_output,
                                                     unsigned int         size,
                                                     Decomposer           decomposer,
                                                     unsigned int         bit,
                                                     unsigned int         current_radix_bits)
{
    using key_type   = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type = typename std::iterator_traits<ValuesInputIterator>::value_type;

    using sort_single_helper = radix_sort_single_helper<BlockSize,
                                                        ItemsPerThread,
                                                        Descending,
                                                        TargetWaveSize,
                                                        key_type,
                                                        value_type>;

    ROCPRIM_SHARED_MEMORY typename sort_single_helper::storage_type storage;

    sort_single_helper().template sort_single<>(keys_input,
                                                keys_output,
                                                values_input,
                                                values_output,
                                                size,
                                                decomposer,
                                                bit,
                                                current_radix_bits,
                                                storage);
}

template<class T>
ROCPRIM_DEVICE ROCPRIM_INLINE
auto compare_nan_sensitive(const T& a, const T& b) ->
    typename std::enable_if<rocprim::is_floating_point<T>::value, bool>::type
{
    // Beware: the performance of this function is extremely vulnerable to refactoring.
    // Always check benchmark_device_segmented_radix_sort and benchmark_device_radix_sort
    // when making changes to this function.

    static constexpr auto sign_bit = ::rocprim::traits::get<T>().float_bit_mask().sign_bit;
    using bit_key_type             = std::remove_cv_t<decltype(sign_bit)>;

#if __HIP_NO_HALF_OPERATORS__ || __HIP_NO_HALF_CONVERSIONS__
    // There are cases where downstream users compile with '__HIP_NO_HALF_OPERATORS__' or
    // '__HIP_NO_HALF_CONVERSIONS__' set. This means that '__half::operator+' does not work
    // and we can't apply our trick to convert -0.0 to +0.0. We must fall back to a potentially
    // slower bit flipping/masking method.
    //
    // Ideally we would use C++20 concepts to check if operator+ is valid for this type.
    // Alternatively we could use some utility provided by libhipcxx. That way, we can catch
    // other weird cases.
    constexpr bool has_operator_plus = !std::is_same_v<T, __half>;
#else
    constexpr bool has_operator_plus = true;
#endif

    bit_key_type a_bits;
    bit_key_type b_bits;
    if constexpr(has_operator_plus)
    {
        // Convert -0.0 to +0.0 using floating point trick.
        // It was concerned that when the flags -fno-signed-zeros or -funsafe-math-optimizations
        // (or -ffast-math which controls these two) is enabled then it is optimized away, but
        // the compiler also seems to correctly model this and does not optimize away the addition
        // when testing with the compile flags.
        const T zero{0};
        const T a_plus = a + zero;
        const T b_plus = b + zero;

        a_bits = ::rocprim::detail::bit_cast<bit_key_type>(a_plus);
        b_bits = ::rocprim::detail::bit_cast<bit_key_type>(b_plus);
    }
    else
    {
        a_bits = ::rocprim::detail::bit_cast<bit_key_type>(a);
        b_bits = ::rocprim::detail::bit_cast<bit_key_type>(b);

        // Convert -0.0 to +0.0 by flipping the sign bit. If value with the flipped signbit
        // is all zeroes, then we have to return +0.0.
        // input           : flipped  : bool : result
        // 0...0000 : +0.0 : 1...0000 : true : 0...0000 : +0.0
        // 1...0000 : -0.0 : 0...0000 : false: 0...0000 : +0.0
        // 0...1111 : +x.y : 1...1111 : true : 0...1111 : +x.y
        // 1...1111 : -x.y : 0...1111 : true : 0...1111 : -x.y
        a_bits = a_bits == sign_bit ? 0 : a_bits;
        b_bits = b_bits == sign_bit ? 0 : b_bits;
    }

    // invert negatives, put 1 into sign bit for positives
    a_bits ^= (sign_bit & a_bits ? bit_key_type(-1) : 0) | sign_bit;
    b_bits ^= (sign_bit & b_bits ? bit_key_type(-1) : 0) | sign_bit;

    // sort numbers and NaNs according to their bit representation
    return a_bits > b_bits;
}

template<class T>
ROCPRIM_DEVICE
auto compare_nan_sensitive(const T& a, const T& b) ->
    typename std::enable_if<!rocprim::is_floating_point<T>::value, bool>::type
{
    return a > b;
}

template<bool Descending, bool UseRadixMask, class T, class Decomposer = identity_decomposer>
struct radix_merge_compare;

template<class T>
struct radix_merge_compare<false, false, T, identity_decomposer>
{
    ROCPRIM_DEVICE
    bool operator()(const T& a, const T& b) const
    {
        return compare_nan_sensitive<T>(b, a);
    }
};

template<class T>
struct radix_merge_compare<true, false, T, identity_decomposer>
{
    ROCPRIM_DEVICE
    bool operator()(const T& a, const T& b) const
    {
        return compare_nan_sensitive<T>(a, b);
    }
};

template<bool Descending, class T>
struct radix_merge_compare<Descending, true, T, identity_decomposer>
{
    T radix_mask;

    ROCPRIM_HOST_DEVICE radix_merge_compare(const unsigned int start_bit,
                                            const unsigned int current_radix_bits,
                                            identity_decomposer = {})
    {
        // Build the mask in an unsigned type: shifting by the full width of T, or into the sign
        // bit of a signed T, is undefined. end_bit can equal the width of T.
        using mask_type            = typename ::rocprim::get_unsigned_bits_type<T>::unsigned_type;
        const unsigned int end_bit = start_bit + current_radix_bits;
        const mask_type    radix_mask_upper  = end_bit >= sizeof(T) * 8
                                                   ? mask_type(~mask_type(0))
                                                   : mask_type((mask_type(1) << end_bit) - 1);
        const mask_type    radix_mask_bottom = mask_type((mask_type(1) << start_bit) - 1);
        radix_mask                           = static_cast<T>(radix_mask_upper ^ radix_mask_bottom);
    }

    ROCPRIM_DEVICE
    bool operator()(const T& a, const T& b) const
    {
        const T masked_key_a = a & radix_mask;
        const T masked_key_b = b & radix_mask;
        return Descending ? masked_key_a > masked_key_b : masked_key_b > masked_key_a;
    }
};

template<bool Descending, class T, class Decomposer>
struct radix_merge_compare<Descending, true, T, Decomposer>
{
    Decomposer   decomposer_;
    unsigned int start_bit_;
    unsigned int radix_bits_;

    ROCPRIM_HOST_DEVICE radix_merge_compare(const unsigned int start_bit,
                                            const unsigned int current_radix_bits,
                                            Decomposer         decomposer)
        : decomposer_(decomposer), start_bit_(start_bit), radix_bits_(current_radix_bits)
    {}

    ROCPRIM_HOST_DEVICE
    bool operator()(T lhs, T rhs) const
    {
        using codec_t
            = decltype(::rocprim::traits::get<T>().template radix_key_codec<Descending>());

        // Encoding the values considers the ascending / descending nature of the sort
        codec_t::encode_inplace(lhs, decomposer_);
        codec_t::encode_inplace(rhs, decomposer_);

        // Digits can be extracted in 32 bit batches, but radix_bits_ can be larger than that
        static constexpr int digit_batch_size = 32;

        // Moving from MSB to LSB
        int current_start_bit
            = rocprim::max(0, static_cast<int>(start_bit_ + radix_bits_) - digit_batch_size);
        unsigned int remaining_radix_bits = radix_bits_;
        for(; remaining_radix_bits > 0;)
        {
            const unsigned int current_radix_bits
                = rocprim::min(remaining_radix_bits, static_cast<unsigned int>(digit_batch_size));
            remaining_radix_bits -= current_radix_bits;

            const unsigned int lhs_digits
                = codec_t::extract_digit(lhs,
                                         static_cast<unsigned int>(current_start_bit),
                                         current_radix_bits,
                                         decomposer_);
            const unsigned int rhs_digits
                = codec_t::extract_digit(rhs,
                                         static_cast<unsigned int>(current_start_bit),
                                         current_radix_bits,
                                         decomposer_);

            // Since we are moving from MSB to LSB, the earlier iteration implies the relation (if digits are not equal)
            if(lhs_digits != rhs_digits)
            {
                return rhs_digits > lhs_digits;
            }
            current_start_bit
                = rocprim::max(current_start_bit - static_cast<int>(current_radix_bits),
                               static_cast<int>(start_bit_));
        }
        return false;
    }
};

/// Compares floating-point keys by the bits [start_bit, start_bit + radix_bits) of their radix
/// encoding, with -0.0 and +0.0 equal. This is the order the radix passes and the block radix sort
/// produce for a bit range, so the merge sort and the warp sort of short segments must use it too.
template<bool Descending, class T>
struct radix_merge_compare_float_bits
{
    using codec_t = decltype(::rocprim::traits::get<T>().template radix_key_codec<Descending>());
    using bit_key_type = typename codec_t::bit_key_type;

    static constexpr bit_key_type sign_bit = ::rocprim::traits::get<T>().float_bit_mask().sign_bit;

    bit_key_type radix_mask;

    ROCPRIM_HOST_DEVICE
    radix_merge_compare_float_bits(const unsigned int start_bit, const unsigned int radix_bits)
    {
        constexpr unsigned int key_bits = 8 * sizeof(bit_key_type);
        const unsigned int     end_bit  = start_bit + radix_bits;
        const bit_key_type     upper
            = end_bit == key_bits ? static_cast<bit_key_type>(~bit_key_type(0))
                                  : static_cast<bit_key_type>((bit_key_type(1) << end_bit) - 1);
        const bit_key_type lower = static_cast<bit_key_type>((bit_key_type(1) << start_bit) - 1);
        radix_mask               = static_cast<bit_key_type>(upper ^ lower);
    }

    ROCPRIM_HOST_DEVICE
    bit_key_type masked_bits(const T key) const
    {
        bit_key_type bits = ::rocprim::detail::bit_cast<bit_key_type>(key);
        // -0.0 sorts as +0.0
        bits = bits == sign_bit ? bit_key_type(0) : bits;
        return static_cast<bit_key_type>(codec_t::encode(::rocprim::detail::bit_cast<T>(bits))
                                         & radix_mask);
    }

    ROCPRIM_HOST_DEVICE
    bool operator()(const T& a, const T& b) const
    {
        // The codec already inverts the bits for a descending sort.
        return masked_bits(a) < masked_bits(b);
    }
};

/// The comparator that reproduces the radix order of the bit range [start_bit, start_bit +
/// radix_bits) for any key type. Both alternatives are constructed from (start_bit, radix_bits).
template<bool Descending, class T>
using radix_bits_compare_t = std::conditional_t<is_integral<T>::value,
                                                radix_merge_compare<Descending, true, T>,
                                                radix_merge_compare_float_bits<Descending, T>>;

template<class KeyType,
         unsigned int BlockSize,
         unsigned int ItemsPerThread,
         unsigned int RadixBits,
         bool         Descending,
         class Decomposer>
struct onesweep_histograms_helper
{
    static constexpr unsigned int radix_size = 1u << RadixBits;
    static constexpr unsigned int total_bits = sizeof(KeyType) * 8;
    // Upper bound, this value does not take into account the actual size of the number of bits
    // that are to be considered in the radix sort.
    static constexpr unsigned int max_digit_places
        = ::rocprim::detail::ceiling_div(total_bits, RadixBits);
    static constexpr unsigned int items_per_block = BlockSize * ItemsPerThread;
    static constexpr unsigned int digits_per_thread
        = ::rocprim::detail::ceiling_div(radix_size, BlockSize);
    static constexpr unsigned int atomic_stripes = 4;
    static constexpr unsigned int histogram_counters
        = radix_size * max_digit_places * atomic_stripes;

    using counter_type = uint32_t;
    using key_codec
        = decltype(::rocprim::traits::get<KeyType>().template radix_key_codec<Descending>());

    struct storage_type
    {
        counter_type histogram[histogram_counters];
    };

    static constexpr unsigned int
        get_counter(const unsigned stripe_index, const unsigned int place, const unsigned int digit)
    {
        return (((place * radix_size) + digit) * atomic_stripes) + stripe_index;
    }

    ROCPRIM_DEVICE ROCPRIM_INLINE
    void clear_histogram(const unsigned int flat_id, storage_type& storage)
    {
        for(unsigned int i = flat_id; i < histogram_counters; i += BlockSize)
        {
            storage.histogram[i] = 0;
        }
    }

    template<bool IsFull, bool AllBits, class KeysInputIterator, class Offset>
    ROCPRIM_DEVICE
    void count_digits(KeysInputIterator  keys_input,
                      Offset*            global_digit_counts,
                      const unsigned int valid_count,
                      Decomposer         decomposer,
                      const unsigned int begin_bit,
                      const unsigned int end_bit,
                      storage_type&      storage)
    {
        const unsigned int flat_id = ::rocprim::detail::block_thread_id<0>();
        const unsigned int stripe  = flat_id % atomic_stripes;

        KeyType keys[ItemsPerThread];
        // Load using a striped arrangement, the order doesn't matter here.
        if constexpr(IsFull)
        {
            block_load_direct_striped<BlockSize>(flat_id, keys_input, keys);
        }
        else
        {
            block_load_direct_striped<BlockSize>(flat_id, keys_input, keys, valid_count);
        }

        // Initialize shared counters to zero.
        clear_histogram(flat_id, storage);

        ::rocprim::syncthreads();

        // Compute a shared histogram for each digit and each place.
        ROCPRIM_UNROLL
        for(unsigned int i = 0; i < ItemsPerThread; ++i)
        {
            key_codec::encode_inplace(keys[i], decomposer);
        }

        // We will be writing to the histogram stored in LDS.
        static_assert(histogram_counters
                      > get_counter(atomic_stripes - 1, max_digit_places - 1, radix_size - 1));

        ROCPRIM_UNROLL
        for(auto i = 0u; i < ItemsPerThread; ++i)
        {
            // We iterate over places and early exit if we reach our
            // end bit earlier. This simplifies the logic and allows
            // the loop to be unrolled even with dynamic bit ranges.
            //
            // We also assume that end_bit <= total_bits here. Else,
            // the behavior is undefined.
            ROCPRIM_UNROLL
            for(auto place = 0u; place < max_digit_places; ++place)
            {
                const auto bit = (place * RadixBits) + begin_bit;
                if constexpr(!AllBits)
                {
                    // Begin and end bit do not cover all radix bits.
                    // We must therefore consistently check if we're
                    // still within bounds.
                    if(bit >= end_bit)
                    {
                        break;
                    }
                }

                const auto pos = (i * BlockSize) + flat_id;
                if constexpr(!IsFull)
                {
                    // Only check for out-of-bounds on non-full blocks.
                    if(pos >= valid_count)
                    {
                        continue;
                    }
                }

                const auto digit = key_codec::extract_digit(keys[i],
                                                            bit,
                                                            min(RadixBits, end_bit - bit),
                                                            decomposer);

                const auto histogram_offset = get_counter(stripe, place, digit);
                atomic_add(&storage.histogram[histogram_offset], 1);
            }
        }

        ::rocprim::syncthreads();

        // Combine the local histograms into a global histogram.

        unsigned int place = 0;
        for(unsigned int bit = begin_bit; bit < end_bit; bit += RadixBits)
        {
            for(unsigned int digit = flat_id; digit < radix_size; digit += BlockSize)
            {
                counter_type total = 0;

                ROCPRIM_UNROLL
                for(unsigned int stripe = 0; stripe < atomic_stripes; ++stripe)
                {
                    total += storage.histogram[get_counter(stripe, place, digit)];
                }

                ::rocprim::detail::atomic_add(&global_digit_counts[place * radix_size + digit],
                                              total);
            }
            ++place;
        }
    }
};

template<unsigned int BlockSize,
         unsigned int ItemsPerThread,
         unsigned int RadixBits,
         bool         Descending,
         class KeysInputIterator,
         class Offset,
         class Decomposer>
ROCPRIM_DEVICE ROCPRIM_FORCE_INLINE void onesweep_histograms(KeysInputIterator  keys_input,
                                                             Offset*            global_digit_counts,
                                                             const Offset       size,
                                                             const Offset       full_blocks,
                                                             Decomposer         decomposer,
                                                             const unsigned int begin_bit,
                                                             const unsigned int end_bit)
{
    using key_type          = typename std::iterator_traits<KeysInputIterator>::value_type;
    using count_helper_type = onesweep_histograms_helper<key_type,
                                                         BlockSize,
                                                         ItemsPerThread,
                                                         RadixBits,
                                                         Descending,
                                                         Decomposer>;

    constexpr unsigned int items_per_block = BlockSize * ItemsPerThread;

    const Offset block_id = ::rocprim::detail::block_id<0>();
    const Offset block_offset = block_id * ItemsPerThread * BlockSize;

    ROCPRIM_SHARED_MEMORY typename count_helper_type::storage_type storage;

    if(block_id < full_blocks)
    {
        if(begin_bit == 0 && end_bit == count_helper_type::total_bits)
        {
            count_helper_type{}.template count_digits<true, true>(keys_input + block_offset,
                                                                  global_digit_counts,
                                                                  items_per_block,
                                                                  decomposer,
                                                                  begin_bit,
                                                                  end_bit,
                                                                  storage);
        }
        else
        {
            count_helper_type{}.template count_digits<true, false>(keys_input + block_offset,
                                                                   global_digit_counts,
                                                                   items_per_block,
                                                                   decomposer,
                                                                   begin_bit,
                                                                   end_bit,
                                                                   storage);
        }
    }
    else
    {
        const unsigned int valid_in_last_block = size - items_per_block * full_blocks;
        count_helper_type{}.template count_digits<false, false>(keys_input + block_offset,
                                                                global_digit_counts,
                                                                valid_in_last_block,
                                                                decomposer,
                                                                begin_bit,
                                                                end_bit,
                                                                storage);
    }
}

template<unsigned int            BlockSize,
         unsigned int            RadixBits,
         arch::wavefront::target TargetWaveSize,
         class Offset>
ROCPRIM_DEVICE
void onesweep_scan_histograms(Offset* global_digit_offsets)
{
    using block_scan_type = block_scan<Offset,
                                       BlockSize,
                                       block_scan_algorithm::default_algorithm,
                                       1,
                                       1,
                                       TargetWaveSize>;

    constexpr unsigned int radix_size       = 1u << RadixBits;
    constexpr unsigned int items_per_thread = ::rocprim::detail::ceiling_div(radix_size, BlockSize);

    const unsigned int flat_id      = ::rocprim::detail::block_thread_id<0>();
    const unsigned int digit_place  = ::rocprim::detail::block_id<0>();
    const unsigned int block_offset = digit_place * radix_size;

    Offset offsets[items_per_thread];
    block_load_direct_blocked(flat_id, global_digit_offsets + block_offset, offsets, radix_size);
    block_scan_type{}.exclusive_scan(offsets, offsets, 0);
    block_store_direct_blocked(flat_id, global_digit_offsets + block_offset, offsets, radix_size);
}

struct onesweep_lookback_state
{
    // The two most significant bits are used to indicate the status of the prefix - leaving the other 30 bits for the
    // counter value.
    using underlying_type = uint32_t;

    static constexpr unsigned int state_bits = 8u * sizeof(underlying_type);

    enum prefix_flag : underlying_type
    {
        EMPTY    = 0,
        PARTIAL  = 1u << (state_bits - 2),
        COMPLETE = 2u << (state_bits - 2)
    };

    static constexpr underlying_type status_mask = 3u << (state_bits - 2);
    static constexpr underlying_type value_mask  = ~status_mask;

    underlying_type state;

    ROCPRIM_DEVICE ROCPRIM_INLINE explicit onesweep_lookback_state(underlying_type state)
        : state(state)
    {}

    ROCPRIM_DEVICE ROCPRIM_INLINE onesweep_lookback_state(prefix_flag status, underlying_type value)
        : state(static_cast<underlying_type>(status) | value)
    {}

    ROCPRIM_DEVICE ROCPRIM_INLINE
    underlying_type value() const
    {
        return this->state & value_mask;
    }

    ROCPRIM_DEVICE ROCPRIM_INLINE
    prefix_flag status() const
    {
        return static_cast<prefix_flag>(this->state & status_mask);
    }

    ROCPRIM_DEVICE ROCPRIM_INLINE
    static onesweep_lookback_state load(onesweep_lookback_state* ptr)
    {
        underlying_type state = ::rocprim::detail::atomic_load(&ptr->state);
        return onesweep_lookback_state(state);
    }

    ROCPRIM_DEVICE ROCPRIM_INLINE
    void store(onesweep_lookback_state* ptr) const
    {
        ::rocprim::detail::atomic_store(&ptr->state, this->state);
    }
};

template<class Key,
         class Value,
         class Offset,
         unsigned int               BlockSize,
         unsigned int               ItemsPerThread,
         unsigned int               RadixBits,
         bool                       Descending,
         block_radix_rank_algorithm RadixRankAlgorithm,
         arch::wavefront::target    TargetWaveSize,
         class Decomposer,
         class BlockIdWrapper>
struct onesweep_iteration_helper
{
    static constexpr unsigned int radix_size      = 1u << RadixBits;
    static constexpr unsigned int items_per_block = BlockSize * ItemsPerThread;
    static constexpr bool         with_values = !std::is_same<Value, rocprim::empty_type>::value;

    using key_codec
        = decltype(::rocprim::traits::get<Key>().template radix_key_codec<Descending>());
    using radix_rank_type = ::rocprim::block_radix_rank<BlockSize,
                                                        RadixBits,
                                                        RadixRankAlgorithm,
                                                        1,
                                                        1,
                                                        block_padding_hint::avoid_conflicts,
                                                        TargetWaveSize>;

    static constexpr bool load_warp_striped
        = RadixRankAlgorithm == block_radix_rank_algorithm::match;

    static constexpr unsigned int digits_per_thread = radix_rank_type::digits_per_thread;

    // Calculate LDS usages usable for storing keys and values
    template<class T>
    struct N
    {
        static constexpr unsigned int OffsetSize  = sizeof(Offset) * radix_size;
        static constexpr unsigned int RankSize    = sizeof(typename radix_rank_type::storage_type);
        static constexpr unsigned int OrderedSize = sizeof(T) * BlockSize;
        static constexpr unsigned int Diff        = (RankSize - OffsetSize) / OrderedSize;
        static constexpr unsigned int value
            = sizeof(T) <= sizeof(uint16_t) ? ItemsPerThread
                                            : rocprim::min(rocprim::max(Diff, 1u), ItemsPerThread);
    };

    static constexpr unsigned int NKey   = N<Key>::value;
    static constexpr unsigned int NValue = N<Value>::value;

    static constexpr unsigned int KeyLDSSize = BlockSize * NKey + (NKey != ItemsPerThread ? 1 : 0);
    static constexpr unsigned int ValueLDSSize
        = BlockSize * NValue + (NValue == ItemsPerThread ? 0 : 1);

    // Compiler had a hard time with non-trivial types.
    using v_pack = type_wrapper<Value>;

    union data_storage
    {
        typename radix_rank_type::storage_type rank;
        struct
        {
            Offset global_digit_offsets[radix_size];
            union
            {
                Key    ordered_block_keys[KeyLDSSize];
                v_pack ordered_block_values[ValueLDSSize];
            };
        };
    };

    struct storage_type_
    {
        data_storage                          data;
        typename BlockIdWrapper::storage_type ordered_bid;
    };

    ROCPRIM_DETAIL_SUPPRESS_DEPRECATION_WITH_PUSH
    using storage_type = detail::raw_storage<storage_type_>;
    ROCPRIM_DETAIL_SUPPRESS_DEPRECATION_POP

    template<bool IsFull,
             class KeysInputIterator,
             class KeysOutputIterator,
             class ValuesInputIterator,
             class ValuesOutputIterator>
    ROCPRIM_DEVICE
    void onesweep(KeysInputIterator        keys_input,
                  KeysOutputIterator       keys_output,
                  ValuesInputIterator      values_input,
                  ValuesOutputIterator     values_output,
                  Offset*                  global_digit_offsets_in,
                  Offset*                  global_digit_offsets_out,
                  onesweep_lookback_state* lookback_states,
                  Decomposer               decomposer,
                  const unsigned int       bit,
                  const unsigned int       current_radix_bits,
                  const unsigned int       valid_items,
                  data_storage&            storage,
                  unsigned int             ordered_bid)
    {
        const unsigned int flat_id      = ::rocprim::detail::block_thread_id<0>();
        const unsigned int block_id     = ordered_bid;
        const unsigned int block_offset = block_id * items_per_block;

        // Load keys into private memory, and encode them to unsigned integers.
        Key keys[ItemsPerThread];
        if constexpr(IsFull)
        {
            if constexpr(load_warp_striped)
            {
                block_load_direct_warp_striped(flat_id, keys_input + block_offset, keys);
            }
            else
            {
                block_load_direct_blocked(flat_id, keys_input + block_offset, keys);
            }
        }
        else
        {
            // Fill the out-of-bounds elements of the key array with the key value with
            // the largest digit. This will make sure they are sorted (ranked) last, and
            // thus will be omitted when we compare the item offset against `valid_items` later.
            // Note that this will lead to an incorrect digit count. Since this is the very last digit,
            // it does not matter. It does cause the final digit offset to be increased past its end,
            // but again this does not matter since this is the last iteration in which it will be used anyway.
            const Key out_of_bounds = key_codec::get_out_of_bounds_key(decomposer);
            if constexpr(load_warp_striped)
            {
                block_load_direct_warp_striped(flat_id,
                                               keys_input + block_offset,
                                               keys,
                                               valid_items,
                                               out_of_bounds);
            }
            else
            {
                block_load_direct_blocked(flat_id,
                                          keys_input + block_offset,
                                          keys,
                                          valid_items,
                                          out_of_bounds);
            }
        }

        ROCPRIM_UNROLL
        for(unsigned int i = 0; i < ItemsPerThread; ++i)
        {
            key_codec::encode_inplace(keys[i], decomposer);
        }

        // Compute the block-based key ranks, the digit counts, and the prefix sum of the digit counts.
        unsigned int ranks[ItemsPerThread];
        // Tile-wide digit offset
        unsigned int exclusive_digit_prefix[digits_per_thread];
        // Tile-wide digit count
        unsigned int digit_counts[digits_per_thread];
        radix_rank_type{}.rank_keys(
            keys,
            ranks,
            storage.rank,
            [bit, current_radix_bits, decomposer](const Key& key)
            { return key_codec::extract_digit(key, bit, current_radix_bits, decomposer); },
            exclusive_digit_prefix,
            digit_counts);

        ::rocprim::syncthreads();

        if constexpr(NKey == ItemsPerThread)
        {
            ROCPRIM_UNROLL
            for(unsigned int i = 0; i < ItemsPerThread; ++i)
            {
                storage.ordered_block_keys[ranks[i]] = keys[i];
            }
        }

        // Compute the global prefix for each histogram.
        // At this point `lookback_states` already hold `onesweep_lookback_state::EMPTY`.
        ROCPRIM_UNROLL
        for(unsigned int i = 0; i < digits_per_thread; ++i)
        {
            const unsigned int digit = flat_id * digits_per_thread + i;
            if(radix_size % BlockSize == 0 || digit < radix_size)
            {
                onesweep_lookback_state* block_state
                    = &lookback_states[block_id * radix_size + digit];
                onesweep_lookback_state(onesweep_lookback_state::PARTIAL, digit_counts[i])
                    .store(block_state);

                unsigned int exclusive_prefix  = 0;
                unsigned int lookback_block_id = block_id;
                // The main back tracking loop.
                while(lookback_block_id > 0)
                {
                    --lookback_block_id;
                    onesweep_lookback_state* lookback_state_ptr
                        = &lookback_states[lookback_block_id * radix_size + digit];
                    onesweep_lookback_state lookback_state
                        = onesweep_lookback_state::load(lookback_state_ptr);
                    while(lookback_state.status() == onesweep_lookback_state::EMPTY)
                    {
                        lookback_state = onesweep_lookback_state::load(lookback_state_ptr);
                    }

                    exclusive_prefix += lookback_state.value();
                    if(lookback_state.status() == onesweep_lookback_state::COMPLETE)
                    {
                        break;
                    }
                }

                // Update the state for the current block.
                const unsigned int inclusive_digit_prefix = exclusive_prefix + digit_counts[i];
                // Note that this should not deadlock, as HSA guarantees that blocks with a lower block ID launch before
                // those with a higher block id.
                onesweep_lookback_state(onesweep_lookback_state::COMPLETE, inclusive_digit_prefix)
                    .store(block_state);

                // Subtract the exclusive digit prefix from the global offset here, since we already ordered the keys in shared
                // memory.
                storage.global_digit_offsets[digit]
                    = global_digit_offsets_in[digit] - exclusive_digit_prefix[i] + exclusive_prefix;
            }
        }

        unsigned int digits[ItemsPerThread];
        // Unrolling loop will result in bad vgpr usages.
        ROCPRIM_NO_UNROLL
        for(unsigned int j = 0, x = 0; j < rocprim::detail::ceiling_div(ItemsPerThread, NKey);
            ++j, x += (BlockSize * NKey))
        {
            if constexpr(NKey != ItemsPerThread)
            {
                // Reuse the LDS memory.
                ROCPRIM_UNROLL
                for(unsigned int i = 0; i < ItemsPerThread; ++i)
                {
                    // It only seems worse on gfx942 in some cases.
                    if(ROCPRIM_IS_CDNA3())
                    {
                        const int offset = ranks[i] - x;
                        if(offset >= 0 && offset < static_cast<int>(BlockSize * NKey))
                        {
                            storage.ordered_block_keys[offset] = keys[i];
                        }
                    }
                    else
                    {
                        // No branching, writes to unused LDS memory space.
                        int offset = ranks[i] - x;
                        offset = rocprim::min(static_cast<unsigned int>(offset), BlockSize * NKey);
                        storage.ordered_block_keys[offset] = keys[i];
                    }
                }
            }

            ::rocprim::syncthreads();

            ROCPRIM_UNROLL
            for(unsigned int n = 0; n < NKey; ++n)
            {
                const unsigned int rank = x + n * BlockSize + flat_id;
                if(((ItemsPerThread % NKey == 0) && IsFull) || rank < valid_items)
                {
                    Key                key = storage.ordered_block_keys[rank - x];
                    const unsigned int digit
                        = key_codec::extract_digit(key, bit, current_radix_bits, decomposer);
                    key_codec::decode_inplace(key, decomposer);
                    const Offset global_offset        = storage.global_digit_offsets[digit];
                    keys_output[rank + global_offset] = key;
                    if constexpr(with_values)
                    {
                        digits[n + j * NKey] = digit;
                    }
                }
            }

            if constexpr(NKey != ItemsPerThread)
            {
                ::rocprim::syncthreads();
            }
        }

        // Gather and scatter values if necessary.
        if constexpr(with_values)
        {
            Value values[ItemsPerThread];
            if constexpr(IsFull)
            {
                if constexpr(load_warp_striped)
                {
                    block_load_direct_warp_striped(flat_id, values_input + block_offset, values);
                }
                else
                {
                    block_load_direct_blocked(flat_id, values_input + block_offset, values);
                }
            }
            else
            {
                if constexpr(load_warp_striped)
                {
                    block_load_direct_warp_striped(flat_id,
                                                   values_input + block_offset,
                                                   values,
                                                   valid_items);
                }
                else
                {
                    block_load_direct_blocked(flat_id,
                                              values_input + block_offset,
                                              values,
                                              valid_items);
                }
            }

            if constexpr(NKey == ItemsPerThread)
            {
                ::rocprim::syncthreads();
            }

            // And scatter the values to global memory.
            // Unrolling loop will result in bad vgpr usages.
            ROCPRIM_NO_UNROLL
            for(unsigned int j = 0, x = 0; j < rocprim::detail::ceiling_div(ItemsPerThread, NValue);
                ++j, x += (BlockSize * NValue))
            {
                ROCPRIM_UNROLL
                for(unsigned int i = 0; i < ItemsPerThread; ++i)
                {
                    // It only seems worse on gfx942 in some cases.
                    if(ROCPRIM_IS_CDNA3())
                    {
                        const int offset = ranks[i] - x;
                        if(offset >= 0 && offset < static_cast<int>(BlockSize * NValue))
                        {
                            storage.ordered_block_values[offset] = v_pack::create(values[i]);
                        }
                    }
                    else
                    {
                        // No branching, writes to unused LDS memory space.
                        int offset = ranks[i] - x;
                        offset
                            = rocprim::min(static_cast<unsigned int>(offset), BlockSize * NValue);
                        storage.ordered_block_values[offset] = v_pack::create(values[i]);
                    }
                }

                ::rocprim::syncthreads();

                ROCPRIM_UNROLL
                for(unsigned int n = 0; n < NValue; ++n)
                {
                    const unsigned int rank = x + n * BlockSize + flat_id;
                    if(((ItemsPerThread % NValue == 0) && IsFull) || rank < valid_items)
                    {
                        const Value  value = storage.ordered_block_values[rank - x].unpack();
                        const Offset global_offset
                            = storage.global_digit_offsets[digits[n + j * NValue]];
                        values_output[rank + global_offset] = value;
                    }
                }

                if constexpr(NValue != ItemsPerThread)
                {
                    ::rocprim::syncthreads();
                }
            }
        }

        // Update the global digit offset if we are batching
        const bool is_last_block = block_id == rocprim::detail::grid_size<0>() - 1;
        if(is_last_block)
        {
            ROCPRIM_UNROLL
            for(unsigned int i = 0; i < digits_per_thread; ++i)
            {
                const unsigned int digit = flat_id * digits_per_thread + i;
                if(radix_size % BlockSize == 0 || digit < radix_size)
                {
                    global_digit_offsets_out[digit] = storage.global_digit_offsets[digit]
                                                      + exclusive_digit_prefix[i] + digit_counts[i];
                }
            }
        }
    }
};

template<unsigned int               BlockSize,
         unsigned int               ItemsPerThread,
         unsigned int               RadixBits,
         bool                       Descending,
         block_radix_rank_algorithm RadixRankAlgorithm,
         arch::wavefront::target    TargetWaveSize,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Offset,
         class Decomposer,
         class BlockIdWrapper>
ROCPRIM_DEVICE ROCPRIM_FORCE_INLINE void
    onesweep_iteration(KeysInputIterator        keys_input,
                       KeysOutputIterator       keys_output,
                       ValuesInputIterator      values_input,
                       ValuesOutputIterator     values_output,
                       const unsigned int       size,
                       Offset*                  global_digit_offsets_in,
                       Offset*                  global_digit_offsets_out,
                       onesweep_lookback_state* lookback_states,
                       Decomposer               decomposer,
                       const unsigned int       bit,
                       const unsigned int       current_radix_bits,
                       const unsigned int       full_blocks,
                       BlockIdWrapper           ordered_bid)
{
    using key_type   = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type = typename std::iterator_traits<ValuesInputIterator>::value_type;

    using onesweep_iteration_helper_type = onesweep_iteration_helper<key_type,
                                                                     value_type,
                                                                     Offset,
                                                                     BlockSize,
                                                                     ItemsPerThread,
                                                                     RadixBits,
                                                                     Descending,
                                                                     RadixRankAlgorithm,
                                                                     TargetWaveSize,
                                                                     Decomposer,
                                                                     BlockIdWrapper>;

    ROCPRIM_SHARED_MEMORY typename onesweep_iteration_helper_type::storage_type storage;

    constexpr unsigned int items_per_block = BlockSize * ItemsPerThread;
    const unsigned int     thread_id       = ::rocprim::detail::block_thread_id<0>();
    const unsigned int     block_id        = ordered_bid.get(thread_id, storage.get().ordered_bid);

    if(block_id < full_blocks)
    {
        onesweep_iteration_helper_type{}.template onesweep<true>(keys_input,
                                                                 keys_output,
                                                                 values_input,
                                                                 values_output,
                                                                 global_digit_offsets_in,
                                                                 global_digit_offsets_out,
                                                                 lookback_states,
                                                                 decomposer,
                                                                 bit,
                                                                 current_radix_bits,
                                                                 items_per_block,
                                                                 storage.get().data,
                                                                 block_id);
    }
    else
    {
        const unsigned int valid_in_last_block = size - items_per_block * full_blocks;
        onesweep_iteration_helper_type{}.template onesweep<false>(keys_input,
                                                                  keys_output,
                                                                  values_input,
                                                                  values_output,
                                                                  global_digit_offsets_in,
                                                                  global_digit_offsets_out,
                                                                  lookback_states,
                                                                  decomposer,
                                                                  bit,
                                                                  current_radix_bits,
                                                                  valid_in_last_block,
                                                                  storage.get().data,
                                                                  block_id);
    }
}

} // end namespace detail

END_ROCPRIM_NAMESPACE

#endif // ROCPRIM_DEVICE_DETAIL_DEVICE_RADIX_SORT_HPP_
