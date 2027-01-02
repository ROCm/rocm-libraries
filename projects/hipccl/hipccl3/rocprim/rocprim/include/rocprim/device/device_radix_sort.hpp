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

#ifndef ROCPRIM_DEVICE_DEVICE_RADIX_SORT_HPP_
#define ROCPRIM_DEVICE_DEVICE_RADIX_SORT_HPP_

#include <iostream>
#include <iterator>
#include <type_traits>
#include <utility>

#include "../common.hpp"
#include "../config.hpp"
#include "../detail/temp_storage.hpp"
#include "../detail/various.hpp"

#include "../functional.hpp"
#include "../intrinsics.hpp"
#include "../types.hpp"

#include "../type_traits.hpp"
#include "config_types.hpp"
#include "detail/config/device_radix_sort_onesweep.hpp"
#include "detail/device_radix_sort.hpp"
#include "device_transform.hpp"
#include "rocprim/device/detail/ordered_block_id.hpp"
#include "specialization/device_radix_block_sort.hpp"
#include "specialization/device_radix_merge_sort.hpp"

/// \addtogroup devicemodule
/// @{

BEGIN_ROCPRIM_NAMESPACE

#ifndef DOXYGEN_SHOULD_SKIP_THIS // Do not document

namespace detail
{

template<class Tuple, size_t Index>
constexpr auto tuple_bit_size_impl()
    -> std::enable_if_t<Index == ::rocprim::tuple_size<Tuple>::value, size_t>
{
    return 0;
}

template<class Tuple, size_t Index>
constexpr auto tuple_bit_size_impl()
    -> std::enable_if_t<Index != ::rocprim::tuple_size<Tuple>::value, size_t>
{
    using element_t = std::decay_t<::rocprim::tuple_element_t<Index, Tuple>>;
    return 8 * sizeof(element_t) + tuple_bit_size_impl<Tuple, Index + 1>();
}

template<class Decomposer, class Key>
struct decomposer_max_bits
    : public std::integral_constant<
          unsigned int,
          tuple_bit_size_impl<std::decay_t<decltype(std::declval<Decomposer>()(
                                  std::declval<std::add_lvalue_reference_t<Key>>()))>,
                              0>()>
{};

template<class Size>
using offset_type_t = std::conditional_t<sizeof(Size) <= 4, unsigned int, size_t>;

template<class Config,
         bool Descending,
         class KeysInputIterator,
         class ValuesInputIterator,
         class Offset,
         class Decomposer>
hipError_t radix_sort_onesweep_global_offsets(KeysInputIterator keys_input,
                                              ValuesInputIterator,
                                              Offset*            global_digit_offsets,
                                              const Offset       size,
                                              const unsigned int digit_places,
                                              Decomposer         decomposer,
                                              const unsigned     begin_bit,
                                              const unsigned     end_bit,
                                              const hipStream_t  stream,
                                              const bool         debug_synchronous)
{
    using key_type   = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type = typename std::iterator_traits<ValuesInputIterator>::value_type;

    using Selector = radix_sort_onesweep_config_selector<key_type, value_type>;

    const target current_target(stream);

    const radix_sort_onesweep_config_params params = get_config<Selector>(Config{}, current_target);

    const unsigned int items_per_block
        = params.histogram.block_size * params.histogram.items_per_thread;

    const Offset blocks      = ::rocprim::detail::ceiling_div<Offset>(size, items_per_block);
    const Offset full_blocks = size % items_per_block == 0 ? blocks : blocks - 1;

    const unsigned int radix_size_per_place = 1u << params.radix_bits_per_place;
    const unsigned int places = ceiling_div(end_bit - begin_bit, params.radix_bits_per_place);
    const unsigned int bins   = radix_size_per_place * places;

    // Reset the histogram
    hipError_t error = hipMemsetAsync(global_digit_offsets, 0, sizeof(Offset) * bins, stream);
    if(error != hipSuccess)
        return error;

    std::chrono::steady_clock::time_point start;

    if(debug_synchronous)
    {
        std::cout << "blocks " << blocks << '\n';
        std::cout << "full_blocks " << full_blocks << '\n';
        start = std::chrono::steady_clock::now();
    }

    // Compute a histogram for each digit.
    auto onesweep_histograms_kernel = [=](auto target_config)
    {
        static constexpr radix_sort_onesweep_config_params params = decltype(target_config)::params;
        onesweep_histograms<params.histogram.block_size,
                            params.histogram.items_per_thread,
                            params.radix_bits_per_place,
                            Descending>(keys_input,
                                        global_digit_offsets,
                                        size,
                                        full_blocks,
                                        decomposer,
                                        begin_bit,
                                        end_bit);
    };

    ROCPRIM_RETURN_ON_ERROR(
        execute_launch_plan<Config, Selector, radix_sort_onesweep_histogram_config_static_selector>(
            current_target,
            onesweep_histograms_kernel,
            dim3(blocks),
            dim3(params.histogram.block_size),
            0,
            stream));
    ROCPRIM_DETAIL_HIP_SYNC_AND_RETURN_ON_ERROR("compute_global_digit_histograms", size, start);

    // Scan each histogram separately to get the final offsets.
    if(debug_synchronous)
    {
        start = std::chrono::steady_clock::now();
    }

    auto onesweep_scan_histograms_kernel = [=](auto target_config)
    {
        using TargetConfig                                        = decltype(target_config);
        static constexpr radix_sort_onesweep_config_params params = TargetConfig::params;
        onesweep_scan_histograms<params.histogram.block_size,
                                 params.radix_bits_per_place,
                                 TargetConfig::wavefront>(global_digit_offsets);
    };

    ROCPRIM_RETURN_ON_ERROR(
        execute_launch_plan<Config, Selector, radix_sort_onesweep_histogram_config_static_selector>(
            current_target,
            onesweep_scan_histograms_kernel,
            dim3(digit_places), // One block for every digit place.
            dim3(params.histogram.block_size),
            0,
            stream));

    ROCPRIM_DETAIL_HIP_SYNC_AND_RETURN_ON_ERROR("scan_global_digit_histograms", bins, start);
    return hipSuccess;
}

template<class Config,
         bool Descending,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Offset,
         class Decomposer,
         class BlockIdWrapper>
hipError_t radix_sort_onesweep_iteration(
    KeysInputIterator                                               keys_input,
    typename std::iterator_traits<KeysInputIterator>::value_type*   keys_tmp,
    KeysOutputIterator                                              keys_output,
    ValuesInputIterator                                             values_input,
    typename std::iterator_traits<ValuesInputIterator>::value_type* values_tmp,
    ValuesOutputIterator                                            values_output,
    const Offset                                                    size,
    Offset*                                                         global_digit_offsets_in,
    Offset*                                                         global_digit_offsets_out,
    onesweep_lookback_state*                                        lookback_states,
    const bool                                                      from_input,
    const bool                                                      to_output,
    Decomposer                                                      decomposer,
    const unsigned int                                              bit,
    const unsigned int                                              end_bit,
    BlockIdWrapper                                                  ordered_bid,
    const hipStream_t                                               stream,
    const bool                                                      debug_synchronous)
{
    using key_type   = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type = typename std::iterator_traits<ValuesInputIterator>::value_type;

    using Selector = radix_sort_onesweep_config_selector<key_type, value_type>;

    const target current_target(stream);

    const radix_sort_onesweep_config_params params = get_config<Selector>(Config{}, current_target);

    const unsigned int items_per_block = params.sort.block_size * params.sort.items_per_thread;
    const unsigned int current_radix_bits
        = ::rocprim::min(params.radix_bits_per_place, end_bit - bit);

    const unsigned int radix_size_per_place     = 1u << params.radix_bits_per_place;
    const unsigned int max_items_per_full_batch = 1u << 30;
    const unsigned int items_per_full_batch
        = max_items_per_full_batch - max_items_per_full_batch % items_per_block;

    const unsigned int batches = ceiling_div(size, items_per_full_batch);
    const unsigned int items_per_batch
        = static_cast<unsigned int>(::rocprim::min<size_t>(size, items_per_full_batch));

    for(Offset batch = 0; batch < batches; ++batch)
    {
        const Offset       offset     = batch * items_per_batch;
        const Offset       items_left = size - offset;
        const unsigned int current_batch_size
            = static_cast<unsigned int>(::rocprim::min<Offset>(items_left, items_per_batch));
        const unsigned int blocks
            = ::rocprim::detail::ceiling_div<Offset>(current_batch_size, items_per_block);
        const unsigned int full_blocks
            = current_batch_size % items_per_block == 0 ? blocks : blocks - 1;
        const unsigned int num_lookback_states = radix_size_per_place * blocks;

        // Reset lookback scan states to zero, indicating empty prefix.
        ROCPRIM_RETURN_ON_ERROR(
            hipMemsetAsync(lookback_states,
                           0,
                           sizeof(onesweep_lookback_state) * num_lookback_states,
                           stream));

        std::chrono::steady_clock::time_point start;
        if(debug_synchronous)
        {
            std::cout << "radix_bits " << params.radix_bits_per_place << '\n';
            std::cout << "items_per_block " << items_per_block << '\n';
            std::cout << "items_per_full_batch " << items_per_full_batch << '\n';
            std::cout << "bit " << bit << '\n';
            std::cout << "current_radix_bits " << current_radix_bits << '\n';
            std::cout << "batches " << batches << '\n';
            std::cout << "batch " << batch << '\n';
            std::cout << "items_left " << items_left << '\n';
            std::cout << "current_batch_size " << current_batch_size << '\n';
            std::cout << "offset " << offset << '\n';
            std::cout << "blocks " << blocks << '\n';
            std::cout << "full_blocks " << full_blocks << '\n';
            start = std::chrono::steady_clock::now();
        }

        ROCPRIM_RETURN_ON_ERROR(ordered_bid.reset_from_host(stream));

        auto launch_onesweep_iteration
            = [&](auto keys_in, auto keys_out, auto values_in, auto values_out)
        {
            auto onesweep_iteration_kernel = [=](auto target_config)
            {
                using TargetConfig                                        = decltype(target_config);
                static constexpr radix_sort_onesweep_config_params params = TargetConfig::params;
                static constexpr auto wavefront                           = TargetConfig::wavefront;

                onesweep_iteration<params.sort.block_size,
                                   params.sort.items_per_thread,
                                   params.radix_bits_per_place,
                                   Descending,
                                   params.radix_rank_algorithm,
                                   wavefront>(keys_in,
                                              keys_out,
                                              values_in,
                                              values_out,
                                              current_batch_size,
                                              global_digit_offsets_in,
                                              global_digit_offsets_out,
                                              lookback_states,
                                              decomposer,
                                              bit,
                                              current_radix_bits,
                                              full_blocks,
                                              ordered_bid);
            };
            return execute_launch_plan<Config,
                                       Selector,
                                       radix_sort_onesweep_sort_config_static_selector>(
                current_target,
                onesweep_iteration_kernel,
                dim3(blocks),
                dim3(params.sort.block_size),
                0,
                stream);
        };
        if(from_input && to_output)
        {
            ROCPRIM_RETURN_ON_ERROR(launch_onesweep_iteration(keys_input + offset,
                                                              keys_output,
                                                              values_input + offset,
                                                              values_output));
        }
        else if(from_input)
        {
            ROCPRIM_RETURN_ON_ERROR(launch_onesweep_iteration(keys_input + offset,
                                                              keys_tmp,
                                                              values_input + offset,
                                                              values_tmp));
        }
        else if(to_output)
        {
            ROCPRIM_RETURN_ON_ERROR(launch_onesweep_iteration(keys_tmp + offset,
                                                              keys_output,
                                                              values_tmp + offset,
                                                              values_output));
        }
        else
        {
            ROCPRIM_RETURN_ON_ERROR(launch_onesweep_iteration(keys_output + offset,
                                                              keys_tmp,
                                                              values_output + offset,
                                                              values_tmp));
        }
        ROCPRIM_DETAIL_HIP_SYNC_AND_RETURN_ON_ERROR("onesweep_iteration", size, start);

        std::swap(global_digit_offsets_in, global_digit_offsets_out);
    }
    return hipSuccess;
}

template<class Size>
struct radix_sort_onesweep_histogram_state
{
    using offset_type = offset_type_t<Size>;

    unsigned int radix_bits_per_place = 0;
    unsigned int places               = 0;
    unsigned int radix_size_per_place = 0;

    offset_type* global_digit_offsets = nullptr;
};

template<class Config,
         bool Descending,
         class KeysInputIterator,
         class ValuesInputIterator,
         class Size,
         class Decomposer>
hipError_t radix_sort_onesweep_histogram_impl(void*               temporary_storage,
                                              size_t&             storage_size,
                                              KeysInputIterator   keys_input,
                                              ValuesInputIterator values_input,
                                              const Size          size,
                                              Decomposer          decomposer,
                                              const unsigned int  begin_bit,
                                              const unsigned int  end_bit,
                                              const hipStream_t   stream,
                                              const bool          debug_synchronous,
                                              radix_sort_onesweep_histogram_state<Size>& state)
{
    using key_type    = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type  = typename std::iterator_traits<ValuesInputIterator>::value_type;
    using offset_type = offset_type_t<Size>;
    using Selector    = radix_sort_onesweep_config_selector<key_type, value_type>;

    const target current_target(stream);

    const radix_sort_onesweep_config_params params = get_config<Selector>(Config{}, current_target);

    state.radix_bits_per_place = params.radix_bits_per_place;
    state.places               = ceiling_div(end_bit - begin_bit, state.radix_bits_per_place);
    state.radix_size_per_place = 1u << state.radix_bits_per_place;

    const unsigned int bins = state.radix_size_per_place * state.places;

    offset_type* global_digit_offsets = nullptr;

    // Histogram temp storage: only global_digit_offsets[bins]
    ROCPRIM_RETURN_ON_ERROR(detail::temp_storage::partition(
        temporary_storage,
        storage_size,
        detail::temp_storage::make_linear_partition(
            detail::temp_storage::ptr_aligned_array(&global_digit_offsets, bins))));

    if(temporary_storage == nullptr || size == 0)
    {
        return hipSuccess;
    }

    state.global_digit_offsets = global_digit_offsets;

    if(debug_synchronous)
    {
        std::cout << "radix_bits_per_place " << state.radix_bits_per_place << "\n";
        std::cout << "radix_size_per_place " << state.radix_size_per_place << "\n";
        std::cout << "places " << state.places << "\n";
        std::cout << "bins " << bins << "\n";
        ROCPRIM_RETURN_ON_ERROR(hipStreamSynchronize(stream));
    }

    return radix_sort_onesweep_global_offsets<Config, Descending>(keys_input,
                                                                  values_input,
                                                                  state.global_digit_offsets,
                                                                  static_cast<offset_type>(size),
                                                                  state.places,
                                                                  decomposer,
                                                                  begin_bit,
                                                                  end_bit,
                                                                  stream,
                                                                  debug_synchronous);
}

template<class Config,
         bool Descending,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Decomposer>
hipError_t radix_sort_onesweep_iteration_impl(
    void*                                                           temporary_storage,
    size_t&                                                         storage_size,
    KeysInputIterator                                               keys_input,
    typename std::iterator_traits<KeysInputIterator>::value_type*   keys_tmp,
    KeysOutputIterator                                              keys_output,
    ValuesInputIterator                                             values_input,
    typename std::iterator_traits<ValuesInputIterator>::value_type* values_tmp,
    ValuesOutputIterator                                            values_output,
    const Size                                                      size,
    bool&                                                           is_result_in_output,
    const radix_sort_onesweep_histogram_state<Size>&                hist_state,
    Decomposer                                                      decomposer,
    const unsigned int                                              begin_bit,
    const unsigned int                                              end_bit,
    const hipStream_t                                               stream,
    const bool                                                      no_allocate_tmp_buffer,
    const bool                                                      debug_synchronous)
{
    using key_type    = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type  = typename std::iterator_traits<ValuesInputIterator>::value_type;
    using offset_type = offset_type_t<Size>;

    using Selector = radix_sort_onesweep_config_selector<key_type, value_type>;

    target_arch arch;
    ROCPRIM_RETURN_ON_ERROR(host_target_arch(stream, arch));
    gpu g;
    ROCPRIM_RETURN_ON_ERROR(host_target_gpu(stream, g));
    const target current_target(arch, g);

    const radix_sort_onesweep_config_params params = get_config<Selector>(Config{}, current_target);

    const unsigned int sort_items_per_block = params.sort.block_size * params.sort.items_per_thread;

    constexpr unsigned int max_items_per_full_batch = 1u << 30;

    const unsigned int items_per_full_batch
        = max_items_per_full_batch - (max_items_per_full_batch % sort_items_per_block);

    const unsigned int items_per_batch
        = static_cast<unsigned int>(::rocprim::min<size_t>(size, items_per_full_batch));

    const unsigned int num_lookback_states
        = hist_state.radix_size_per_place * ceiling_div(items_per_batch, sort_items_per_block);

    constexpr bool with_values = !std::is_same<value_type, ::rocprim::empty_type>::value;

    bool use_atomic_block_id;
    ROCPRIM_RETURN_ON_ERROR(check_if_using_atomic_block_id(stream, use_atomic_block_id));
    const auto use_atomic_block_id_variant
        = ::rocprim::detail::constexpr_value_variant<bool, false, true>::create(
            use_atomic_block_id);

    return std::visit(
        [&](auto use_atomic_block_id_constexpr) -> hipError_t
        {
            using ordered_bid_type = block_id_wrapper<unsigned int, use_atomic_block_id_constexpr>;

            offset_type*                        global_digit_offsets_tmp;
            onesweep_lookback_state*            lookback_states;
            key_type*                           keys_tmp_storage;
            value_type*                         values_tmp_storage;
            typename ordered_bid_type::id_type* ordered_bid_storage;

            ROCPRIM_RETURN_ON_ERROR(detail::temp_storage::partition(
                temporary_storage,
                storage_size,
                detail::temp_storage::make_linear_partition(
                    detail::temp_storage::ptr_aligned_array(&global_digit_offsets_tmp,
                                                            hist_state.radix_size_per_place),
                    detail::temp_storage::ptr_aligned_array(&lookback_states, num_lookback_states),
                    detail::temp_storage::ptr_aligned_array(&keys_tmp_storage,
                                                            !no_allocate_tmp_buffer ? size : 0),
                    detail::temp_storage::ptr_aligned_array(
                        &values_tmp_storage,
                        !no_allocate_tmp_buffer && with_values ? size : 0),
                    detail::temp_storage::make_partition(
                        &ordered_bid_storage,
                        ordered_bid_type::get_temp_storage_layout()))));

            if(temporary_storage == nullptr || size == 0)
            {
                return hipSuccess;
            }

            if(debug_synchronous)
            {
                std::cout << "radix_size " << hist_state.radix_size_per_place << '\n';
                std::cout << "digit_places " << hist_state.places << '\n';
                std::cout << "num_lookback_states " << num_lookback_states << '\n';
                std::cout << "sort_items_per_block " << sort_items_per_block << '\n';
                ROCPRIM_RETURN_ON_ERROR(hipStreamSynchronize(stream));
            }

            auto ordered_bid = ordered_bid_type::create(ordered_bid_storage);

            if(!no_allocate_tmp_buffer)
            {
                keys_tmp   = keys_tmp_storage;
                values_tmp = values_tmp_storage;
            }

            // Copy input keys and values if necessary (in-place sorting: input and output iterators are equal).
            bool to_output  = no_allocate_tmp_buffer || (hist_state.places - 1) % 2 == 0;
            bool from_input = true;

            if(!no_allocate_tmp_buffer && to_output)
            {
                const bool keys_alias
                    = ::rocprim::detail::can_iterators_alias(keys_input, keys_output, size);
                const bool values_alias
                    = with_values
                      && ::rocprim::detail::can_iterators_alias(values_input, values_output, size);

                if(keys_alias || values_alias)
                {
                    ROCPRIM_RETURN_ON_ERROR(::rocprim::transform(keys_input,
                                                                 keys_tmp,
                                                                 size,
                                                                 ::rocprim::identity<key_type>(),
                                                                 stream,
                                                                 debug_synchronous));
                    if(with_values)
                    {
                        ROCPRIM_RETURN_ON_ERROR(
                            ::rocprim::transform(values_input,
                                                 values_tmp,
                                                 size,
                                                 ::rocprim::identity<value_type>(),
                                                 stream,
                                                 debug_synchronous));
                    }
                    from_input = false;
                }
            }

            // Place loop: consume hist_state.global_digit_offsets
            for(unsigned bit = begin_bit, place = 0; bit < end_bit;
                bit += hist_state.radix_bits_per_place, ++place)
            {
                ROCPRIM_RETURN_ON_ERROR(radix_sort_onesweep_iteration<Config, Descending>(
                    keys_input,
                    keys_tmp,
                    keys_output,
                    values_input,
                    values_tmp,
                    values_output,
                    static_cast<offset_type>(size),
                    hist_state.global_digit_offsets + place * hist_state.radix_size_per_place,
                    global_digit_offsets_tmp,
                    lookback_states,
                    from_input,
                    to_output,
                    decomposer,
                    bit,
                    end_bit,
                    ordered_bid,
                    stream,
                    debug_synchronous));

                is_result_in_output = to_output;
                from_input          = false;
                to_output           = !to_output;
            }

            return hipSuccess;
        },
        use_atomic_block_id_variant);
}

template<class Config,
         bool Descending,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Decomposer>
hipError_t radix_sort_onesweep_impl(
    void*                                                           temporary_storage,
    size_t&                                                         storage_size,
    KeysInputIterator                                               keys_input,
    typename std::iterator_traits<KeysInputIterator>::value_type*   keys_tmp,
    KeysOutputIterator                                              keys_output,
    ValuesInputIterator                                             values_input,
    typename std::iterator_traits<ValuesInputIterator>::value_type* values_tmp,
    ValuesOutputIterator                                            values_output,
    const Size                                                      size,
    bool&                                                           is_result_in_output,
    Decomposer                                                      decomposer,
    const unsigned int                                              begin_bit,
    const unsigned int                                              end_bit,
    const hipStream_t                                               stream,
    const bool                                                      no_allocate_tmp_buffer,
    const bool                                                      debug_synchronous)
{
    radix_sort_onesweep_histogram_state<Size> hist;

    // Query sizes independently
    size_t hist_storage_bytes = 0;
    size_t iter_storage_bytes = 0;

    ROCPRIM_RETURN_ON_ERROR(
        radix_sort_onesweep_histogram_impl<Config, Descending>(nullptr,
                                                               hist_storage_bytes,
                                                               keys_input,
                                                               values_input,
                                                               size,
                                                               decomposer,
                                                               begin_bit,
                                                               end_bit,
                                                               stream,
                                                               debug_synchronous,
                                                               hist));

    bool dummy_is_result = false;
    ROCPRIM_RETURN_ON_ERROR(
        radix_sort_onesweep_iteration_impl<Config, Descending>(nullptr,
                                                               iter_storage_bytes,
                                                               keys_input,
                                                               keys_tmp,
                                                               keys_output,
                                                               values_input,
                                                               values_tmp,
                                                               values_output,
                                                               size,
                                                               dummy_is_result,
                                                               hist,
                                                               decomposer,
                                                               begin_bit,
                                                               end_bit,
                                                               stream,
                                                               no_allocate_tmp_buffer,
                                                               debug_synchronous));

    // Create partition descriptors.
    void* hist_tmp = nullptr;
    void* iter_tmp = nullptr;

    auto split_layout = detail::temp_storage::make_linear_partition(
        detail::temp_storage::make_partition(&hist_tmp, hist_storage_bytes),
        detail::temp_storage::make_partition(&iter_tmp, iter_storage_bytes));

    // Calculate total size including necessary padding.
    // Passing nullptr updates storage_size to the actual required size with alignment.
    ROCPRIM_RETURN_ON_ERROR(detail::temp_storage::partition(nullptr, storage_size, split_layout));

    if(temporary_storage == nullptr || size == 0)
    {
        return hipSuccess;
    }

    // Using the calculated layout to partition storage on the actual buffer.
    ROCPRIM_RETURN_ON_ERROR(
        detail::temp_storage::partition(temporary_storage, storage_size, split_layout));

    // Run parts
    ROCPRIM_RETURN_ON_ERROR(
        radix_sort_onesweep_histogram_impl<Config, Descending>(hist_tmp,
                                                               hist_storage_bytes,
                                                               keys_input,
                                                               values_input,
                                                               size,
                                                               decomposer,
                                                               begin_bit,
                                                               end_bit,
                                                               stream,
                                                               debug_synchronous,
                                                               hist));

    return radix_sort_onesweep_iteration_impl<Config, Descending>(iter_tmp,
                                                                  iter_storage_bytes,
                                                                  keys_input,
                                                                  keys_tmp,
                                                                  keys_output,
                                                                  values_input,
                                                                  values_tmp,
                                                                  values_output,
                                                                  size,
                                                                  is_result_in_output,
                                                                  hist,
                                                                  decomposer,
                                                                  begin_bit,
                                                                  end_bit,
                                                                  stream,
                                                                  no_allocate_tmp_buffer,
                                                                  debug_synchronous);
}

template<class Config,
         bool Descending,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Decomposer>
hipError_t
    radix_sort_impl(void*                                                         temporary_storage,
                    size_t&                                                       storage_size,
                    KeysInputIterator                                             keys_input,
                    typename std::iterator_traits<KeysInputIterator>::value_type* keys_tmp,
                    KeysOutputIterator                                            keys_output,
                    ValuesInputIterator                                           values_input,
                    typename std::iterator_traits<ValuesInputIterator>::value_type* values_tmp,
                    ValuesOutputIterator                                            values_output,
                    Size                                                            size,
                    bool&        is_result_in_output,
                    Decomposer   decomposer,
                    unsigned int begin_bit,
                    unsigned int end_bit,
                    hipStream_t  stream,
                    bool         no_allocate_tmp_buffer,
                    bool         debug_synchronous)
{
    using key_type   = typename std::iterator_traits<KeysInputIterator>::value_type;
    using value_type = typename std::iterator_traits<ValuesInputIterator>::value_type;

    static_assert(
        std::is_same<key_type,
                     typename std::iterator_traits<KeysOutputIterator>::value_type>::value,
        "KeysInputIterator and KeysOutputIterator must have the same value_type");
    static_assert(
        std::is_same<value_type,
                     typename std::iterator_traits<ValuesOutputIterator>::value_type>::value,
        "ValuesInputIterator and ValuesOutputIterator must have the same value_type");

    constexpr bool is_default_config = std::is_same<Config, default_config>::value;
    // if config is not custom, provide default value for merge sort limit
    constexpr size_t merge_sort_limit
        = std::conditional<is_default_config, radix_sort_config<>, Config>::type::merge_sort_limit;

    // Instantiate single sort config to find the threshold that determines which algorithm is used.

    // In the case that the user provides no custom config for the single sort,
    // instead of using the autotuned merge_sort_block_sort_config, use a hard-coded config that
    // significantly improves performance in the case that only a single block is launched.
    // Higher performance is achieved by increasing compute unit utilization.
    // Use <256u, 4u>, unless smaller is needed to not exceed shared memory maximum.
    constexpr bool use_default_small_block_sort
        = is_default_config
          || std::is_same<typename Config::single_sort_config, default_config>::value;
    constexpr auto default_radix_sort_block_sort_config
        = radix_sort_block_sort_config_params_base<key_type, value_type>();
    using default_block_sort_config
        = kernel_config<rocprim::min(256u, default_radix_sort_block_sort_config.block_size),
                        rocprim::min(4u, default_radix_sort_block_sort_config.items_per_thread)>;
    using block_sort_config = typename std::conditional<use_default_small_block_sort,
                                                        default_block_sort_config,
                                                        typename Config::single_sort_config>::type;
    bool using_spirv        = false;
#if defined(ROCPRIM_TARGET_SPIRV)
    using_spirv = true;
#endif
    if constexpr(::rocprim::is_signed<Size>::value)
    {
        if(size < 0)
        {
            return hipErrorInvalidValue;
        }
    }
    unsigned int single_sort_items_per_block
        = block_sort_config::block_size * block_sort_config::items_per_thread;
    if(size <= static_cast<decltype(size)>(single_sort_items_per_block))
    {
        if(temporary_storage == nullptr)
        {
            storage_size = ::rocprim::detail::align_size(1);
            return hipSuccess;
        }

        if(size == 0u)
        {
            is_result_in_output = true;
            return hipSuccess;
        }
        is_result_in_output = true;
        // block_sort_config is never default_config
        return radix_sort_block_sort<block_sort_config, Descending>(keys_input,
                                                                    keys_output,
                                                                    values_input,
                                                                    values_output,
                                                                    static_cast<unsigned int>(size),
                                                                    single_sort_items_per_block,
                                                                    decomposer,
                                                                    begin_bit,
                                                                    end_bit,
                                                                    stream,
                                                                    debug_synchronous);
    }
    // For sizeof(key_type) <= 2, onesweep is 2x/3x faster (also with values) when
    // input_size > 100K, so don't use radix_sort_merge_sort then.
    else if(static_cast<size_t>(size) <= merge_sort_limit && (sizeof(key_type) > 2 || size < 100000)
            && !using_spirv)
    {
        is_result_in_output = true;
        // note: Config::merge_sort_config may be default_config
        using merge_sort_config = typename Config::merge_sort_config;
        return radix_sort_merge_impl<merge_sort_config, Descending>(temporary_storage,
                                                                    storage_size,
                                                                    keys_input,
                                                                    keys_tmp,
                                                                    keys_output,
                                                                    values_input,
                                                                    values_tmp,
                                                                    values_output,
                                                                    static_cast<unsigned int>(size),
                                                                    decomposer,
                                                                    begin_bit,
                                                                    end_bit,
                                                                    stream,
                                                                    no_allocate_tmp_buffer,
                                                                    debug_synchronous);
    }
    else
    {
        // note: Config::onesweep_config may be default_config
        using onesweep_config = typename Config::onesweep_config;
        return radix_sort_onesweep_impl<onesweep_config, Descending>(temporary_storage,
                                                                     storage_size,
                                                                     keys_input,
                                                                     keys_tmp,
                                                                     keys_output,
                                                                     values_input,
                                                                     values_tmp,
                                                                     values_output,
                                                                     size,
                                                                     is_result_in_output,
                                                                     decomposer,
                                                                     begin_bit,
                                                                     end_bit,
                                                                     stream,
                                                                     no_allocate_tmp_buffer,
                                                                     debug_synchronous);
    }
}

} // end namespace detail

#endif // DOXYGEN_SHOULD_SKIP_THIS

/// \brief Parallel ascending radix sort primitive for device level.
///
/// \p radix_sort_keys function performs a device-wide radix sort
/// of keys. Function sorts input keys in ascending order.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) must be
/// an arithmetic type (that is, an integral type or a floating-point type).
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_keys is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed on an array of
/// \p float values.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;      // e.g., 8
/// float * input;          // e.g., [0.6, 0.3, 0.65, 0.4, 0.2, 0.08, 1, 0.7]
/// float * output;         // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size
/// );
/// // keys_output: [0.08, 0.2, 0.3, 0.4, 0.6, 0.65, 0.7, 1]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
hipError_t radix_sort_keys(void*              temporary_storage,
                           size_t&            storage_size,
                           KeysInputIterator  keys_input,
                           KeysOutputIterator keys_output,
                           Size               size,
                           unsigned int       begin_bit         = 0,
                           unsigned int       end_bit           = 8 * sizeof(Key),
                           hipStream_t        stream            = 0,
                           bool               debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        ignored;
    return detail::radix_sort_impl<Config, false>(temporary_storage,
                                                  storage_size,
                                                  keys_input,
                                                  nullptr,
                                                  keys_output,
                                                  values,
                                                  nullptr,
                                                  values,
                                                  size,
                                                  ignored,
                                                  identity_decomposer{},
                                                  begin_bit,
                                                  end_bit,
                                                  stream,
                                                  false,
                                                  debug_synchronous);
}

/// \brief Parallel ascending radix sort primitive for device level.
///
/// \p radix_sort_keys function performs a device-wide radix sort
/// of keys. Function sorts input keys in ascending order.
///
/// \par Overview
/// * The contents of both buffers of \p keys may be altered by the sorting function.
/// * \p current() of \p keys is used as the input.
/// * The function will update \p current() of \p keys to point to the buffer
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type must be an arithmetic type (that is, an integral type or a floating-point
/// type).
/// * Buffers of \p keys must have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_keys is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed on an array of
/// \p float values.
///
/// The full example is [on GitHub](https://github.com/ROCm/rocm-libraries/tree/develop/projects/rocprim/example/rocprim/device/example_device_radix_sort.cpp).
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;  // e.g., 8
/// float * input;      // e.g., [0.6, 0.3, 0.65, 0.4, 0.2, 0.08, 1, 0.7]
/// float * tmp;        // empty array of 8 elements
/// // Create double-buffer
/// rocprim::double_buffer<float> keys(input, tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size
/// );
/// // keys.current(): [0.08, 0.2, 0.3, 0.4, 0.6, 0.65, 0.7, 1]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Size>
hipError_t radix_sort_keys(void*               temporary_storage,
                           size_t&             storage_size,
                           double_buffer<Key>& keys,
                           Size                size,
                           unsigned int        begin_bit         = 0,
                           unsigned int        end_bit           = 8 * sizeof(Key),
                           hipStream_t         stream            = 0,
                           bool                debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        is_result_in_output;
    hipError_t  error = detail::radix_sort_impl<Config, false>(temporary_storage,
                                                              storage_size,
                                                              keys.current(),
                                                              keys.current(),
                                                              keys.alternate(),
                                                              values,
                                                              values,
                                                              values,
                                                              size,
                                                              is_result_in_output,
                                                              identity_decomposer{},
                                                              begin_bit,
                                                              end_bit,
                                                              stream,
                                                              true,
                                                              debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
    }
    return error;
}

/// \brief Parallel ascending radix sort primitive for device level.
///
/// \p radix_sort_keys function performs a device-wide radix sort
/// of keys. Function sorts input keys in ascending order.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_keys is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator Random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator Random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size Integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit index of the first (least significant) bit used in
/// key comparison.
/// \param [in] end_bit past-the-end index (most significant) bit used in
/// key comparison.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;      // e.g., 8
/// custom_type * input;    // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * output;   // empty array of 8 elements
///
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 96;
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys_output: [{-3, 0.3}, {-1, 0.7}, {0, 0.2}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {11, 0.08}, {11, 1.0}]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_keys(void*              temporary_storage,
                     size_t&            storage_size,
                     KeysInputIterator  keys_input,
                     KeysOutputIterator keys_output,
                     Size               size,
                     Decomposer         decomposer,
                     unsigned int       begin_bit,
                     unsigned int       end_bit,
                     hipStream_t        stream            = 0,
                     bool               debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        ignored;
    return detail::radix_sort_impl<Config, false>(temporary_storage,
                                                  storage_size,
                                                  keys_input,
                                                  nullptr,
                                                  keys_output,
                                                  values,
                                                  nullptr,
                                                  values,
                                                  size,
                                                  ignored,
                                                  decomposer,
                                                  begin_bit,
                                                  end_bit,
                                                  stream,
                                                  false,
                                                  debug_synchronous);
}

/// \brief Parallel ascending radix sort primitive for device level.
///
/// \p radix_sort_keys function performs a device-wide radix sort
/// of keys. Function sorts input keys in ascending order.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_keys is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator Random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator Random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size Integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;      // e.g., 8
/// custom_type * input;    // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * output;   // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}
/// );
/// // keys_output: [{-3, 0.3}, {-1, 0.7}, {0, 0.2}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {11, 0.08}, {11, 1.0}]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_keys(void*              temporary_storage,
                     size_t&            storage_size,
                     KeysInputIterator  keys_input,
                     KeysOutputIterator keys_output,
                     Size               size,
                     Decomposer         decomposer,
                     hipStream_t        stream            = 0,
                     bool               debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        ignored;
    return detail::radix_sort_impl<Config, false>(
        temporary_storage,
        storage_size,
        keys_input,
        nullptr,
        keys_output,
        values,
        nullptr,
        values,
        size,
        ignored,
        decomposer,
        0,
        detail::decomposer_max_bits<Decomposer, Key>::value,
        stream,
        false,
        debug_synchronous);
}

/// \brief Parallel ascending radix sort primitive for device level.
///
/// \p radix_sort_keys function performs a device-wide radix sort
/// of keys. Function sorts input keys in ascending order.
///
/// \par Overview
/// * The contents of both buffers of \p keys may be altered by the sorting function.
/// * \p current() of \p keys is used as the input.
/// * The function will update \p current() of \p keys to point to the buffer
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_keys is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit index of the first (least significant) bit used in
/// key comparison.
/// \param [in] end_bit past-the-end index (most significant) bit used in
/// key comparison.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 96;
/// size_t input_size;   // e.g., 8
/// custom_type * input; // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * tmp;   // empty array of 8 elements
/// // Create double-buffer
/// rocprim::double_buffer<custom_type> keys(input, tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys.current(): [{-3, 0.3}, {-1, 0.7}, {0, 0.2}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {11, 0.08}, {11, 1.0}]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Size, class Decomposer>
auto radix_sort_keys(void*               temporary_storage,
                     size_t&             storage_size,
                     double_buffer<Key>& keys,
                     Size                size,
                     Decomposer          decomposer,
                     unsigned int        begin_bit,
                     unsigned int        end_bit,
                     hipStream_t         stream            = 0,
                     bool                debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        is_result_in_output;
    hipError_t  error = detail::radix_sort_impl<Config, false>(temporary_storage,
                                                              storage_size,
                                                              keys.current(),
                                                              keys.current(),
                                                              keys.alternate(),
                                                              values,
                                                              values,
                                                              values,
                                                              size,
                                                              is_result_in_output,
                                                              decomposer,
                                                              begin_bit,
                                                              end_bit,
                                                              stream,
                                                              true,
                                                              debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
    }
    return error;
}

/// \brief Parallel ascending radix sort primitive for device level.
///
/// \p radix_sort_keys function performs a device-wide radix sort
/// of keys. Function sorts input keys in ascending order.
///
/// \par Overview
/// * The contents of both buffers of \p keys may be altered by the sorting function.
/// * \p current() of \p keys is used as the input.
/// * The function will update \p current() of \p keys to point to the buffer
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_keys is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;   // e.g., 8
/// custom_type * input; // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * tmp;   // empty array of 8 elements
/// // Create double-buffer
/// rocprim::double_buffer<custom_type> keys(input, tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}
/// );
/// // keys.current(): [{-3, 0.3}, {-1, 0.7}, {0, 0.2}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {11, 0.08}, {11, 1.0}]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Size, class Decomposer>
auto radix_sort_keys(void*               temporary_storage,
                     size_t&             storage_size,
                     double_buffer<Key>& keys,
                     Size                size,
                     Decomposer          decomposer,
                     hipStream_t         stream            = 0,
                     bool                debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        is_result_in_output;
    hipError_t  error = detail::radix_sort_impl<Config, false>(
        temporary_storage,
        storage_size,
        keys.current(),
        keys.current(),
        keys.alternate(),
        values,
        values,
        values,
        size,
        is_result_in_output,
        decomposer,
        0,
        detail::decomposer_max_bits<Decomposer, Key>::value,
        stream,
        true,
        debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
    }
    return error;
}

/// \brief Parallel descending radix sort primitive for device level.
///
/// \p radix_sort_keys_desc function performs a device-wide radix sort
/// of keys. Function sorts input keys in descending order.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) must be
/// an arithmetic type (that is, an integral type or a floating-point type).
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_keys_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed on an array of
/// integer values.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;    // e.g., 8
/// int * input;          // e.g., [6, 3, 5, 4, 2, 8, 1, 7]
/// int * output;         // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size
/// );
/// // keys_output: [8, 7, 6, 5, 4, 3, 2, 1]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type>

hipError_t radix_sort_keys_desc(void*              temporary_storage,
                                size_t&            storage_size,
                                KeysInputIterator  keys_input,
                                KeysOutputIterator keys_output,
                                Size               size,
                                unsigned int       begin_bit         = 0,
                                unsigned int       end_bit           = 8 * sizeof(Key),
                                hipStream_t        stream            = 0,
                                bool               debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        ignored;
    return detail::radix_sort_impl<Config, true>(temporary_storage,
                                                 storage_size,
                                                 keys_input,
                                                 nullptr,
                                                 keys_output,
                                                 values,
                                                 nullptr,
                                                 values,
                                                 size,
                                                 ignored,
                                                 identity_decomposer{},
                                                 begin_bit,
                                                 end_bit,
                                                 stream,
                                                 false,
                                                 debug_synchronous);
}

/// \brief Parallel descending radix sort primitive for device level.
///
/// \p radix_sort_keys_desc function performs a device-wide radix sort
/// of keys. Function sorts input keys in descending order.
///
/// \par Overview
/// * The contents of both buffers of \p keys may be altered by the sorting function.
/// * \p current() of \p keys is used as the input.
/// * The function will update \p current() of \p keys to point to the buffer
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type must be an arithmetic type (that is, an integral type or a floating-point
/// type).
/// * Buffers of \p keys must have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_keys_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed on an array of
/// integer values.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;  // e.g., 8
/// int * input;        // e.g., [6, 3, 5, 4, 2, 8, 1, 7]
/// int * tmp;          // empty array of 8 elements
/// // Create double-buffer
/// rocprim::double_buffer<int> keys(input, tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size
/// );
/// // keys.current(): [8, 7, 6, 5, 4, 3, 2, 1]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Size>
hipError_t radix_sort_keys_desc(void*               temporary_storage,
                                size_t&             storage_size,
                                double_buffer<Key>& keys,
                                Size                size,
                                unsigned int        begin_bit         = 0,
                                unsigned int        end_bit           = 8 * sizeof(Key),
                                hipStream_t         stream            = 0,
                                bool                debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        is_result_in_output;
    hipError_t  error = detail::radix_sort_impl<Config, true>(temporary_storage,
                                                             storage_size,
                                                             keys.current(),
                                                             keys.current(),
                                                             keys.alternate(),
                                                             values,
                                                             values,
                                                             values,
                                                             size,
                                                             is_result_in_output,
                                                             identity_decomposer{},
                                                             begin_bit,
                                                             end_bit,
                                                             stream,
                                                             true,
                                                             debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
    }
    return error;
}

/// \brief Parallel descending radix sort primitive for device level.
///
/// \p radix_sort_keys_desc function performs a device-wide radix sort
/// of keys. Function sorts input keys in descending order.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_keys_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit index of the first (least significant) bit used in
/// key comparison.
/// \param [in] end_bit past-the-end index (most significant) bit used in
/// key comparison.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 96;
/// size_t input_size;      // e.g., 8
/// custom_type * input;    // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * output;   // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys_output: [{11, 1.0}, {11, 0.08}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.2}, {-1, 0.7}, {-3, 0.3},]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_keys_desc(void*              temporary_storage,
                          size_t&            storage_size,
                          KeysInputIterator  keys_input,
                          KeysOutputIterator keys_output,
                          Size               size,
                          Decomposer         decomposer,
                          unsigned int       begin_bit,
                          unsigned int       end_bit,
                          hipStream_t        stream            = 0,
                          bool               debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        ignored;
    return detail::radix_sort_impl<Config, true>(temporary_storage,
                                                 storage_size,
                                                 keys_input,
                                                 nullptr,
                                                 keys_output,
                                                 values,
                                                 nullptr,
                                                 values,
                                                 size,
                                                 ignored,
                                                 decomposer,
                                                 begin_bit,
                                                 end_bit,
                                                 stream,
                                                 false,
                                                 debug_synchronous);
}

/// \brief Parallel descending radix sort primitive for device level.
///
/// \p radix_sort_keys_desc function performs a device-wide radix sort
/// of keys. Function sorts input keys in descending order.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_keys_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;      // e.g., 8
/// custom_type * input;    // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * output;   // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     input, output, input_size, custom_type_decomposer{}
/// );
/// // keys_output: [{11, 1.0}, {11, 0.08}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.2}, {-1, 0.7}, {-3, 0.3},]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_keys_desc(void*              temporary_storage,
                          size_t&            storage_size,
                          KeysInputIterator  keys_input,
                          KeysOutputIterator keys_output,
                          Size               size,
                          Decomposer         decomposer,
                          hipStream_t        stream            = 0,
                          bool               debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        ignored;
    return detail::radix_sort_impl<Config, true>(
        temporary_storage,
        storage_size,
        keys_input,
        nullptr,
        keys_output,
        values,
        nullptr,
        values,
        size,
        ignored,
        decomposer,
        0,
        detail::decomposer_max_bits<Decomposer, Key>::value,
        stream,
        false,
        debug_synchronous);
}

/// \brief Parallel descending radix sort primitive for device level.
///
/// \p radix_sort_keys_desc function performs a device-wide radix sort
/// of keys. Function sorts input keys in descending order.
///
/// \par Overview
/// * The contents of both buffers of \p keys may be altered by the sorting function.
/// * \p current() of \p keys is used as the input.
/// * The function will update \p current() of \p keys to point to the buffer
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_keys_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Defaults to `0`.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Defaults to the size of the decomposed tuple's bit range.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 96;
/// size_t input_size;   // e.g., 8
/// custom_type * input; // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * tmp;   // empty array of 8 elements
/// // Create double-buffer
/// rocprim::double_buffer<custom_type> keys(input, tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}
/// );
/// // keys.current(): [{11, 1.0}, {11, 0.08}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.2}, {-1, 0.7}, {-3, 0.3},]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Size, class Decomposer>
auto radix_sort_keys_desc(void*               temporary_storage,
                          size_t&             storage_size,
                          double_buffer<Key>& keys,
                          Size                size,
                          Decomposer          decomposer,
                          unsigned int        begin_bit,
                          unsigned int        end_bit,
                          hipStream_t         stream            = 0,
                          bool                debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        is_result_in_output;
    hipError_t  error = detail::radix_sort_impl<Config, true>(temporary_storage,
                                                             storage_size,
                                                             keys.current(),
                                                             keys.current(),
                                                             keys.alternate(),
                                                             values,
                                                             values,
                                                             values,
                                                             size,
                                                             is_result_in_output,
                                                             decomposer,
                                                             begin_bit,
                                                             end_bit,
                                                             stream,
                                                             true,
                                                             debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
    }
    return error;
}

/// \brief Parallel descending radix sort primitive for device level.
///
/// \p radix_sort_keys_desc function performs a device-wide radix sort
/// of keys. Function sorts input keys in descending order.
///
/// \par Overview
/// * The contents of both buffers of \p keys may be altered by the sorting function.
/// * \p current() of \p keys is used as the input.
/// * The function will update \p current() of \p keys to point to the buffer
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_keys_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed on an array of
/// values of a custom type, using a custom decomposer.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;   // e.g., 8
/// custom_type * input; // e.g., [{2, 0.6}, {-3, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1}, {-1, 0.7}]
/// custom_type * tmp;   // empty array of 8 elements
/// // Create double-buffer
/// rocprim::double_buffer<custom_type> keys(input, tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_keys_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, input_size, custom_type_decomposer{}
/// );
/// // keys.current(): [{11, 1.0}, {11, 0.08}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.2}, {-1, 0.7}, {-3, 0.3},]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Size, class Decomposer>
auto radix_sort_keys_desc(void*               temporary_storage,
                          size_t&             storage_size,
                          double_buffer<Key>& keys,
                          Size                size,
                          Decomposer          decomposer,
                          hipStream_t         stream            = 0,
                          bool                debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    empty_type* values = nullptr;
    bool        is_result_in_output;
    hipError_t  error
        = detail::radix_sort_impl<Config, true>(temporary_storage,
                                                storage_size,
                                                keys.current(),
                                                keys.current(),
                                                keys.alternate(),
                                                values,
                                                values,
                                                values,
                                                size,
                                                is_result_in_output,
                                                decomposer,
                                                0,
                                                detail::decomposer_max_bits<Decomposer, Key>::value,
                                                stream,
                                                true,
                                                debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
    }
    return error;
}

/// \brief Parallel ascending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in ascending order of keys.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) must be
/// an arithmetic type (that is, an integral type or a floating-point type).
/// * Ranges specified by \p keys_input, \p keys_output, \p values_input and \p values_output must
/// have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_pairs is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam ValuesInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam ValuesOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] values_input pointer to the first element in the range to sort.
/// \param [out] values_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed where input keys are
/// represented by an array of unsigned integers and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// unsigned int * keys_input;  // e.g., [ 6, 3,  5, 4,  1,  8,  1, 7]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// unsigned int * keys_output; // empty array of 8 elements
/// double * values_output;     // empty array of 8 elements
///
/// // Keys are in range [0; 8], so we can limit compared bit to bits on indexes
/// // 0, 1, 2, 3, and 4. In order to do this begin_bit is set to 0 and end_bit
/// // is set to 5.
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, 0, 5
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, 0, 5
/// );
/// // keys_output:   [ 1,  1, 3, 4,  5,  6, 7,  8]
/// // values_output: [-1, -2, 2, 3, -4, -5, 7, -8]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
hipError_t radix_sort_pairs(void*                temporary_storage,
                            size_t&              storage_size,
                            KeysInputIterator    keys_input,
                            KeysOutputIterator   keys_output,
                            ValuesInputIterator  values_input,
                            ValuesOutputIterator values_output,
                            Size                 size,
                            unsigned int         begin_bit         = 0,
                            unsigned int         end_bit           = 8 * sizeof(Key),
                            hipStream_t          stream            = 0,
                            bool                 debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool ignored;
    return detail::radix_sort_impl<Config, false>(temporary_storage,
                                                  storage_size,
                                                  keys_input,
                                                  nullptr,
                                                  keys_output,
                                                  values_input,
                                                  nullptr,
                                                  values_output,
                                                  size,
                                                  ignored,
                                                  identity_decomposer{},
                                                  begin_bit,
                                                  end_bit,
                                                  stream,
                                                  false,
                                                  debug_synchronous);
}

/// \brief Parallel ascending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in ascending order of keys.
///
/// \par Overview
/// * The contents of both buffers of \p keys and \p values may be altered by the sorting function.
/// * \p current() of \p keys and \p values are used as the input.
/// * The function will update \p current() of \p keys and \p values to point to buffers
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type must be an arithmetic type (that is, an integral type or a floating-point
/// type).
/// * Buffers of \p keys must have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_pairs is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Value value type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in,out] values reference to the double-buffer of values, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed where input keys are
/// represented by an array of unsigned integers and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// unsigned int * keys_input;  // e.g., [ 6, 3,  5, 4,  1,  8,  1, 7]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// unsigned int * keys_tmp;    // empty array of 8 elements
/// double*  values_tmp;        // empty array of 8 elements
/// // Create double-buffers
/// rocprim::double_buffer<unsigned int> keys(keys_input, keys_tmp);
/// rocprim::double_buffer<double> values(values_input, values_tmp);
///
/// // Keys are in range [0; 8], so we can limit compared bit to bits on indexes
/// // 0, 1, 2, 3, and 4. In order to do this begin_bit is set to 0 and end_bit
/// // is set to 5.
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size,
///     0, 5
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size,
///     0, 5
/// );
/// // keys.current():   [ 1,  1, 3, 4,  5,  6, 7,  8]
/// // values.current(): [-1, -2, 2, 3, -4, -5, 7, -8]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Value, class Size>
hipError_t radix_sort_pairs(void*                 temporary_storage,
                            size_t&               storage_size,
                            double_buffer<Key>&   keys,
                            double_buffer<Value>& values,
                            Size                  size,
                            unsigned int          begin_bit         = 0,
                            unsigned int          end_bit           = 8 * sizeof(Key),
                            hipStream_t           stream            = 0,
                            bool                  debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool       is_result_in_output;
    hipError_t error = detail::radix_sort_impl<Config, false>(temporary_storage,
                                                              storage_size,
                                                              keys.current(),
                                                              keys.current(),
                                                              keys.alternate(),
                                                              values.current(),
                                                              values.current(),
                                                              values.alternate(),
                                                              size,
                                                              is_result_in_output,
                                                              identity_decomposer{},
                                                              begin_bit,
                                                              end_bit,
                                                              stream,
                                                              true,
                                                              debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
        values.swap();
    }
    return error;
}

/// \brief Parallel ascending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in ascending order of keys.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_pairs is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam ValuesInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam ValuesOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] values_input pointer to the first element in the range to sort.
/// \param [out] values_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit index of the first (least significant) bit used in
/// key comparison.
/// \param [in] end_bit past-the-end index (most significant) bit used in
/// key comparison.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// custom_type * keys_input;   // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_output;  // empty array of 8 elements
/// double * values_output;     // empty array of 8 elements
///
/// // The integer field of the keys is in range 0-11, which can be represented on 4 bits,
/// // while for the double member we must specify full bit range [0; 63]. Therefore begin_bit
/// // is set to 0 and end_bit is set to 68.
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 68;
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys_output:   [{0, 0.2}, {0, 0.3}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {5, 0.7}, {11, 0.08}, {11, 1.0}]
/// // values_output: [-1, 2, 3, -5, -4, 7, -8, -2]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_pairs(void*                temporary_storage,
                      size_t&              storage_size,
                      KeysInputIterator    keys_input,
                      KeysOutputIterator   keys_output,
                      ValuesInputIterator  values_input,
                      ValuesOutputIterator values_output,
                      Size                 size,
                      Decomposer           decomposer,
                      unsigned int         begin_bit,
                      unsigned int         end_bit,
                      hipStream_t          stream            = 0,
                      bool                 debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool ignored;
    return detail::radix_sort_impl<Config, false>(temporary_storage,
                                                  storage_size,
                                                  keys_input,
                                                  nullptr,
                                                  keys_output,
                                                  values_input,
                                                  nullptr,
                                                  values_output,
                                                  size,
                                                  ignored,
                                                  decomposer,
                                                  begin_bit,
                                                  end_bit,
                                                  stream,
                                                  false,
                                                  debug_synchronous);
}

/// \brief Parallel ascending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in ascending order of keys.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_pairs is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam ValuesInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam ValuesOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] values_input pointer to the first element in the range to sort.
/// \param [out] values_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// custom_type * keys_input;   // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_output;  // empty array of 8 elements
/// double * values_output;     // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}
/// );
/// // keys_output:   [{0, 0.2}, {0, 0.3}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {5, 0.7}, {11, 0.08}, {11, 1.0}]
/// // values_output: [-1, 2, 3, -5, -4, 7, -8, -2]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_pairs(void*                temporary_storage,
                      size_t&              storage_size,
                      KeysInputIterator    keys_input,
                      KeysOutputIterator   keys_output,
                      ValuesInputIterator  values_input,
                      ValuesOutputIterator values_output,
                      Size                 size,
                      Decomposer           decomposer,
                      hipStream_t          stream            = 0,
                      bool                 debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool ignored;
    return detail::radix_sort_impl<Config, false>(
        temporary_storage,
        storage_size,
        keys_input,
        nullptr,
        keys_output,
        values_input,
        nullptr,
        values_output,
        size,
        ignored,
        decomposer,
        0,
        detail::decomposer_max_bits<Decomposer, Key>::value,
        stream,
        false,
        debug_synchronous);
}

/// \brief Parallel ascending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in ascending order of keys.
///
/// \par Overview
/// * The contents of both buffers of \p keys and \p values may be altered by the sorting function.
/// * \p current() of \p keys and \p values are used as the input.
/// * The function will update \p current() of \p keys and \p values to point to buffers
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_pairs is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Value value type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in,out] values reference to the double-buffer of values, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit index of the first (least significant) bit used in
/// key comparison.
/// \param [in] end_bit past-the-end index (most significant) bit used in
/// key comparison. Defaults to the size of the decomposed tuple's bit range.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// custom_type * keys_input;   // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_tmp;     // empty array of 8 elements
/// double*  values_tmp;        // empty array of 8 elements
/// // Create double-buffers
/// rocprim::double_buffer<custom_type> keys(keys_input, keys_tmp);
/// rocprim::double_buffer<double> values(values_input, values_tmp);
///
/// // The integer field of the keys is in range 0-11, which can be represented on 4 bits,
/// // while for the double member we must specify full bit range [0; 63]. Therefore begin_bit
/// // is set to 0 and end_bit is set to 68.
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 68;
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys.current():   [{0, 0.2}, {0, 0.3}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {5, 0.7}, {11, 0.08}, {11, 1.0}]
/// // values.current(): [-1, 2, 3, -5, -4, 7, -8, -2]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Value, class Size, class Decomposer>
auto radix_sort_pairs(void*                 temporary_storage,
                      size_t&               storage_size,
                      double_buffer<Key>&   keys,
                      double_buffer<Value>& values,
                      Size                  size,
                      Decomposer            decomposer,
                      unsigned int          begin_bit,
                      unsigned int          end_bit,
                      hipStream_t           stream            = 0,
                      bool                  debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool       is_result_in_output;
    hipError_t error = detail::radix_sort_impl<Config, false>(temporary_storage,
                                                              storage_size,
                                                              keys.current(),
                                                              keys.current(),
                                                              keys.alternate(),
                                                              values.current(),
                                                              values.current(),
                                                              values.alternate(),
                                                              size,
                                                              is_result_in_output,
                                                              decomposer,
                                                              begin_bit,
                                                              end_bit,
                                                              stream,
                                                              true,
                                                              debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
        values.swap();
    }
    return error;
}

/// \brief Parallel ascending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in ascending order of keys.
///
/// \par Overview
/// * The contents of both buffers of \p keys and \p values may be altered by the sorting function.
/// * \p current() of \p keys and \p values are used as the input.
/// * The function will update \p current() of \p keys and \p values to point to buffers
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_pairs is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Value value type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in,out] values reference to the double-buffer of values, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level ascending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// custom_type * keys_input;   // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_tmp;     // empty array of 8 elements
/// double*  values_tmp;        // empty array of 8 elements
/// // Create double-buffers
/// rocprim::double_buffer<custom_type> keys(keys_input, keys_tmp);
/// rocprim::double_buffer<double> values(values_input, values_tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}
/// );
/// // keys.current():   [{0, 0.2}, {0, 0.3}, {0, 0.4}, {2, 0.6}, {2, 0.65}, {5, 0.7}, {11, 0.08}, {11, 1.0}]
/// // values.current(): [-1, 2, 3, -5, -4, 7, -8, -2]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Value, class Size, class Decomposer>
auto radix_sort_pairs(void*                 temporary_storage,
                      size_t&               storage_size,
                      double_buffer<Key>&   keys,
                      double_buffer<Value>& values,
                      Size                  size,
                      Decomposer            decomposer,
                      hipStream_t           stream            = 0,
                      bool                  debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool       is_result_in_output;
    hipError_t error = detail::radix_sort_impl<Config, false>(
        temporary_storage,
        storage_size,
        keys.current(),
        keys.current(),
        keys.alternate(),
        values.current(),
        values.current(),
        values.alternate(),
        size,
        is_result_in_output,
        decomposer,
        0,
        detail::decomposer_max_bits<Decomposer, Key>::value,
        stream,
        true,
        debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
        values.swap();
    }
    return error;
}

/// \brief Parallel descending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs_desc function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in descending order of keys.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) must be
/// an arithmetic type (that is, an integral type or a floating-point type).
/// * Ranges specified by \p keys_input, \p keys_output, \p values_input and \p values_output must
/// have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_pairs_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam ValuesInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam ValuesOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] values_input pointer to the first element in the range to sort.
/// \param [out] values_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed where input keys are
/// represented by an array of integers and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;       // e.g., 8
/// int * keys_input;        // e.g., [ 6, 3,  5, 4,  1,  8,  1, 7]
/// double * values_input;   // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// int * keys_output;       // empty array of 8 elements
/// double * values_output;  // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size
/// );
/// // keys_output:   [ 8, 7,  6,  5, 4, 3,  1,  1]
/// // values_output: [-8, 7, -5, -4, 3, 2, -1, -2]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type>
hipError_t radix_sort_pairs_desc(void*                temporary_storage,
                                 size_t&              storage_size,
                                 KeysInputIterator    keys_input,
                                 KeysOutputIterator   keys_output,
                                 ValuesInputIterator  values_input,
                                 ValuesOutputIterator values_output,
                                 Size                 size,
                                 unsigned int         begin_bit         = 0,
                                 unsigned int         end_bit           = 8 * sizeof(Key),
                                 hipStream_t          stream            = 0,
                                 bool                 debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool ignored;
    return detail::radix_sort_impl<Config, true>(temporary_storage,
                                                 storage_size,
                                                 keys_input,
                                                 nullptr,
                                                 keys_output,
                                                 values_input,
                                                 nullptr,
                                                 values_output,
                                                 size,
                                                 ignored,
                                                 identity_decomposer{},
                                                 begin_bit,
                                                 end_bit,
                                                 stream,
                                                 false,
                                                 debug_synchronous);
}

/// \brief Parallel descending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs_desc function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in descending order of keys.
///
/// \par Overview
/// * The contents of both buffers of \p keys and \p values may be altered by the sorting function.
/// * \p current() of \p keys and \p values are used as the input.
/// * The function will update \p current() of \p keys and \p values to point to buffers
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type must be an arithmetic type (that is, an integral type or a floating-point
/// type).
/// * Buffers of \p keys must have at least \p size elements.
/// * If \p Key is an integer type and the range of keys is known in advance, the performance
/// can be improved by setting \p begin_bit and \p end_bit, for example if all keys are in range
/// [100, 10000], <tt>begin_bit = 0</tt> and <tt>end_bit = 14</tt> will cover the whole range.
///
/// \par Stability
/// \p radix_sort_pairs_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Value value type.
/// \tparam Size integral type that represents the problem size.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in,out] values reference to the double-buffer of values, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Must be in range <tt>[0; 8 * sizeof(Key))</tt>. Default value: \p 0.
/// For floating-point keys, the bits are those of the order-preserving encoding of the key:
/// the sign bit is set for non-negative keys, all bits are flipped for negative keys, and -0.0 is
/// encoded as +0.0.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Must be in range <tt>(begin_bit; 8 * sizeof(Key)]</tt>. Default
/// value: \p <tt>8 * sizeof(Key)</tt>.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed where input keys are
/// represented by an array of integers and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;       // e.g., 8
/// int * keys_input;        // e.g., [ 6, 3,  5, 4,  1,  8,  1, 7]
/// double * values_input;   // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// int * keys_tmp;          // empty array of 8 elements
/// double * values_tmp;     // empty array of 8 elements
/// // Create double-buffers
/// rocprim::double_buffer<int> keys(keys_input, keys_tmp);
/// rocprim::double_buffer<double> values(values_input, values_tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size
/// );
/// // keys.current():   [ 8, 7,  6,  5, 4, 3,  1,  1]
/// // values.current(): [-8, 7, -5, -4, 3, 2, -1, -2]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Value, class Size>
hipError_t radix_sort_pairs_desc(void*                 temporary_storage,
                                 size_t&               storage_size,
                                 double_buffer<Key>&   keys,
                                 double_buffer<Value>& values,
                                 Size                  size,
                                 unsigned int          begin_bit         = 0,
                                 unsigned int          end_bit           = 8 * sizeof(Key),
                                 hipStream_t           stream            = 0,
                                 bool                  debug_synchronous = false)
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool       is_result_in_output;
    hipError_t error = detail::radix_sort_impl<Config, true>(temporary_storage,
                                                             storage_size,
                                                             keys.current(),
                                                             keys.current(),
                                                             keys.alternate(),
                                                             values.current(),
                                                             values.current(),
                                                             values.alternate(),
                                                             size,
                                                             is_result_in_output,
                                                             identity_decomposer{},
                                                             begin_bit,
                                                             end_bit,
                                                             stream,
                                                             true,
                                                             debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
        values.swap();
    }
    return error;
}

/// \brief Parallel descending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs_desc function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in descending order of keys.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_pairs_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam ValuesInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam ValuesOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] values_input pointer to the first element in the range to sort.
/// \param [out] values_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit index of the first (least significant) bit used in
/// key comparison.
/// \param [in] end_bit past-the-end index (most significant) bit used in
/// key comparison.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// custom_type * keys_input;   // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_output;  // empty array of 8 elements
/// double * values_output;     // empty array of 8 elements
///
/// // The integer field of the keys is in range 0-11, which can be represented on 4 bits,
/// // while for the double member we must specify full bit range [0; 63]. Therefore begin_bit
/// // is set to 0 and end_bit is set to 68.
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 68;
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys_output:   [{11, 1.0}, {11, 0.08}, {5, 0.7}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.3}, {0, 0.2}]
/// // values_output: [-2, -1, 2, 3, -4, -5, 7, -8]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_pairs_desc(void*                temporary_storage,
                           size_t&              storage_size,
                           KeysInputIterator    keys_input,
                           KeysOutputIterator   keys_output,
                           ValuesInputIterator  values_input,
                           ValuesOutputIterator values_output,
                           Size                 size,
                           Decomposer           decomposer,
                           unsigned int         begin_bit,
                           unsigned int         end_bit,
                           hipStream_t          stream            = 0,
                           bool                 debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool ignored;
    return detail::radix_sort_impl<Config, true>(temporary_storage,
                                                 storage_size,
                                                 keys_input,
                                                 nullptr,
                                                 keys_output,
                                                 values_input,
                                                 nullptr,
                                                 values_output,
                                                 size,
                                                 ignored,
                                                 decomposer,
                                                 begin_bit,
                                                 end_bit,
                                                 stream,
                                                 false,
                                                 debug_synchronous);
}

/// \brief Parallel descending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs_desc function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in descending order of keys.
///
/// \par Overview
/// * The contents of the inputs are not altered by the sorting function.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_pairs_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam KeysInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam KeysOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam ValuesInputIterator random-access iterator type of the input range. Must meet the
/// requirements of a C++ InputIterator concept. It can be a simple pointer type.
/// \tparam ValuesOutputIterator random-access iterator type of the output range. Must meet the
/// requirements of a C++ OutputIterator concept. It can be a simple pointer type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Key The value type of the input and output iterators.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in] keys_input pointer to the first element in the range to sort.
/// \param [out] keys_output pointer to the first element in the output range.
/// \param [in] values_input pointer to the first element in the range to sort.
/// \param [out] values_output pointer to the first element in the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and output (declare pointers, allocate device memory etc.)
/// size_t input_size;          // e.g., 8
/// custom_type * keys_input;   // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;      // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_output;  // empty array of 8 elements
/// double * values_output;     // empty array of 8 elements
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys_input, keys_output, values_input, values_output,
///     input_size, custom_type_decomposer{}
/// );
/// // keys_output:   [{11, 1.0}, {11, 0.08}, {5, 0.7}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.3}, {0, 0.2}]
/// // values_output: [-2, -1, 2, 3, -4, -5, 7, -8]
/// \endcode
/// \endparblock
template<class Config = default_config,
         class KeysInputIterator,
         class KeysOutputIterator,
         class ValuesInputIterator,
         class ValuesOutputIterator,
         class Size,
         class Key = typename std::iterator_traits<KeysInputIterator>::value_type,
         class Decomposer>
auto radix_sort_pairs_desc(void*                temporary_storage,
                           size_t&              storage_size,
                           KeysInputIterator    keys_input,
                           KeysOutputIterator   keys_output,
                           ValuesInputIterator  values_input,
                           ValuesOutputIterator values_output,
                           Size                 size,
                           Decomposer           decomposer,
                           hipStream_t          stream            = 0,
                           bool                 debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool ignored;
    return detail::radix_sort_impl<Config, true>(
        temporary_storage,
        storage_size,
        keys_input,
        nullptr,
        keys_output,
        values_input,
        nullptr,
        values_output,
        size,
        ignored,
        decomposer,
        0,
        detail::decomposer_max_bits<Decomposer, Key>::value,
        stream,
        false,
        debug_synchronous);
}

/// \brief Parallel descending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs_desc function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in descending order of keys.
///
/// \par Overview
/// * The contents of both buffers of \p keys and \p values may be altered by the sorting function.
/// * \p current() of \p keys and \p values are used as the input.
/// * The function will update \p current() of \p keys and \p values to point to buffers
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
/// * \p begin_bit and \p end_bit can be provided to control the radix range that is considered in the
/// decomposed tuple. For example, if the decomposer returns `rocprim::tuple<int16_t&, uint8_t&>`,
/// `begin_bit==6` and `end_bit==12`, then the 2 MSBs of the `uint8_t` value and the 4 LSBs of the
/// `int16_t` value are considered for sorting. The range specified by \p begin_bit and \p end_bit
/// must be valid with regards to the sizes of the return tuple's elements.
///
/// \par Stability
/// \p radix_sort_pairs_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Value value type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in,out] values reference to the double-buffer of values, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] begin_bit [optional] index of the first (least significant) bit used in
/// key comparison. Defaults to `0`.
/// \param [in] end_bit [optional] past-the-end index (most significant) bit used in
/// key comparison. Defaults to the size of the decomposed tuple's bit range.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;        // e.g., 8
/// custom_type * keys_input; // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;    // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_tmp;   // empty array of 8 elements
/// double * values_tmp;      // empty array of 8 elements
/// // Create double-buffers
/// rocprim::double_buffer<custom_type> keys(keys_input, keys_tmp);
/// rocprim::double_buffer<double> values(values_input, values_tmp);
///
/// // The integer field of the keys is in range 0-11, which can be represented on 4 bits,
/// // while for the double member we must specify full bit range [0; 63]. Therefore begin_bit
/// // is set to 0 and end_bit is set to 68.
/// constexpr unsigned int begin_bit = 0;
/// constexpr unsigned int end_bit = 68;
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}, begin_bit, end_bit
/// );
/// // keys.current():   [{11, 1.0}, {11, 0.08}, {5, 0.7}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.3}, {0, 0.2}]
/// // values.current(): [-2, -1, 2, 3, -4, -5, 7, -8]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Value, class Size, class Decomposer>
auto radix_sort_pairs_desc(void*                 temporary_storage,
                           size_t&               storage_size,
                           double_buffer<Key>&   keys,
                           double_buffer<Value>& values,
                           Size                  size,
                           Decomposer            decomposer,
                           unsigned int          begin_bit,
                           unsigned int          end_bit,
                           hipStream_t           stream            = 0,
                           bool                  debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool       is_result_in_output;
    hipError_t error = detail::radix_sort_impl<Config, true>(temporary_storage,
                                                             storage_size,
                                                             keys.current(),
                                                             keys.current(),
                                                             keys.alternate(),
                                                             values.current(),
                                                             values.current(),
                                                             values.alternate(),
                                                             size,
                                                             is_result_in_output,
                                                             decomposer,
                                                             begin_bit,
                                                             end_bit,
                                                             stream,
                                                             true,
                                                             debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
        values.swap();
    }
    return error;
}

/// \brief Parallel descending radix sort-by-key primitive for device level.
///
/// \p radix_sort_pairs_desc function performs a device-wide radix sort
/// of (key, value) pairs. Function sorts input pairs in descending order of keys.
///
/// \par Overview
/// * The contents of both buffers of \p keys and \p values may be altered by the sorting function.
/// * \p current() of \p keys and \p values are used as the input.
/// * The function will update \p current() of \p keys and \p values to point to buffers
/// that contains the output range.
/// * Returns the required size of \p temporary_storage in \p storage_size
/// if \p temporary_storage is a null pointer.
/// * The function requires small \p temporary_storage as it does not need
/// a temporary buffer of \p size elements.
/// * \p Key type (a \p value_type of \p KeysInputIterator and \p KeysOutputIterator) can be any
/// trivially copyable type.
/// * \p decomposer must be a functor that implements `operator()(Key&) const`. This operator
/// must return a \p rocprim::tuple that contains one or more reference to value(s) of arithmetic types.
/// These references must point to member variables of `Key`, however not every member variable has to be
/// exposed this way.
/// * Ranges specified by \p keys_input and \p keys_output must have at least \p size elements.
///
/// \par Stability
/// \p radix_sort_pairs_desc is \b stable: it preserves the relative ordering of equivalent keys.
/// That is, given two keys \p a and \p b and a binary boolean operation \p op such that:
///   * \p a precedes \p b in the input keys, and
///   * op(a, b) and op(b, a) are both false,
/// then it is \b guaranteed that \p a will precede \p b as well in the output (ordered) keys.
///
/// \tparam Config [optional] Configuration of the primitive, must be `default_config` or `radix_sort_config`.
/// \tparam Key key type. Must be an integral type or a floating-point type.
/// \tparam Value value type.
/// \tparam Size integral type that represents the problem size.
/// \tparam Decomposer The type of the decomposer functor.
///
/// \param [in] temporary_storage pointer to a device-accessible temporary storage. When
/// a null pointer is passed, the required allocation size (in bytes) is written to
/// \p storage_size and function returns without performing the sort operation.
/// \param [in,out] storage_size reference to a size (in bytes) of \p temporary_storage.
/// \param [in,out] keys reference to the double-buffer of keys, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in,out] values reference to the double-buffer of values, its \p current()
/// contains the input range and will be updated to point to the output range.
/// \param [in] size number of element in the input range.
/// \param [in] decomposer decomposer functor that produces a tuple of references from the
/// input key type.
/// \param [in] stream [optional] HIP stream object. Default is \p 0 (default stream).
/// \param [in] debug_synchronous [optional] If true, synchronization after every kernel
/// launch is forced in order to check for errors. Default value is \p false.
///
/// \returns \p hipSuccess (\p 0) after successful sort; otherwise a HIP runtime error of
/// type \p hipError_t.
///
/// \par Example
/// \parblock
/// In this example a device-level descending radix sort is performed where input keys are
/// represented by an array of a custom type and input values by an array of <tt>double</tt>s.
///
/// \code{.cpp}
/// #include <rocprim/rocprim.hpp>
///
/// struct custom_type
/// {
///     int i;
///     double d;
/// };
///
/// struct custom_type_decomposer
/// {
///     rocprim::tuple<int&, double&> operator()(custom_type& key) const
///     {
///         return rocprim::tuple<int&, double&>(key.i, key.d);
///     }
/// };
///
/// // Prepare input and tmp (declare pointers, allocate device memory etc.)
/// size_t input_size;        // e.g., 8
/// custom_type * keys_input; // e.g., [{2, 0.6}, {0, 0.3}, {2, 0.65}, {0, 0.4}, {0, 0.2}, {11, 0.08}, {11, 1.0}, {5, 0.7}]
/// double * values_input;    // e.g., [-5, 2, -4, 3, -1, -8, -2, 7]
/// custom_type * keys_tmp;   // empty array of 8 elements
/// double * values_tmp;      // empty array of 8 elements
/// // Create double-buffers
/// rocprim::double_buffer<custom_type> keys(keys_input, keys_tmp);
/// rocprim::double_buffer<double> values(values_input, values_tmp);
///
/// size_t temporary_storage_size_bytes;
/// void * temporary_storage_ptr = nullptr;
/// // Get required size of the temporary storage
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}
/// );
///
/// // allocate temporary storage
/// hipMalloc(&temporary_storage_ptr, temporary_storage_size_bytes);
///
/// // perform sort
/// rocprim::radix_sort_pairs_desc(
///     temporary_storage_ptr, temporary_storage_size_bytes,
///     keys, values, input_size, custom_type_decomposer{}
/// );
/// // keys.current():   [{11, 1.0}, {11, 0.08}, {5, 0.7}, {2, 0.65}, {2, 0.6}, {0, 0.4}, {0, 0.3}, {0, 0.2}]
/// // values.current(): [-2, -1, 2, 3, -4, -5, 7, -8]
/// \endcode
/// \endparblock
template<class Config = default_config, class Key, class Value, class Size, class Decomposer>
auto radix_sort_pairs_desc(void*                 temporary_storage,
                           size_t&               storage_size,
                           double_buffer<Key>&   keys,
                           double_buffer<Value>& values,
                           Size                  size,
                           Decomposer            decomposer,
                           hipStream_t           stream            = 0,
                           bool                  debug_synchronous = false)
    -> std::enable_if_t<!std::is_convertible<Decomposer, unsigned int>::value, hipError_t>
{
    static_assert(rocprim::is_integral<Size>::value, "Size must be an integral type.");
    bool       is_result_in_output;
    hipError_t error
        = detail::radix_sort_impl<Config, true>(temporary_storage,
                                                storage_size,
                                                keys.current(),
                                                keys.current(),
                                                keys.alternate(),
                                                values.current(),
                                                values.current(),
                                                values.alternate(),
                                                size,
                                                is_result_in_output,
                                                decomposer,
                                                0,
                                                detail::decomposer_max_bits<Decomposer, Key>::value,
                                                stream,
                                                true,
                                                debug_synchronous);
    if(temporary_storage != nullptr && error == hipSuccess && is_result_in_output)
    {
        keys.swap();
        values.swap();
    }
    return error;
}

END_ROCPRIM_NAMESPACE

/// @}
// end of group devicemodule

#endif // ROCPRIM_DEVICE_DEVICE_RADIX_SORT_HPP_
