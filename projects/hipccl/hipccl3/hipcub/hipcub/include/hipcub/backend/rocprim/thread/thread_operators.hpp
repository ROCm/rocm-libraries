/******************************************************************************
 * Copyright (c) 2010-2011, Duane Merrill.  All rights reserved.
 * Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
 * Modifications Copyright (c) 2017-2026, Advanced Micro Devices, Inc.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/

#ifndef HIBCUB_ROCPRIM_THREAD_THREAD_OPERATORS_HPP_
#define HIBCUB_ROCPRIM_THREAD_THREAD_OPERATORS_HPP_

#include "../../../config.hpp"
#include "../../../util_deprecated.hpp"

#include "../util_macro.hpp"
#include "../util_type.hpp"

#include <rocprim/type_traits.hpp> // IWYU pragma: export
#include <rocprim/type_traits_functions.hpp>

#include _HIPCUB_STD_INCLUDE(__utility/forward.h)

#include <hip/hip_bf16.h>

#include <utility>

BEGIN_HIPCUB_NAMESPACE

#if HIPCUB_USE_LEGACY_API
// Restored for backward compatibility with code written against older hipCUB (e.g. hipcomp-core).
// Deprecated: new code should use hip::maximum<> instead.
struct HIPCUB_DEPRECATED_BECAUSE("Use hip::maximum instead") Max
{
    template<class T, class U>
    _CCCL_HOST_DEVICE inline constexpr typename std::common_type<T, U>::type
        operator()(T&& t, U&& u) const
    {
        return (((u) > (t)) ? (u) : (t));
    }
};

// Restored for backward compatibility with code written against older hipCUB (e.g. hipcomp-core).
// Deprecated: new code should use hip::minimum<> instead.
struct HIPCUB_DEPRECATED_BECAUSE("Use hip::minimum instead") Min
{
    template<class T, class U>
    _CCCL_HOST_DEVICE inline constexpr typename std::common_type<T, U>::type
        operator()(T&& t, U&& u) const
    {
        return (((u) < (t)) ? (u) : (t));
    }
};

// Restored for backward compatibility with code written against older hipCUB (e.g. hipcomp-core).
// Deprecated: new code should use hip::std::plus<> instead.
struct HIPCUB_DEPRECATED_BECAUSE("Use hip::std::plus instead") Sum
{
    template<class T, class U>
    _CCCL_HOST_DEVICE inline constexpr auto operator()(T&& t, U&& u) const -> decltype(auto)
    {
        return std::forward<T>(t) + std::forward<U>(u);
    }
};

// Restored for backward compatibility with code written against older hipCUB (e.g. PyTorch).
// Deprecated: new code should use _HIPCUB_STD::equal_to<> instead.
struct HIPCUB_DEPRECATED_BECAUSE("Use hip::std::equal_to instead") Equality
{
    template<class T, class U>
    _CCCL_HOST_DEVICE inline constexpr bool operator()(T&& t, U&& u) const
    {
        return std::forward<T>(t) == std::forward<U>(u);
    }
};
#endif // HIPCUB_USE_LEGACY_API

// TODO: deprecate when CUB does it too
template<class EqualityOp>
struct InequalityWrapper
{
    EqualityOp         op;

    _CCCL_HOST_DEVICE
    _CCCL_FORCEINLINE  InequalityWrapper(EqualityOp op)
        : op(op)
    {}

    template<class T, class U>
    _CCCL_HOST_DEVICE
    _CCCL_FORCEINLINE bool operator()(T&& t, U&& u)
    {
        return !op(_HIPCUB_STD::forward<T>(t), _HIPCUB_STD::forward<U>(u));
    }
};

struct ArgMax
{
    template<class Key, class Value>
    _CCCL_HOST_DEVICE
    inline constexpr KeyValuePair<Key, Value> operator()(const KeyValuePair<Key, Value>& a,
                                                         const KeyValuePair<Key, Value>& b) const
    {
        return ((b.value > a.value) || ((a.value == b.value) && (b.key < a.key))) ? b : a;
    }
};

struct ArgMin
{
    template<class Key, class Value>
    _CCCL_HOST_DEVICE
    inline constexpr KeyValuePair<Key, Value> operator()(const KeyValuePair<Key, Value>& a,
                                                         const KeyValuePair<Key, Value>& b) const
    {
        return ((b.value < a.value) || ((a.value == b.value) && (b.key < a.key))) ? b : a;
    }
};

template <typename B>
struct CastOp
{
    template<typename A>
    _CCCL_HOST_DEVICE
    inline B operator()(A&& a) const
    {
        return (B)a;
    }
};

template <typename ScanOp>
class SwizzleScanOp
{
private:
    ScanOp scan_op;

public:
    _CCCL_HOST_DEVICE
    inline SwizzleScanOp(ScanOp scan_op)
        : scan_op(scan_op)
    {
    }

    template<typename T>
    _CCCL_HOST_DEVICE
    inline T operator()(const T& a, const T& b)
    {
      T _a(a);
      T _b(b);

      return scan_op(_b, _a);
    }
};

template <typename ReductionOpT>
struct ReduceBySegmentOp
{
    ReductionOpT op;

    _CCCL_HOST_DEVICE
    inline ReduceBySegmentOp()
    {
    }

    _CCCL_HOST_DEVICE
    inline ReduceBySegmentOp(ReductionOpT op)
        : op(op)
    {
    }

    template<typename KeyValuePairT>
    _CCCL_HOST_DEVICE
    inline KeyValuePairT operator()(const KeyValuePairT& first, const KeyValuePairT& second)
    {
        KeyValuePairT retval;
        retval.key = first.key + second.key;
        retval.value = (second.key) ?
                second.value :
                op(first.value, second.value);
        return retval;
    }
};

template <typename ReductionOpT>
struct ReduceByKeyOp
{
    ReductionOpT op;

    _CCCL_HOST_DEVICE
    inline ReduceByKeyOp()
    {
    }

    _CCCL_HOST_DEVICE
    inline ReduceByKeyOp(ReductionOpT op)
        : op(op)
    {
    }

    template<typename KeyValuePairT>
    _CCCL_HOST_DEVICE
    inline KeyValuePairT operator()(const KeyValuePairT& first, const KeyValuePairT& second)
    {
        KeyValuePairT retval = second;

        if (first.key == second.key)
        {
            retval.value = op(first.value, retval.value);
        }
        return retval;
    }
};

namespace detail
{

// Non-void value type.
template<typename IteratorT, typename FallbackT>
using non_void_value_t =
    typename std::conditional<std::is_same_v<IteratorT, void>, FallbackT, IteratorT>::type;

/// Intermediate accumulator type.
template<typename Invokable, typename InputT, typename InitT = InputT>
using accumulator_t = ::rocprim::accumulator_t<Invokable, InputT, InitT>;

// CUB uses value_type of OutputIteratorT (if not void) as a type of intermediate results in segmented reduce,
// for example:
//
// /// The output value type
// using OutputT =
//     typename If<(Equals<it_value_t<OutputIteratorT>,
//                         void>::VALUE),           // OutputT =  (if output iterator's value type is void) ?
//                 it_value_t<
//                     InputIteratorT>,             // ... then the input iterator's value type,
//                 it_value_t<OutputIteratorT>>::
//         Type;                                    // ... else the output iterator's value type
//
// rocPRIM (as well as Thrust) uses result type of BinaryFunction instead (if not void):
//
// using input_type = detail::it_value_t<InputIteratorT>;
// using result_type = ::rocprim::accumulator_t<BinaryFunction, input_type>;
//
// For short -> float using Sum()
// CUB:     float Sum(float, float)
// rocPRIM: short Sum(short, short)
//
// This wrapper allows to have compatibility with CUB in hipCUB.
template<
    class InputIteratorT,
    class OutputIteratorT,
    class BinaryFunction
>
struct convert_result_type_wrapper
{
    using input_type  = detail::it_value_t<InputIteratorT>;
    using output_type = it_value_t<OutputIteratorT>;
    using result_type = non_void_value_t<output_type, input_type>;

    convert_result_type_wrapper(BinaryFunction op) : op(op) {}

    template<class T>
    _CCCL_HOST_DEVICE
    inline constexpr result_type operator()(const T& a, const T& b) const
    {
        return static_cast<result_type>(op(a, b));
    }

    BinaryFunction op;
};

template<
    class InputIteratorT,
    class OutputIteratorT,
    class BinaryFunction
>
inline
convert_result_type_wrapper<InputIteratorT, OutputIteratorT, BinaryFunction>
convert_result_type(BinaryFunction op)
{
    return convert_result_type_wrapper<InputIteratorT, OutputIteratorT, BinaryFunction>(op);
}

// CUB uses the return type of applying BinaryFunction to an Input and an InitialValue (if not void) as the intermediate result type in reduce.
//
// // The accumulator type
// using AccumT = ::rocprim::accumulator_t<BinaryFunction, InputT, InitT>>;
//
// rocPRIM uses the return type of applying BinaryFunction to two Inputs (if not void) instead.
//
// using AccumT = ::rocprim::accumulator_t<BinaryFunction, InputT, InputT>>;
//
// This wrapper allows to have compatibility with CUB in hipCUB.

template<class BinaryFunction, class InputIteratorT, class InitT>
struct convert_binary_result_type_wrapper
{
    using input_type  = detail::it_value_t<InputIteratorT>;
    using init_type   = InitT;
    using accum_type  = accumulator_t<BinaryFunction, input_type, init_type>;

    convert_binary_result_type_wrapper(BinaryFunction op) : op(op) {}

    template<class T>
    _CCCL_HOST_DEVICE
    inline constexpr accum_type operator()(const T& a, const T& b) const
    {
        return static_cast<accum_type>(op(a, b));
    }

    BinaryFunction op;
};

template<class InputIteratorT, class InitT, class BinaryFunction>
inline convert_binary_result_type_wrapper<BinaryFunction, InputIteratorT, InitT>
    convert_binary_result_type(BinaryFunction op)
{
    return convert_binary_result_type_wrapper<BinaryFunction, InputIteratorT, InitT>(op);
}

} // end detail namespace

END_HIPCUB_NAMESPACE

#endif // HIBCUB_ROCPRIM_THREAD_THREAD_OPERATORS_HPP_
