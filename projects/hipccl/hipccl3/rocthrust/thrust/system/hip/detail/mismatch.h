/******************************************************************************
 * Copyright (c) 2016, NVIDIA CORPORATION.  All rights reserved.
 * Modifications Copyright (c) 2019-2026, Advanced Micro Devices, Inc.  All rights reserved.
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
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/
#pragma once

#include <thrust/detail/config.h>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if THRUST_HAS_HIP_COMPILER()
#  include <thrust/system/hip/config.h>

#  include <thrust/system/hip/detail/execution_policy.h>

#  include _THRUST_LIBCXX_INCLUDE(__iterator/zip_function.h)
#  include _THRUST_LIBCXX_INCLUDE(__iterator/zip_iterator.h)
#  include _THRUST_STD_INCLUDE(__functional/operations.h)
#  include _THRUST_STD_INCLUDE(__iterator/distance.h)
#  include _THRUST_STD_INCLUDE(__utility/pair.h)
#  include _THRUST_STD_INCLUDE(algorithm)

THRUST_NAMESPACE_BEGIN
namespace hip_rocprim
{
template <class Derived, class InputIt1, class InputIt2, class BinaryPred>
_THRUST_STD::pair<InputIt1, InputIt2> THRUST_HOST_DEVICE
mismatch(execution_policy<Derived>& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2, BinaryPred binary_pred);

template <class Derived, class InputIt1, class InputIt2>
_THRUST_STD::pair<InputIt1, InputIt2> THRUST_HOST_DEVICE
mismatch(execution_policy<Derived>& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2);
} // namespace hip_rocprim
THRUST_NAMESPACE_END

#  include <thrust/system/hip/detail/find.h>

THRUST_NAMESPACE_BEGIN
namespace hip_rocprim
{
template <class Derived, class InputIt1, class InputIt2, class BinaryPred>
_THRUST_STD::pair<InputIt1, InputIt2> THRUST_HOST_DEVICE
mismatch(execution_policy<Derived>& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2, BinaryPred binary_pred)
{
  const auto n            = _THRUST_STD::distance(first1, last1);
  const auto first        = _THRUST_LIBCXX::make_zip_iterator(first1, first2);
  const auto last         = _THRUST_LIBCXX::make_zip_iterator(last1, first2 + n);
  const auto mismatch_pos = _THRUST_STD::find_if_not(policy, first, last, _THRUST_LIBCXX::zip_function(binary_pred));
  const auto dist         = _THRUST_STD::distance(first, mismatch_pos);
  return _THRUST_STD::make_pair(first1 + dist, first2 + dist);
}

template <class Derived, class InputIt1, class InputIt2>
_THRUST_STD::pair<InputIt1, InputIt2> THRUST_HOST_DEVICE
mismatch(execution_policy<Derived>& policy, InputIt1 first1, InputIt1 last1, InputIt2 first2)
{
  using InputType1 = thrust::detail::it_value_t<InputIt1>;
  return hip_rocprim::mismatch(policy, first1, last1, first2, _THRUST_STD::equal_to<InputType1>());
}

} // namespace hip_rocprim
THRUST_NAMESPACE_END
#endif
