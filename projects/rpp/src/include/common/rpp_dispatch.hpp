/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef RPP_DISPATCH_HPP
#define RPP_DISPATCH_HPP

#include "handle.hpp"
#include "rpp_op_spec.hpp"
#include "rppdefs.h"

#ifdef GPU_SUPPORT
#include <hip/hip_fp16.h>
#endif

namespace rpp {

template <typename T>
struct type_tag {
    using type = T;
};

// Calls fn(type_tag<T>{}) with T the host element type of dt.
template <typename Fn>
RppStatus dispatch_dtype(RpptDataType dt, Fn&& fn) {
    switch (dt) {
        case RpptDataType::U8:
            return fn(type_tag<Rpp8u>{});
        case RpptDataType::F16:
            return fn(type_tag<Rpp16f>{});
        case RpptDataType::F32:
            return fn(type_tag<Rpp32f>{});
        case RpptDataType::I8:
            return fn(type_tag<Rpp8s>{});
        default:
            return RPP_ERROR_NOT_IMPLEMENTED;
    }
}

// The RpptDataType of a host element type.
template <typename T>
constexpr RpptDataType dtype_of() {
    if constexpr (std::is_same_v<T, Rpp8u>) return RpptDataType::U8;
    if constexpr (std::is_same_v<T, Rpp16f>) return RpptDataType::F16;
    if constexpr (std::is_same_v<T, Rpp32f>) return RpptDataType::F32;
    if constexpr (std::is_same_v<T, Rpp8s>) return RpptDataType::I8;
}

// Calls fn(type_tag<S>{}, type_tag<D>{}) with S and D the host element types of src and dst. Only
// the pairs Spec supports are instantiated, so fn needs executors for those pairs alone.
template <typename Spec, typename Fn>
RppStatus dispatch_dtype_pair(RpptDataType src, RpptDataType dst, Fn&& fn) {
    return dispatch_dtype(src, [&](auto s) {
        return dispatch_dtype(dst, [&](auto d) -> RppStatus {
            using S = typename decltype(s)::type;
            using D = typename decltype(d)::type;
            if constexpr (supports_dtypes<Spec>(dtype_of<S>(), dtype_of<D>()))
                return fn(s, d);
            else
                return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
        });
    });
}

namespace detail {

// Switches on role K's dtype, keeping only prefixes some configuration of Spec can complete.
template <typename Spec, std::size_t K, std::size_t R, typename Fn, typename... Tags>
RppStatus dispatch_roles(const DescView (&d)[R], Fn& fn, Tags... tags) {
    if constexpr (K == R) {
        return fn(tags...);
    } else {
        return dispatch_dtype(d[K].dtype, [&](auto t) -> RppStatus {
            if constexpr (admits_dtypes<Spec>({dtype_of<typename Tags::type>()...,
                                               dtype_of<typename decltype(t)::type>()}))
                return dispatch_roles<Spec, K + 1>(d, fn, tags..., t);
            else
                return RPP_ERROR_NOT_IMPLEMENTED;  // validate already rejected this tuple
        });
    }
}

}  // namespace detail

// Calls fn with one type_tag per role of Spec, in role order, for the dtypes in d. Only tuples
// some configuration declares are instantiated. Call validate<Spec> on the same d first.
template <typename Spec, std::size_t R, typename Fn>
RppStatus dispatch_dtypes(const DescView (&d)[R], Fn&& fn) {
    static_assert(R == std::decay_t<decltype(Spec::supported)>::kRoles,
                  "descriptor count does not match the spec's roles");
    return detail::dispatch_roles<Spec, 0>(d, fn);
}

// Runs host() for the HOST selector. Runs hip() only when the selector and the handle are both
// HIP: a HOST handle has no stream or GPU scratch memory.
template <typename HostFn, typename HipFn>
RppStatus dispatch_backend(Handle& handle, RppBackend executionBackend, HostFn&& host,
                           HipFn&& hip) {
    if (executionBackend == RppBackend::RPP_HOST_BACKEND) return host();
#ifdef GPU_SUPPORT
    if (executionBackend == RppBackend::RPP_HIP_BACKEND &&
        handle.GetBackend() == RppBackend::RPP_HIP_BACKEND)
        return hip();
#else
    (void)handle;
    (void)hip;
#endif
    return RPP_ERROR_INCOMPATIBLE_BACKEND;
}

// A tensor's first element: the base pointer advanced by the descriptor's byte offset.
template <typename T>
T* tensor_ptr(RppPtr_t ptr, RpptDescPtr desc) {
    return reinterpret_cast<T*>(static_cast<Rpp8u*>(ptr) + desc->offsetInBytes);
}
template <typename T>
T* tensor_ptr(RppPtr_t ptr, RpptDescPtr desc, type_tag<T>) {
    return tensor_ptr<T>(ptr, desc);
}

#ifdef GPU_SUPPORT
// The device element type for a host element type; F16 is halfhpp on HOST and half on HIP.
template <typename T>
struct hip_type {
    using type = T;
};
template <>
struct hip_type<Rpp16f> {
    using type = half;
};
template <typename T>
using hip_type_t = typename hip_type<T>::type;

// Reinterprets a host element pointer as its device element type (same bytes).
template <typename T>
hip_type_t<T>* hip_ptr(T* p) {
    return reinterpret_cast<hip_type_t<T>*>(p);
}
#endif

}  // namespace rpp

// Wraps a call to a HIP executor so the enclosing lambda still compiles in a CPU-only build.
#ifdef GPU_SUPPORT
#define RPP_HIP_CALL(...) (__VA_ARGS__)
#else
#define RPP_HIP_CALL(...) RPP_ERROR_INCOMPATIBLE_BACKEND
#endif

#endif  // RPP_DISPATCH_HPP
