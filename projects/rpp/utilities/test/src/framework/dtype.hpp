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

#ifndef RPP_TEST_DTYPE_H
#define RPP_TEST_DTYPE_H

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstddef>

#include "framework/config_param.hpp"

// DType/Layout mappings: RPP enums, element size, channel count, C++ storage type, and runtime
// dispatch onto that type.

namespace rpptest {

// ---- DType / Layout -> RPP ------------------------------------------------

inline RpptDataType to_rpp_dtype(DType d) {
    switch (d) {
        case DType::U8:
            return U8;
        case DType::F16:
            return F16;
        case DType::F32:
            return F32;
        case DType::I8:
            return I8;
        case DType::I16:
            return I16;
        case DType::U16:
            return U16;
        case DType::I32:
            return I32;
        case DType::U32:
            return U32;
    }
    return U8;
}

inline std::size_t dtype_size(DType d) {
    switch (d) {
        case DType::U8:
        case DType::I8:
            return 1;
        case DType::F16:
        case DType::I16:
        case DType::U16:
            return 2;
        case DType::F32:
        case DType::I32:
        case DType::U32:
            return 4;
    }
    return 1;
}

inline int channels_of(Layout l) {
    return (l == Layout::PLN1 || l == Layout::PKD1) ? 1 : 3;
}

inline RpptLayout to_rpp_layout(Layout l) {
    return (l == Layout::PKD3 || l == Layout::PKD1) ? NHWC : NCHW;
}

// ---- DType -> C++ storage type --------------------------------------------
template <DType D>
struct StorageType;
template <>
struct StorageType<DType::U8> {
    using type = Rpp8u;
};
template <>
struct StorageType<DType::I8> {
    using type = Rpp8s;
};
template <>
struct StorageType<DType::I16> {
    using type = Rpp16s;
};
template <>
struct StorageType<DType::U16> {
    using type = Rpp16u;
};
template <>
struct StorageType<DType::I32> {
    using type = Rpp32s;
};
template <>
struct StorageType<DType::U32> {
    using type = Rpp32u;
};
template <>
struct StorageType<DType::F16> {
    using type = Rpp16f;
};
template <>
struct StorageType<DType::F32> {
    using type = Rpp32f;
};

// The storage type carried by a dispatch tag: `Element<decltype(tag)>`.
template <typename Tag>
using Element = typename Tag::type;

// Turns a runtime DType into the compile-time storage type, invoking fn with a tag whose
// ::type is that storage type:
//
//   dispatch_dtype<DType::U8, DType::F32>(cfg.dtype, [&](auto tag) {
//       run_op<Element<decltype(tag)>>(cfg, op);
//   });
//
// The dtypes are listed per call site so fn is instantiated only for those the op supports. A
// dtype outside the list fails the test (the call site and the instantiation have drifted).
template <DType... Ds, typename Fn>
void dispatch_dtype(DType dtype, Fn&& fn) {
    // Short-circuiting fold over the listed dtypes: fn runs for the first one that matches.
    const bool matched = ((dtype == Ds && (fn(StorageType<Ds>{}), true)) || ...);
    if (!matched) ADD_FAILURE() << "dtype " << dtype_name(dtype) << " not handled by this test";
}

}  // namespace rpptest

#endif  // RPP_TEST_DTYPE_H
