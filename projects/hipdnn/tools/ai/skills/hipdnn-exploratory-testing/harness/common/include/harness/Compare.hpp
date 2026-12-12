// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Element-wise comparison of an implementation result against a CPU reference, with a default
// tolerance per data type. Pass |impl - ref| <= abs + rel * |ref| per element. NaN or a differing
// infinity in the implementation is always a mismatch. Lanes may override the tolerance; when the
// reference accumulates over a reduction, prefer hipdnn_test_sdk's DynamicTolerances*.hpp helpers
// (for example hipdnn_test_sdk::utilities::conv::calculateConvFpropTolerance).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <vector>

namespace harness
{

enum class Dtype
{
    FP32,
    FP16,
    BF16,
    FP8
};

struct Tolerance
{
    float abs;
    float rel;
};

// Defaults for a short accumulation (a few hundred terms). Widen per probe when K is large.
inline Tolerance defaultTolerance(Dtype dtype)
{
    switch(dtype)
    {
    case Dtype::FP32:
        return {1e-4f, 1e-4f};
    case Dtype::FP16:
        return {2e-2f, 2e-2f};
    case Dtype::BF16:
        return {1e-1f, 5e-2f};
    case Dtype::FP8:
        return {2.5e-1f, 1e-1f};
    }
    return {1e-4f, 1e-4f};
}

struct CompareResult
{
    bool ok = true;
    size_t mismatches = 0;
    size_t firstIndex = 0;
    float maxAbsError = 0.0f;
    std::string message;
};

inline CompareResult
    compare(const std::vector<float>& ref, const std::vector<float>& impl, Tolerance tol)
{
    CompareResult r;
    if(ref.size() != impl.size())
    {
        r.ok = false;
        std::ostringstream os;
        os << "size mismatch: ref " << ref.size() << " impl " << impl.size();
        r.message = os.str();
        return r;
    }
    bool first = true;
    for(size_t i = 0; i < ref.size(); ++i)
    {
        const float a = ref[i];
        const float b = impl[i];
        bool bad = false;
        if(std::isnan(b) || std::isnan(a))
        {
            bad = true; // a NaN on either side never matches
        }
        else if(std::isinf(a) || std::isinf(b))
        {
            bad = (a != b);
        }
        else
        {
            const float err = std::fabs(a - b);
            r.maxAbsError = std::max(r.maxAbsError, err);
            bad = err > tol.abs + tol.rel * std::fabs(a);
        }
        if(bad)
        {
            ++r.mismatches;
            if(first)
            {
                first = false;
                r.firstIndex = i;
                std::ostringstream os;
                os << "first mismatch at " << i << ": ref " << a << " impl " << b;
                r.message = os.str();
            }
        }
    }
    r.ok = (r.mismatches == 0);
    if(!r.ok)
    {
        std::ostringstream os;
        os << r.mismatches << "/" << ref.size() << " mismatches (abs " << tol.abs << ", rel "
           << tol.rel << ", max abs error " << r.maxAbsError << "); " << r.message;
        r.message = os.str();
    }
    return r;
}

inline ::testing::AssertionResult
    allClose(const std::vector<float>& ref, const std::vector<float>& impl, Tolerance tol)
{
    const auto r = compare(ref, impl, tol);
    return r.ok ? ::testing::AssertionSuccess() : ::testing::AssertionFailure() << r.message;
}

inline ::testing::AssertionResult allClose(const std::vector<float>& ref,
                                           const std::vector<float>& impl,
                                           Dtype dtype = Dtype::FP32)
{
    return allClose(ref, impl, defaultTolerance(dtype));
}

// Convenience for typed host buffers (half, bfloat16, ...) that convert to float.
template <class T>
std::vector<float> toFloats(const T* data, size_t count)
{
    std::vector<float> out(count);
    for(size_t i = 0; i < count; ++i)
    {
        out[i] = static_cast<float>(data[i]);
    }
    return out;
}

} // namespace harness
