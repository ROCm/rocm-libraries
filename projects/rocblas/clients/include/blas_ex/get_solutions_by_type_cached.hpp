/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#pragma once

// The by-type queries are beta APIs: include this header after defining
// ROCBLAS_BETA_FEATURES_API and including testing_common.hpp.
#include "testing_common.hpp"

#include <map>
#include <mutex>
#include <tuple>
#include <vector>

// Get the sorted, unique solution indices from rocblas_gemm_ex_get_solutions_by_type
// (batched == false) or rocblas_gemm_batched_ex_get_solutions_by_type (batched == true).
//
// The by-type list depends only on the types, flags, math mode and device, not on the
// problem sizes, while the backend query can be slow (hipBLASLt takes ~0.4-0.8 s per
// opA/opB combination on gfx942). Query once per combination and reuse the list across
// tests instead of querying it again in every get_solutions test.
//
// TODO: workaround for ROCM-35853 (fixed ~0.4-0.8 s cost per hipblaslt_ext::getAllAlgos()
// call). Once it's fixed, query the by-type list in every test again and remove this helper.
inline rocblas_status get_solutions_by_type_cached(rocblas_handle            handle,
                                                   bool                      batched,
                                                   rocblas_datatype          input_type,
                                                   rocblas_datatype          output_type,
                                                   rocblas_datatype          compute_type,
                                                   uint32_t                  flags,
                                                   std::vector<rocblas_int>& solutions)
{
    rocblas_math_mode math_mode;
    rocblas_status    status = rocblas_get_math_mode(handle, &math_mode);
    if(status != rocblas_status_success)
        return status;

    int device;
    if(hipGetDevice(&device) != hipSuccess)
        return rocblas_status_internal_error;

    using key_t = std::tuple<bool,
                             rocblas_datatype,
                             rocblas_datatype,
                             rocblas_datatype,
                             uint32_t,
                             rocblas_math_mode,
                             int>;
    static std::mutex                                cache_mutex;
    static std::map<key_t, std::vector<rocblas_int>> cache;

    const key_t key{batched, input_type, output_type, compute_type, flags, math_mode, device};

    std::lock_guard<std::mutex> lock(cache_mutex);

    auto it = cache.find(key);
    if(it != cache.end())
    {
        solutions = it->second;
        return rocblas_status_success;
    }

    auto by_type = batched ? rocblas_gemm_batched_ex_get_solutions_by_type
                           : rocblas_gemm_ex_get_solutions_by_type;

    rocblas_int size;
    status = by_type(handle, input_type, output_type, compute_type, flags, nullptr, &size);
    if(status != rocblas_status_success)
        return status;

    solutions.assign(size, 0);
    status = by_type(handle, input_type, output_type, compute_type, flags, solutions.data(), &size);
    if(status != rocblas_status_success)
        return status;

    sorted_unique_solutions(solutions);
    cache.emplace(key, solutions);
    return rocblas_status_success;
}
