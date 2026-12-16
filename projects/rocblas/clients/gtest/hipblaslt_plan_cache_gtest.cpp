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
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICU-
 * LAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
 * OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#include "client_utility.hpp"
#include "rocblas.hpp"
#include "rocblas_data.hpp"
#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "rocblas_vector.hpp"
#include "type_dispatch.hpp"
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

// A rocBLAS handle keeps the hipBLASLt objects of the GEMM problems it has seen and reuses them
// when a problem repeats. A wrong reuse shows as a wrong result, so this test repeats problems
// on one handle while changing, one at a time, what the kept objects depend on and what they do
// not, and compares every result with a host reference.
//
// The data are small integers, so every result is exact in float and double and the comparison
// needs no tolerance, whichever kernel runs.
namespace
{
    struct gemm_problem
    {
        rocblas_operation transA      = rocblas_operation_none;
        rocblas_operation transB      = rocblas_operation_none;
        rocblas_int       m           = 24;
        rocblas_int       n           = 16;
        rocblas_int       k           = 20;
        rocblas_int       pad_a       = 2; // lda = rows of A + pad_a
        rocblas_int       pad_b       = 2;
        rocblas_int       pad_c       = 2;
        rocblas_int       pad_d       = 2; // used when D is not C
        bool              in_place    = true; // D is C
        rocblas_int       batch_count = 0; // 0: rocblas_gemm_ex, otherwise strided batched
        // each batch stride = leading dimension * columns + its pad
        rocblas_stride stride_pad_a = 0, stride_pad_b = 0, stride_pad_c = 0, stride_pad_d = 0;
    };

    // Values in [-3, 3], different for every seed.
    template <typename T>
    void fill(host_vector<T>& x, uint32_t& seed)
    {
        for(size_t i = 0; i < x.size(); i++)
        {
            seed = seed * 1664525u + 1013904223u;
            x[i] = T(int((seed >> 16) % 7) - 3);
        }
    }

    // Runs p once on the handle with data, scalars and device buffers derived from seed, and
    // compares all of D, padding included, with the host result.
    template <typename T>
    void run(rocblas_handle handle, const gemm_problem& p, uint32_t seed, const std::string& what)
    {
        SCOPED_TRACE(what);

        const bool        ta     = p.transA != rocblas_operation_none;
        const bool        tb     = p.transB != rocblas_operation_none;
        const rocblas_int rows_a = ta ? p.k : p.m, cols_a = ta ? p.m : p.k;
        const rocblas_int rows_b = tb ? p.n : p.k, cols_b = tb ? p.k : p.n;
        const rocblas_int lda = rows_a + p.pad_a, ldb = rows_b + p.pad_b, ldc = p.m + p.pad_c;
        const rocblas_int ldd     = p.in_place ? ldc : p.m + p.pad_d;
        const rocblas_int batches = p.batch_count ? p.batch_count : 1;

        const rocblas_stride stride_a = rocblas_stride(lda) * cols_a + p.stride_pad_a;
        const rocblas_stride stride_b = rocblas_stride(ldb) * cols_b + p.stride_pad_b;
        const rocblas_stride stride_c = rocblas_stride(ldc) * p.n + p.stride_pad_c;
        const rocblas_stride stride_d
            = p.in_place ? stride_c : rocblas_stride(ldd) * p.n + p.stride_pad_d;

        host_vector<T> hA(stride_a * batches), hB(stride_b * batches), hC(stride_c * batches);
        host_vector<T> hD(stride_d * batches), hD_gold(stride_d * batches);
        fill(hA, seed);
        fill(hB, seed);
        fill(hC, seed);
        if(p.in_place)
            hD = hC;
        else
            fill(hD, seed);

        const T alpha = T(1 + seed % 3);
        const T beta  = T(int(seed % 5) - 2);

        hD_gold = hD;
        for(rocblas_int b = 0; b < batches; b++)
            for(rocblas_int j = 0; j < p.n; j++)
                for(rocblas_int i = 0; i < p.m; i++)
                {
                    T sum = 0;
                    for(rocblas_int l = 0; l < p.k; l++)
                        sum += hA[b * stride_a + (ta ? l + size_t(i) * lda : i + size_t(l) * lda)]
                               * hB[b * stride_b
                                    + (tb ? j + size_t(l) * ldb : l + size_t(j) * ldb)];
                    hD_gold[b * stride_d + i + size_t(j) * ldd]
                        = alpha * sum + beta * hC[b * stride_c + i + size_t(j) * ldc];
                }

        device_vector<T> dA(hA.size()), dB(hB.size()), dC(hC.size());
        device_vector<T> dD(p.in_place ? 1 : hD.size());
        CHECK_DEVICE_ALLOCATION(dA.memcheck());
        CHECK_DEVICE_ALLOCATION(dB.memcheck());
        CHECK_DEVICE_ALLOCATION(dC.memcheck());
        CHECK_DEVICE_ALLOCATION(dD.memcheck());
        CHECK_HIP_ERROR(dA.transfer_from(hA));
        CHECK_HIP_ERROR(dB.transfer_from(hB));
        CHECK_HIP_ERROR(dC.transfer_from(hC));
        if(!p.in_place)
            CHECK_HIP_ERROR(dD.transfer_from(hD));
        T* d = p.in_place ? static_cast<T*>(dC) : static_cast<T*>(dD);

        const rocblas_datatype type
            = std::is_same_v<T, float> ? rocblas_datatype_f32_r : rocblas_datatype_f64_r;

        CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
        // clang-format off
        if(p.batch_count)
            CHECK_ROCBLAS_ERROR(rocblas_gemm_strided_batched_ex(handle, p.transA, p.transB, p.m, p.n, p.k, &alpha,
                                                                dA, type, lda, stride_a,
                                                                dB, type, ldb, stride_b, &beta,
                                                                dC, type, ldc, stride_c,
                                                                d,  type, ldd, stride_d,
                                                                p.batch_count, type,
                                                                rocblas_gemm_algo_standard, 0, 0));
        else
            CHECK_ROCBLAS_ERROR(rocblas_gemm_ex(handle, p.transA, p.transB, p.m, p.n, p.k, &alpha,
                                                dA, type, lda,
                                                dB, type, ldb, &beta,
                                                dC, type, ldc,
                                                d,  type, ldd,
                                                type, rocblas_gemm_algo_standard, 0, 0));
        // clang-format on

        CHECK_HIP_ERROR(hipMemcpy(hD, d, sizeof(T) * hD.size(), hipMemcpyDeviceToHost));

        size_t mismatches = 0;
        for(size_t i = 0; i < hD.size(); i++)
            mismatches += hD[i] != hD_gold[i];
        EXPECT_EQ(mismatches, 0u) << "of " << hD.size() << " elements of D";
    }

    void testing_hipblaslt_plan_cache_all(const Arguments& arg)
    {
        // arg.use_hipblaslt (YAML) makes these handles prefer hipBLASLt on every architecture.
        rocblas_local_handle handle{arg};
        uint32_t             seed = 1;
        const gemm_problem   base;

        // The same problem again: new data, new scalars, new buffers.
        for(int i = 0; i < 4; i++)
            run<float>(handle, base, seed++, "base problem, call " + std::to_string(i));

        // One value changed at a time, with the others held: where a size changes, the padding
        // is adjusted so the leading dimensions stay. Each variant runs twice (first use, then
        // reuse) with the base problem in between, and once more after all of them have run,
        // so a problem mistaken for another one gives a wrong result.
        struct variant
        {
            std::string  name;
            gemm_problem p;
        };
        std::vector<variant> variants;
        auto                 add = [&](const char* name, const gemm_problem& from, auto change) {
            variants.push_back({name, from});
            change(variants.back().p);
        };
        const auto tr = rocblas_operation_transpose;
        // clang-format off
        add("m",      base, [](auto& p) { p.m++; p.pad_a--; p.pad_c--; });
        add("n",      base, [](auto& p) { p.n++; });
        add("k",      base, [](auto& p) { p.k++; p.pad_b--; });
        add("lda",    base, [](auto& p) { p.pad_a += 3; });
        add("ldb",    base, [](auto& p) { p.pad_b += 5; });
        add("ldc and ldd", base, [](auto& p) { p.pad_c += 7; });
        add("transA", base, [&](auto& p) { p.transA = tr; p.pad_a += p.m - p.k; });
        add("transB", base, [&](auto& p) { p.transB = tr; p.pad_b += p.k - p.n; });

        gemm_problem out_of_place = base;
        out_of_place.in_place     = false;
        add("D is not C", out_of_place, [](auto&) {});
        add("ldc alone",  out_of_place, [](auto& p) { p.pad_c += 4; });
        add("ldd alone",  out_of_place, [](auto& p) { p.pad_d += 6; });

        gemm_problem batched = out_of_place;
        batched.batch_count  = 3;
        add("batch of 3", batched, [](auto&) {});
        add("batch of 1", batched, [](auto& p) { p.batch_count = 1; });
        add("batch of 4", batched, [](auto& p) { p.batch_count = 4; });
        add("stride_a",   batched, [](auto& p) { p.stride_pad_a = 11; });
        add("stride_b",   batched, [](auto& p) { p.stride_pad_b = 13; });
        add("stride_c",   batched, [](auto& p) { p.stride_pad_c = 17; });
        add("stride_d",   batched, [](auto& p) { p.stride_pad_d = 19; });
        // clang-format on
        for(const auto& v : variants)
        {
            run<float>(handle, v.p, seed++, v.name + " changed, first call");
            run<float>(handle, v.p, seed++, v.name + " changed, second call");
            run<float>(handle, base, seed++, "base problem after " + v.name);
        }
        for(const auto& v : variants)
            run<float>(handle, v.p, seed++, v.name + " changed, after all variants");

        // Another data type at the same sizes.
        run<double>(handle, base, seed++, "double, first call");
        run<double>(handle, base, seed++, "double, second call");
        run<float>(handle, base, seed++, "float after double");

        // The handle's device memory size limits the workspace hipBLASLt may choose.
        size_t memory_size = 0;
        CHECK_ROCBLAS_ERROR(rocblas_get_device_memory_size(handle, &memory_size));
        CHECK_ROCBLAS_ERROR(rocblas_set_device_memory_size(handle, 2 * memory_size));
        run<float>(handle, base, seed++, "device memory doubled, first call");
        run<float>(handle, base, seed++, "device memory doubled, second call");
        CHECK_ROCBLAS_ERROR(rocblas_set_device_memory_size(handle, 0));
        run<float>(handle, base, seed++, "device memory reset");

        // More problems than a handle keeps, then all of them again in another order.
        const int    problem_count = 80;
        gemm_problem p             = base;
        for(int i = 0; i < problem_count; i++)
        {
            p.m = 1 + i;
            run<float>(handle, p, seed++, "many problems, first pass, m = " + std::to_string(p.m));
        }
        for(int i = 0; i < problem_count; i++)
        {
            p.m = 1 + (i * 37) % problem_count;
            run<float>(handle, p, seed++, "many problems, second pass, m = " + std::to_string(p.m));
        }

        // Handles do not share what they keep, and destroying one leaves the other usable.
        {
            rocblas_local_handle other{arg};
            run<float>(other, base, seed++, "second handle, first call");
            run<float>(handle, base, seed++, "first handle while a second exists");
            run<float>(other, base, seed++, "second handle, second call");
        }
        run<float>(handle, base, seed++, "first handle after the second was destroyed");
    }

    // By default, this test does not apply to any types.
    // The unnamed second parameter is used for enable_if_t below.
    template <typename, typename = void>
    struct testing_hipblaslt_plan_cache : rocblas_test_invalid
    {
    };

    // The test picks its own types; float anchors the YAML precision so the dispatch and the
    // gpu_arch / os_flags filters see a valid case.
    template <typename T>
    struct testing_hipblaslt_plan_cache<T, std::enable_if_t<std::is_same_v<T, float>>>
        : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            testing_hipblaslt_plan_cache_all(arg);
        }
    };

    struct hipblaslt_plan_cache : RocBLAS_Test<hipblaslt_plan_cache, testing_hipblaslt_plan_cache>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_simple_dispatch<type_filter_functor>(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "hipblaslt_plan_cache");
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            return RocBLAS_TestName<hipblaslt_plan_cache>(arg.name);
        }
    };

    TEST_P(hipblaslt_plan_cache, auxiliary)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_simple_dispatch<testing_hipblaslt_plan_cache>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(hipblaslt_plan_cache)

} // namespace
