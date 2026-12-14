/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include "blas1_gtest.hpp"

#include "blas1/common_rot.hpp"

#include <cmath>
#include <limits>

namespace
{

    // ----------------------------------------------------------------------------
    // BLAS1 testing template
    // ----------------------------------------------------------------------------
    template <template <typename...> class FILTER, blas1 BLAS1>
    struct rot_test_template : public RocBLAS_Test<rot_test_template<FILTER, BLAS1>, FILTER>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_blas1_dispatch<rot_test_template::template type_filter_functor>(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg);

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<rot_test_template> name(arg.name);
            name << rocblas_datatype2string(arg.a_type);

            if(strstr(arg.function, "_bad_arg") != nullptr)
            {
                name << "_bad_arg";
            }
            else
            {
                constexpr bool is_rot   = (BLAS1 == blas1::rot || BLAS1 == blas1::rot_batched
                                         || BLAS1 == blas1::rot_strided_batched);
                constexpr bool is_rotg  = (BLAS1 == blas1::rotg || BLAS1 == blas1::rotg_batched
                                          || BLAS1 == blas1::rotg_strided_batched);
                constexpr bool is_rotmg = (BLAS1 == blas1::rotmg || BLAS1 == blas1::rotmg_batched
                                           || BLAS1 == blas1::rotmg_strided_batched);
                constexpr bool is_batched
                    = (BLAS1 == blas1::rot_batched || BLAS1 == blas1::rotm_batched
                       || BLAS1 == blas1::rotg_batched || BLAS1 == blas1::rotmg_batched);
                constexpr bool is_strided
                    = (BLAS1 == blas1::rot_strided_batched || BLAS1 == blas1::rotm_strided_batched
                       || BLAS1 == blas1::rotg_strided_batched
                       || BLAS1 == blas1::rotmg_strided_batched);

                if((is_rotg || is_rot) && arg.a_type != arg.b_type)
                    name << '_' << rocblas_datatype2string(arg.b_type);
                if(is_rot && arg.compute_type != arg.a_type)
                    name << '_' << rocblas_datatype2string(arg.compute_type);

                if(!is_rotg && !is_rotmg)
                {
                    name << '_' << arg.N;

                    name << '_' << arg.incx;
                }

                if(is_strided && !is_rotg)
                {
                    name << '_' << arg.stride_x;
                }

                if(is_rot || BLAS1 == blas1::rotm || BLAS1 == blas1::rotm_batched
                   || BLAS1 == blas1::rotm_strided_batched)
                {
                    name << '_' << arg.incy;
                }

                if(BLAS1 == blas1::rot_strided_batched || BLAS1 == blas1::rotm_strided_batched)
                {
                    name << '_' << arg.stride_y;
                }

                if(BLAS1 == blas1::rotg_strided_batched)
                {
                    name << '_' << arg.stride_a << '_' << arg.stride_b << '_' << arg.stride_c << '_'
                         << arg.stride_d;
                }

                if(BLAS1 == blas1::rotm_strided_batched || BLAS1 == blas1::rotmg_strided_batched)
                {
                    name << '_' << arg.stride_c;
                }

                if(is_batched || is_strided)
                {
                    name << "_" << arg.batch_count;
                }
            }

            if(arg.api & c_API_64)
            {
                name << "_I64";
            }
            if(arg.api & c_API_FORTRAN)
            {
                name << "_F";
            }

            return std::move(name);
        }
    };

    // This tells whether the BLAS1 tests are enabled
    template <blas1 BLAS1, typename Ti, typename To, typename Tc>
    using rot_enabled = std::integral_constant<
        bool,
        ((BLAS1 == blas1::rot || BLAS1 == blas1::rot_batched || BLAS1 == blas1::rot_strided_batched)
         && ((std::is_same_v<Ti, float> && std::is_same_v<Ti, To> && std::is_same_v<To, Tc>)
             || (std::is_same_v<Ti, double> && std::is_same_v<Ti, To> && std::is_same_v<To, Tc>)
             || (std::is_same_v<
                     Ti,
                     rocblas_float_complex> && std::is_same_v<To, float> && std::is_same_v<Tc, rocblas_float_complex>)
             || (std::is_same_v<
                     Ti,
                     rocblas_float_complex> && std::is_same_v<To, float> && std::is_same_v<Tc, float>)
             || (std::is_same_v<
                     Ti,
                     rocblas_double_complex> && std::is_same_v<To, double> && std::is_same_v<Tc, rocblas_double_complex>)
             || (std::is_same_v<
                     Ti,
                     rocblas_double_complex> && std::is_same_v<To, double> && std::is_same_v<Tc, double>)))

            || ((BLAS1 == blas1::rotg || BLAS1 == blas1::rotg_batched
                 || BLAS1 == blas1::rotg_strided_batched)
                && std::is_same_v<To, Tc> && ((std::is_same_v<Ti, float> && std::is_same_v<Ti, To>) || (std::is_same_v<Ti, double> && std::is_same_v<Ti, To>) || (std::is_same_v<Ti, rocblas_float_complex> && std::is_same_v<To, float>) || (std::is_same_v<Ti, rocblas_double_complex> && std::is_same_v<To, double>)))

            || ((BLAS1 == blas1::rotm || BLAS1 == blas1::rotm_batched
                 || BLAS1 == blas1::rotm_strided_batched)
                && std::is_same_v<
                    To,
                    Ti> && std::is_same_v<To, Tc> && (std::is_same_v<Ti, float> || std::is_same_v<Ti, double>))

            || ((BLAS1 == blas1::rotmg || BLAS1 == blas1::rotmg_batched
                 || BLAS1 == blas1::rotmg_strided_batched)
                && std::is_same_v<
                    To,
                    Ti> && std::is_same_v<To, Tc> && (std::is_same_v<Ti, float> || std::is_same_v<Ti, double>))>;

// Creates tests for one of the BLAS 1 functions
// ARG passes 1-3 template arguments to the testing_* function
#define BLAS1_TESTING(NAME, ARG)                                                             \
    struct blas1_##NAME                                                                      \
    {                                                                                        \
        template <typename Ti, typename To = Ti, typename Tc = To, typename = void>          \
        struct testing : rocblas_test_invalid                                                \
        {                                                                                    \
        };                                                                                   \
                                                                                             \
        template <typename Ti, typename To, typename Tc>                                     \
        struct testing<Ti, To, Tc, std::enable_if_t<rot_enabled<blas1::NAME, Ti, To, Tc>{}>> \
            : rocblas_test_valid                                                             \
        {                                                                                    \
            void operator()(const Arguments& arg)                                            \
            {                                                                                \
                if(!strcmp(arg.function, #NAME))                                             \
                    testing_##NAME<ARG(Ti, To, Tc)>(arg);                                    \
                else if(!strcmp(arg.function, #NAME "_bad_arg"))                             \
                    testing_##NAME##_bad_arg<ARG(Ti, To, Tc)>(arg);                          \
                else                                                                         \
                    FAIL() << "Internal error: Test called with unknown function: "          \
                           << arg.function;                                                  \
            }                                                                                \
        };                                                                                   \
    };                                                                                       \
                                                                                             \
    using NAME = rot_test_template<blas1_##NAME::template testing, blas1::NAME>;             \
                                                                                             \
    template <>                                                                              \
    inline bool NAME::function_filter(const Arguments& arg)                                  \
    {                                                                                        \
        return !strcmp(arg.function, #NAME) || !strcmp(arg.function, #NAME "_bad_arg");      \
    }                                                                                        \
                                                                                             \
    TEST_P(NAME, blas1)                                                                      \
    {                                                                                        \
        RUN_TEST_ON_THREADS_STREAMS(                                                         \
            rocblas_blas1_dispatch<blas1_##NAME::template testing>(GetParam()));             \
    }                                                                                        \
                                                                                             \
    INSTANTIATE_TEST_CATEGORIES(NAME)

#define ARG1(Ti, To, Tc) Ti
#define ARG2(Ti, To, Tc) Ti, To
#define ARG3(Ti, To, Tc) Ti, To, Tc

    BLAS1_TESTING(rot, ARG3)
    BLAS1_TESTING(rot_batched, ARG3)
    BLAS1_TESTING(rot_strided_batched, ARG3)
    BLAS1_TESTING(rotg, ARG2)
    BLAS1_TESTING(rotg_batched, ARG2)
    BLAS1_TESTING(rotg_strided_batched, ARG2)
    BLAS1_TESTING(rotm, ARG1)
    BLAS1_TESTING(rotm_batched, ARG1)
    BLAS1_TESTING(rotm_strided_batched, ARG1)
    BLAS1_TESTING(rotmg, ARG1)
    BLAS1_TESTING(rotmg_batched, ARG1)
    BLAS1_TESTING(rotmg_strided_batched, ARG1)

    // rotg outputs for inputs that the YAML suites cannot express: infinities, signed zeros, and
    // subnormal or overflowing magnitudes. The expected values are exact unless stated otherwise.
    // Each case runs with host and device pointer modes, which use the host and device code paths.

    rocblas_status call_rotg(rocblas_handle h, float* a, float* b, float* c, float* s)
    {
        return rocblas_srotg(h, a, b, c, s);
    }
    rocblas_status call_rotg(rocblas_handle h, double* a, double* b, double* c, double* s)
    {
        return rocblas_drotg(h, a, b, c, s);
    }
    rocblas_status call_rotg(rocblas_handle         h,
                             rocblas_float_complex* a,
                             rocblas_float_complex* b,
                             float*                 c,
                             rocblas_float_complex* s)
    {
        return rocblas_crotg(h, a, b, c, s);
    }
    rocblas_status call_rotg(rocblas_handle          h,
                             rocblas_double_complex* a,
                             rocblas_double_complex* b,
                             double*                 c,
                             rocblas_double_complex* s)
    {
        return rocblas_zrotg(h, a, b, c, s);
    }

    template <typename T, typename U>
    struct rotg_result
    {
        T a, b;
        U c;
        T s;
    };

    template <typename T, typename U>
    rotg_result<T, U> run_rotg(T a, T b, rocblas_pointer_mode mode)
    {
        rocblas_local_handle handle;
        rotg_result<T, U>    r{a, b, U(0), T(0)};
        // The inputs are infinite or subnormal on purpose, which ROCBLAS_CHECK_NUMERICS would reject
        static_cast<rocblas_handle>(handle)->check_numerics = rocblas_check_numerics_mode_no_check;
        EXPECT_EQ(rocblas_status_success, rocblas_set_pointer_mode(handle, mode));
        if(mode == rocblas_pointer_mode_host)
        {
            EXPECT_EQ(rocblas_status_success, call_rotg(handle, &r.a, &r.b, &r.c, &r.s));
            return r;
        }

        T* da = nullptr;
        T* db = nullptr;
        U* dc = nullptr;
        T* ds = nullptr;
        EXPECT_EQ(hipSuccess, hipMalloc(&da, sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&db, sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMalloc(&dc, sizeof(U)));
        EXPECT_EQ(hipSuccess, hipMalloc(&ds, sizeof(T)));
        EXPECT_EQ(hipSuccess, hipMemcpy(da, &r.a, sizeof(T), hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess, hipMemcpy(db, &r.b, sizeof(T), hipMemcpyHostToDevice));
        EXPECT_EQ(rocblas_status_success, call_rotg(handle, da, db, dc, ds));
        EXPECT_EQ(hipSuccess, hipMemcpy(&r.a, da, sizeof(T), hipMemcpyDeviceToHost));
        EXPECT_EQ(hipSuccess, hipMemcpy(&r.b, db, sizeof(T), hipMemcpyDeviceToHost));
        EXPECT_EQ(hipSuccess, hipMemcpy(&r.c, dc, sizeof(U), hipMemcpyDeviceToHost));
        EXPECT_EQ(hipSuccess, hipMemcpy(&r.s, ds, sizeof(T), hipMemcpyDeviceToHost));
        EXPECT_EQ(hipSuccess, hipFree(da));
        EXPECT_EQ(hipSuccess, hipFree(db));
        EXPECT_EQ(hipSuccess, hipFree(dc));
        EXPECT_EQ(hipSuccess, hipFree(ds));
        return r;
    }

    const char* mode_name(rocblas_pointer_mode mode)
    {
        return mode == rocblas_pointer_mode_host ? "host pointer mode" : "device pointer mode";
    }

    // Equal, including the sign of zero
    template <typename T>
    bool same(T x, T y)
    {
        return x == y && std::signbit(x) == std::signbit(y);
    }

    template <typename T>
    bool near(T x, T y)
    {
        return std::abs(x - y) <= 4 * std::numeric_limits<T>::epsilon() * std::abs(y);
    }

    template <typename T>
    void real_rotg_special_values()
    {
        const T inf = std::numeric_limits<T>::infinity();
        struct
        {
            T a, b;
            T r, z, c, s;
        } cases[] = {
            // b == 0: c = 1, s = 0, r = a (keeping its sign), z = 0
            {T(0), T(0), T(0), T(0), T(1), T(0)},
            {-T(0), T(0), -T(0), T(0), T(1), T(0)},
            {T(-3), T(0), T(-3), T(0), T(1), T(0)},
            {inf, T(0), inf, T(0), T(1), T(0)},
            {-inf, -T(0), -inf, T(0), T(1), T(0)},
            // a == 0, b != 0: c = 0, s = 1, r = b, z = 1
            {T(0), T(-3), T(-3), T(1), T(0), T(1)},
            {T(0), inf, inf, T(1), T(0), T(1)},
            {-T(0), -inf, -inf, T(1), T(0), T(1)},
        };
        for(auto mode : {rocblas_pointer_mode_host, rocblas_pointer_mode_device})
            for(auto& t : cases)
            {
                auto r = run_rotg<T, T>(t.a, t.b, mode);
                EXPECT_TRUE(same(r.a, t.r) && same(r.b, t.z) && same(r.c, t.c) && same(r.s, t.s))
                    << mode_name(mode) << ": a=" << double(t.a) << " b=" << double(t.b)
                    << " gave r=" << double(r.a) << " z=" << double(r.b) << " c=" << double(r.c)
                    << " s=" << double(r.s);
            }
    }

    template <typename T, typename U>
    void complex_rotg_special_values()
    {
        const U mx     = std::numeric_limits<U>::max();
        const U sqrt12 = std::sqrt(U(0.5));
        struct
        {
            T    a, b;
            T    r;
            U    c;
            T    s;
            bool exact;
        } cases[] = {
            // b == 0: c = 1, s = 0, r = a
            {T(0, 0), T(0, 0), T(0, 0), U(1), T(0, 0), true},
            {T(3, 4), T(0, 0), T(3, 4), U(1), T(0, 0), true},
            // a == 0, b != 0: c = 0, r = |b| is real, s = conj(b) / |b|
            {T(0, 0), T(0, 2), T(2, 0), U(0), T(0, -1), true},
            {T(0, 0), T(-4, 0), T(4, 0), U(0), T(-1, 0), true},
            // |r| overflows: r is infinite, but c and s are still accurate
            {T(mx, 0),
             T(mx, 0),
             T(std::numeric_limits<U>::infinity(), 0),
             sqrt12,
             T(sqrt12, 0),
             false},
        };
        for(auto mode : {rocblas_pointer_mode_host, rocblas_pointer_mode_device})
            for(auto& t : cases)
            {
                auto r  = run_rotg<T, U>(t.a, t.b, mode);
                bool ok = t.exact
                              ? r.a == t.r && r.c == t.c && r.s == t.s
                              : r.a == t.r && near(r.c, t.c) && near(std::real(r.s), std::real(t.s))
                                    && std::imag(r.s) == std::imag(t.s);
                EXPECT_TRUE(ok) << mode_name(mode) << ": a=" << t.a << " b=" << t.b
                                << " gave r=" << r.a << " c=" << r.c << " s=" << r.s;
            }
    }

    // TEST_P, not TEST: googletest registers plain TEST suites before any TEST_P suite, so they
    // would run ahead of the multiheaded test, which must be the first to initialize rocBLAS.
    // TEST_P suites run in link order, after multiheaded_gtest.cpp.
    struct quick_rotg_special_values : testing::TestWithParam<int>
    {
    };

    TEST_P(quick_rotg_special_values, real)
    {
        real_rotg_special_values<float>();
        real_rotg_special_values<double>();
    }

    TEST_P(quick_rotg_special_values, complex)
    {
        complex_rotg_special_values<rocblas_float_complex, float>();
        complex_rotg_special_values<rocblas_double_complex, double>();
    }

    // A subnormal |a| used to give NaN: dividing a complex number by a subnormal real overflowed
    TEST_P(quick_rotg_special_values, complex_subnormal_a)
    {
        using T = rocblas_double_complex;
        for(auto mode : {rocblas_pointer_mode_host, rocblas_pointer_mode_device})
        {
            auto r = run_rotg<T, double>(
                T(std::numeric_limits<double>::denorm_min(), 0), T(1, 0), mode);
            EXPECT_TRUE(r.a == T(1, 0) && r.s == T(1, 0)
                        && r.c == std::numeric_limits<double>::denorm_min())
                << mode_name(mode) << ": gave r=" << r.a << " c=" << r.c << " s=" << r.s;
        }
    }

    INSTANTIATE_TEST_SUITE_P(quick, quick_rotg_special_values, testing::Values(0));

} // namespace
