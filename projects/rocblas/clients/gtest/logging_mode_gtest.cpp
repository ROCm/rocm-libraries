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

#include "rocblas_data.hpp"
#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "testing_kernel_select.hpp"
#include "testing_logging.hpp"
#include "type_dispatch.hpp"
#include <cctype>
#include <cstring>
#include <type_traits>

namespace
{
    // By default, this test does not apply to any types.
    // The unnamed second parameter is used for enable_if_t below.
    template <typename, typename = void>
    struct logging_testing : rocblas_test_invalid
    {
    };

    // When the condition in the second argument is satisfied, the type combination
    // is valid. When the condition is false, this specialization does not apply.
    template <typename T>
    struct logging_testing<
        T,
        std::enable_if_t<
            std::is_same_v<
                T,
                rocblas_half> || std::is_same_v<T, float> || std::is_same_v<T, double> || rocblas_is_complex<T>>>
        : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "logging"))
                testing_logging<T>(arg);
            else if constexpr(std::is_same_v<T, float>)
            {
                if(!strcmp(arg.function, "logging_write_error"))
                    testing_logging_write_error(arg);
                else if(!strcmp(arg.function, "kernel_select_trsm"))
                    testing_kernel_select_trsm(arg);
                else if(!strcmp(arg.function, "kernel_select_layout"))
                    testing_kernel_select_layout(arg);
                else if(!strcmp(arg.function, "kernel_select_combined"))
                    testing_kernel_select_combined(arg);
                else if(!strcmp(arg.function, "kernel_select_source"))
                    testing_kernel_select_source(arg);
                else if(!strcmp(arg.function, "kernel_select_gemv"))
                    testing_kernel_select_gemv(arg);
                else if(!strcmp(arg.function, "kernel_select_non_hipblaslt"))
                    testing_kernel_select_non_hipblaslt(arg);
                else if(!strcmp(arg.function, "kernel_select_check_only"))
                    testing_kernel_select_check_only(arg);
                else if(!strcmp(arg.function, "kernel_select_hipblaslt_grouped"))
                    testing_kernel_select_hipblaslt_grouped_sgemm(arg);
                else
                    FAIL() << "Internal error: Test called with unknown function: " << arg.function;
            }
            else if constexpr(std::is_same_v<T, rocblas_double_complex>)
            {
                if(!strcmp(arg.function, "kernel_select_hipblaslt_grouped"))
                    testing_kernel_select_hipblaslt_grouped_zgemm(arg);
                else
                    FAIL() << "Internal error: Test called with unknown function: " << arg.function;
            }
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    constexpr char c_kernel_select_prefix[] = "kernel_select_";

    struct logging : RocBLAS_Test<logging, logging_testing>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_simple_dispatch<type_filter_functor>(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "logging") || !strcmp(arg.function, "logging_write_error")
                   || !strncmp(
                       arg.function, c_kernel_select_prefix, sizeof(c_kernel_select_prefix) - 1);
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<logging> name(arg.name);

            if(!strcmp(arg.function, "logging_write_error"))
            {
                name << rocblas_datatype2string(arg.a_type);
                return std::move(name);
            }

            if(strcmp(arg.function, "logging"))
            {
                name << '_' << arg.function + sizeof(c_kernel_select_prefix) - 1 << '_'
                     << rocblas_datatype2string(arg.a_type);
                return std::move(name);
            }

            name << rocblas_datatype2string(arg.a_type);

            name << (arg.pointer_mode_host ? "_hostptr" : "_devptr");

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

    TEST_P(logging, auxiliary_tensile)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_simple_dispatch<logging_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(logging);

} // namespace
