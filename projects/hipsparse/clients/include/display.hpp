/*! \file */
/* ************************************************************************
 * Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

/*! \file
 *  \brief display.hpp provides common testing utilities.
 */

#pragma once
#ifndef DISPLAY_HPP
#define DISPLAY_HPP

#include "hipsparse_arguments.hpp"
#include "hipsparse_routine_parameters.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <hip/hip_complex.h>
#include <hip/hip_runtime_api.h>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <hipsparse.h>

static constexpr const char* s_timing_info_perf          = "GFlop/s";
static constexpr const char* s_timing_info_bandwidth     = "GB/s";
static constexpr const char* s_timing_info_time          = "msec";
static constexpr const char* s_analysis_timing_info_time = "analysis msec";

hipsparseStatus_t hipsparse_record_output_legend(const std::string& s);
hipsparseStatus_t hipsparse_record_output(const std::string& s);
hipsparseStatus_t hipsparse_record_timing(double msec, double gflops, double gbs);
bool              display_timing_info_is_stdout_disabled();
bool              display_timing_info_record_rawdata();

inline auto& operator<<(std::ostream& out, const hipComplex& z)
{
    std::stringstream ss;
    ss << '(' << z.x << ',' << z.y << ')';
    return out << ss.str();
}

inline auto& operator<<(std::ostream& out, const hipDoubleComplex& z)
{
    std::stringstream ss;
    ss << '(' << z.x << ',' << z.y << ')';
    return out << ss.str();
}

struct display_key_t
{
    //
    // Enumerate keys.
    //
    typedef enum enum_
    {
        gflops = 0,
        bandwidth,
        time_ms,
        iters,
        verified,
        function,
        itype,
        jtype,
        a_type,
        b_type,
        c_type,
        x_type,
        y_type,
        compute_type,
        size,
        M,
        N,
        K,
        LD,
        Mb,
        MbA,
        MbC,
        Nb,
        NbA,
        NbC,
        Kb,
        nrhs,
        ell_width,
        ell_nnz,
        coo_nnz,
        nnz,
        nnzA,
        nnzB,
        nnzC,
        nnzb,
        nnzbA,
        nnzbC,
        block_dim,
        row_block_dim,
        row_block_dimA,
        row_block_dimC,
        col_block_dim,
        col_block_dimA,
        col_block_dimC,
        batch_count,
        batch_countA,
        batch_countB,
        batch_countC,
        batch_stride,
        ldb,
        alpha,
        beta,
        percentage,
        threshold,
        trans,
        transA,
        transB,
        transC,
        transX,
        direction,
        order,
        format,
        fill_mode,
        diag_type,
        solve_policy,
        action,
        partition,
        algorithm,
        permute
    } key_t;

    static const char* to_str(key_t key_)
    {
        switch(key_)
        {
        case gflops:
        {
            return s_timing_info_perf;
        }
        case bandwidth:
        {
            return s_timing_info_bandwidth;
        }
        case time_ms:
        {
            return s_timing_info_time;
        }
        case iters:
        {
            return "iters";
        }
        case verified:
        {
            return "verified";
        }
        case function:
        {
            return "function";
        }
        case itype:
        {
            return "itype";
        }
        case jtype:
        {
            return "jtype";
        }
        case a_type:
        {
            return "a_type";
        }
        case b_type:
        {
            return "b_type";
        }
        case c_type:
        {
            return "c_type";
        }
        case x_type:
        {
            return "x_type";
        }
        case y_type:
        {
            return "y_type";
        }
        case compute_type:
        {
            return "compute_type";
        }
        case size:
        {
            return "size";
        }
        case M:
        {
            return "M";
        }
        case N:
        {
            return "N";
        }
        case K:
        {
            return "K";
        }
        case LD:
        {
            return "LD";
        }
        case Mb:
        {
            return "Mb";
        }
        case MbA:
        {
            return "MbA";
        }
        case MbC:
        {
            return "MbC";
        }
        case Nb:
        {
            return "Nb";
        }
        case NbA:
        {
            return "NbA";
        }
        case NbC:
        {
            return "NbC";
        }
        case Kb:
        {
            return "Kb";
        }
        case nrhs:
        {
            return "nrhs";
        }
        case ell_width:
        {
            return "ell_width";
        }
        case ell_nnz:
        {
            return "ell_nnz";
        }
        case coo_nnz:
        {
            return "coo_nnz";
        }
        case nnz:
        {
            return "nnz";
        }
        case nnzA:
        {
            return "nnzA";
        }
        case nnzB:
        {
            return "nnzB";
        }
        case nnzC:
        {
            return "nnzC";
        }
        case nnzb:
        {
            return "nnzb";
        }
        case nnzbA:
        {
            return "nnzbA";
        }
        case nnzbC:
        {
            return "nnzbC";
        }
        case block_dim:
        {
            return "block_dim";
        }
        case row_block_dim:
        {
            return "row_block_dim";
        }
        case row_block_dimA:
        {
            return "row_block_dimA";
        }
        case row_block_dimC:
        {
            return "row_block_dimC";
        }
        case col_block_dim:
        {
            return "col_block_dim";
        }
        case col_block_dimA:
        {
            return "col_block_dimA";
        }
        case col_block_dimC:
        {
            return "col_block_dimC";
        }
        case batch_count:
        {
            return "batch_count";
        }
        case batch_countA:
        {
            return "batch_countA";
        }
        case batch_countB:
        {
            return "batch_countB";
        }
        case batch_countC:
        {
            return "batch_countC";
        }
        case batch_stride:
        {
            return "batch_stride";
        }
        case ldb:
        {
            return "ldb";
        }
        case alpha:
        {
            return "alpha";
        }
        case beta:
        {
            return "beta";
        }
        case percentage:
        {
            return "percentage";
        }
        case threshold:
        {
            return "threshold";
        }
        case trans:
        {
            return "trans";
        }
        case transA:
        {
            return "transA";
        }
        case transB:
        {
            return "transB";
        }
        case transC:
        {
            return "transC";
        }
        case transX:
        {
            return "transX";
        }
        case direction:
        {
            return "dir";
        }
        case order:
        {
            return "order";
        }
        case format:
        {
            return "format";
        }
        case fill_mode:
        {
            return "uplo";
        }
        case diag_type:
        {
            return "diag";
        }
        case solve_policy:
        {
            return "solve_policy";
        }
        case action:
        {
            return "action";
        }
        case partition:
        {
            return "partition";
        }
        case algorithm:
        {
            return "algorithm";
        }
        case permute:
        {
            return "permute";
        }
        default:
        {
            return nullptr;
        }
        }
    }
};

template <typename S>
inline const char* display_to_string(S s)
{
    return s;
};
template <>
inline const char* display_to_string(display_key_t::key_t s)
{
    return display_key_t::to_str(s);
};

// Use the shortest decimal representation that round-trips to the input scalar.
template <typename T>
inline std::string display_scalar(T value)
{
    char       buffer[64];
    const auto result
        = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general);
    return std::string(buffer, result.ptr);
}

template <typename T>
inline std::string display_timing_info_value(T value, bool is_result)
{
    if constexpr(std::is_same_v<T, hipComplex> || std::is_same_v<T, hipDoubleComplex>)
    {
        return "(" + display_scalar(value.x) + "," + display_scalar(value.y) + ")";
    }
    else if constexpr(std::is_floating_point_v<T>)
    {
        if(!is_result)
            return display_scalar(value);
    }

    std::ostringstream out;
    if(is_result)
        out << std::fixed << std::setprecision(2);
    out << value;
    return out.str();
}

template <typename S, typename T, typename... Ts>
inline void display_timing_info_columns(std::ostream& legend,
                                        std::ostream& values,
                                        int           min_width,
                                        bool          params_only,
                                        S             key,
                                        T             value,
                                        Ts... ts)
{
    const char* name      = display_to_string(key);
    const bool  is_result = !strcmp(name, s_timing_info_perf)
                           || !strcmp(name, s_timing_info_bandwidth)
                           || !strcmp(name, s_timing_info_time);
    if(!params_only)
    {
        const auto text  = display_timing_info_value(value, is_result);
        const int  width = std::max(min_width, static_cast<int>(text.size()) + 4);
        legend << std::left << std::setw(width) << name;
        values << std::left << std::setw(width) << text;
    }
    else if(!is_result)
    {
        legend << ' ' << name;
        values << ' ' << display_timing_info_value(value, false);
    }

    if constexpr(sizeof...(ts) != 0)
        display_timing_info_columns(legend, values, min_width, params_only, ts...);
}

template <typename T>
inline void grab_results(double values[3], display_key_t::key_t key, T t)
{
}

template <>
inline void grab_results<double>(double values[3], display_key_t::key_t key, double t)
{
    const char* name = display_to_string(key);
    if(!strcmp(name, s_timing_info_perf))
    {
        values[1] = t;
    }
    else if(!strcmp(name, s_timing_info_bandwidth))
    {
        values[2] = t;
    }
    else if(!strcmp(name, s_timing_info_time))
    {
        values[0] = t;
    }
}

template <typename T>
inline void grab_results(double values[3], const char* name, T t)
{
}

template <>
inline void grab_results<double>(double values[3], const char* name, double t)
{
    if(!strcmp(name, s_timing_info_perf))
    {
        values[1] = t;
    }
    else if(!strcmp(name, s_timing_info_bandwidth))
    {
        values[2] = t;
    }
    else if(!strcmp(name, s_timing_info_time))
    {
        values[0] = t;
    }
}

template <typename S, typename T, typename... Ts>
inline void display_timing_info_grab_results(double values[3], S name, T t)
{
    grab_results(values, name, t);
}

template <typename S, typename T, typename... Ts>
inline void display_timing_info_grab_results(double values[3], S name, T t, Ts... ts)
{
    grab_results(values, name, t);
    display_timing_info_grab_results(values, ts...);
}

template <typename S, typename T, typename... Ts>
inline void display_timing_info_max_size_strings(int mx[1], S name_, T t)
{
    const char* name = display_to_string(name_);
    int         len  = strlen(name);
    mx[0]            = std::max(len, mx[0]);
}

template <typename S, typename T, typename... Ts>
inline void display_timing_info_max_size_strings(int mx[1], S name_, T t, Ts... ts)
{
    const char* name = display_to_string(name_);
    int         len  = strlen(name);
    mx[0]            = std::max(len, mx[0]);
    display_timing_info_max_size_strings(mx, ts...);
}

// Most inputs can be printed directly from Arguments. Matrix loaders can change
// dimensions, and the API sees scalars converted to the compute type. Supply
// those values at the call site without repeating the rest of the declaration.
struct benchmark_column
{
    const char* name;
    std::string text;

    template <typename T>
    benchmark_column(hipsparse_parameters::parameter field, T value)
        : name(field.label)
        , text(display_timing_info_value(value, false))
    {
    }
};

struct benchmark_columns
{
    std::vector<benchmark_column> inputs, types;

    benchmark_columns() = default;

    benchmark_columns(const Arguments&                        arg,
                      const hipsparse_parameters::routine&    routine,
                      std::initializer_list<benchmark_column> resolved)
    {
        const auto append = [&](auto& columns, hipsparse_parameters::list fields) {
            for(const auto& field : fields)
            {
                if(!field.label)
                    continue;
                const auto it
                    = std::find_if(resolved.begin(), resolved.end(), [&](const auto& col) {
                          return std::strcmp(field.label, col.name) == 0;
                      });
                if(it != resolved.end())
                    columns.push_back(*it);
                else
                    std::visit(
                        [&](auto value) {
                            if constexpr(std::is_same_v<decltype(value), bool>)
                                columns.emplace_back(field, value ? "yes" : "no");
                            else
                                columns.emplace_back(field, value);
                        },
                        field.get(arg));
            }
        };
        append(inputs, routine.fields);
        append(types, routine.types);
    }
};

template <typename S, typename... Ts>
inline void display_benchmark_columns(std::ostream&            legend,
                                      std::ostream&            values,
                                      int                      min_width,
                                      bool                     params_only,
                                      const benchmark_columns& columns,
                                      S                        name,
                                      Ts... ts)
{
    const auto print = [&](const auto& fields) {
        for(const auto& col : fields)
            display_timing_info_columns(legend, values, min_width, params_only, col.name, col.text);
    };
    print(columns.inputs);
    display_timing_info_columns(legend, values, min_width, params_only, name, ts...);
    print(columns.types);
}

// Some test drivers return early (e.g. on a zero pivot). Distinguish that
// from a completed benchmark whose measured duration rounds to zero.
inline thread_local size_t hipsparse_timing_count = 0;

template <typename S, typename... Ts>
inline void display_timing_info_impl(const benchmark_columns& columns, S name, Ts... ts)
{
    double results[3]{};
    display_timing_info_grab_results(results, name, ts...);
    if(hipsparse_record_timing(results[0], results[1], results[2]) != HIPSPARSE_STATUS_SUCCESS)
        throw std::runtime_error("Failed to record benchmark timing");
    ++hipsparse_timing_count;

    // A sweep can request both the compact JSON parameters and the full timing table.
    if(display_timing_info_record_rawdata())
    {
        std::ostringstream legend, values;
        display_benchmark_columns(legend, values, 0, true, columns, name, ts...);
        if(hipsparse_record_output_legend(legend.str()) != HIPSPARSE_STATUS_SUCCESS
           || hipsparse_record_output(values.str()) != HIPSPARSE_STATUS_SUCCESS)
            throw std::runtime_error("Failed to record benchmark parameters");
    }
    if(!display_timing_info_is_stdout_disabled())
    {
        int max_label = 0;
        display_timing_info_max_size_strings(&max_label, name, ts...);
        for(const auto* fields : {&columns.inputs, &columns.types})
            for(const auto& col : *fields)
                max_label = std::max(max_label, static_cast<int>(std::strlen(col.name)));

        std::ostringstream legend, values;
        display_benchmark_columns(legend, values, max_label + 4, false, columns, name, ts...);
        std::cout << legend.str() << '\n' << values.str() << std::endl;
    }
}

template <typename... Ts>
inline void display_timing_info_main(Ts... args)
{
    display_timing_info_impl({}, args...);
}

template <typename... Ts>
inline void display_timing_info_with_verification(const Arguments&                        arg,
                                                  bool                                    verified,
                                                  const hipsparse_parameters::routine&    routine,
                                                  std::initializer_list<benchmark_column> resolved,
                                                  Ts... measurements)
{
    display_timing_info_impl(benchmark_columns(arg, routine, resolved),
                             measurements...,
                             display_key_t::iters,
                             arg.iters,
                             display_key_t::verified,
                             !arg.unit_check ? "no" : (verified ? "yes" : "skipped"),
                             display_key_t::function,
                             arg.function);
}

template <typename... Ts>
inline void display_timing_info_with_parameters(const Arguments&                        arg,
                                                const hipsparse_parameters::routine&    routine,
                                                std::initializer_list<benchmark_column> resolved,
                                                Ts... measurements)
{
    display_timing_info_with_verification(arg, arg.unit_check, routine, resolved, measurements...);
}

inline void hipsparse_get_matrixname(const char* f, char* name)
{
    int n = 0;
    while(f[n] != '\0')
        ++n;
    int cdir = 0;
    for(int i = 0; i < n; ++i)
    {
        if(f[i] == '/' || f[i] == '\\')
        {
            cdir = i + 1;
        }
    }
    int ddir = cdir;
    for(int i = cdir; i < n; ++i)
    {
        if(f[i] == '.')
        {
            ddir = i;
        }
    }

    if(ddir == cdir)
    {
        ddir = n;
    }

    for(int i = cdir; i < ddir; ++i)
    {
        name[i - cdir] = f[i];
    }
    name[ddir - cdir] = '\0';
}

#define display_timing_info(...)                                                 \
    do                                                                           \
    {                                                                            \
        display_timing_info_main(__VA_ARGS__,                                    \
                                 display_key_t::iters,                           \
                                 argus.iters,                                    \
                                 display_key_t::verified,                        \
                                 (argus.unit_check ? "yes" : "no"),              \
                                 display_key_t::function,                        \
                                 &argus.function[0],                             \
                                 display_key_t::itype,                           \
                                 hipsparse_indextype2string(argus.index_type_I), \
                                 display_key_t::jtype,                           \
                                 hipsparse_indextype2string(argus.index_type_J), \
                                 display_key_t::a_type,                          \
                                 hipsparse_datatype2string(argus.a_type),        \
                                 display_key_t::b_type,                          \
                                 hipsparse_datatype2string(argus.b_type),        \
                                 display_key_t::c_type,                          \
                                 hipsparse_datatype2string(argus.c_type),        \
                                 display_key_t::x_type,                          \
                                 hipsparse_datatype2string(argus.x_type),        \
                                 display_key_t::y_type,                          \
                                 hipsparse_datatype2string(argus.y_type),        \
                                 display_key_t::compute_type,                    \
                                 hipsparse_datatype2string(argus.compute_type)); \
    } while(false)

#endif // DISPLAY_HPP
