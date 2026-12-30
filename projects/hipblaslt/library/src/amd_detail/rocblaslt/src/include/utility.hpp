/*! \file */
/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Why doesn't this header use a namespace?

#pragma once

#include "handle.h"
#include "logging.h"
#include <algorithm>
#include <csignal>
#include <cstddef>
#include <exception>
#include <hip/hip_runtime_api.h>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <utility>

#pragma STDC CX_LIMITED_RANGE ON

inline std::mutex log_mutex;

inline bool isAligned(const void* pointer, size_t byte_count)
{
    return reinterpret_cast<uintptr_t>(pointer) % byte_count == 0;
}

// Launches kernel and returns that launch's own status, which hipGetLastError
// cannot give: it also returns an error the caller left pending. The arguments
// are converted to the kernel's parameter types first, so a missing or extra
// argument, or one that does not convert, fails to compile rather than handing
// hipLaunchKernel's untyped argument list a wrong address.
template <typename... Params, typename... Args>
hipError_t rocblaslt_launch_kernel(void (*kernel)(Params...),
                                   dim3        grid,
                                   dim3        block,
                                   size_t      sharedMemBytes,
                                   hipStream_t stream,
                                   Args&&... args)
{
    static_assert(sizeof...(Params) == sizeof...(Args),
                  "the arguments must match the kernel's parameters");
    std::tuple<std::decay_t<Params>...> typed{std::forward<Args>(args)...};
    void* addresses[sizeof...(Params) > 0 ? sizeof...(Params) : 1] = {};
    std::apply(
        [&](auto&... arg) {
            size_t i = 0;
            ((addresses[i++] = static_cast<void*>(&arg)), ...);
        },
        typed);
    return hipLaunchKernel(
        reinterpret_cast<const void*>(kernel), grid, block, addresses, sharedMemBytes, stream);
}

bool rocblaslt_is_complex_datatype(hipDataType type);

constexpr const char* rocblaslt_compute_type_string(rocblaslt_compute_type type)
{
    switch(type)
    {
    case rocblaslt_compute_f16:
        return "f16_r";
    case rocblaslt_compute_f32:
        return "f32_r";
    case rocblaslt_compute_f32_fast_xf32:
        return "xf32_r";
    case rocblaslt_compute_i32:
        return "i32_r";
    case rocblaslt_compute_f64:
        return "f64_r";
    case rocblaslt_compute_f32_fast_f16:
        return "f32_f16_r";
    case rocblaslt_compute_f32_fast_bf16:
        return "f32_bf16_r";
    case rocblaslt_compute_f32_fast_f8:
        return "f32_f8_r";
    case rocblaslt_compute_f32_fast_f8_fnuz:
        return "f32_f8_fnuz_r";
    case rocblaslt_compute_f32_fast_bf8:
        return "f32_bf8_fnuz_r";
    case rocblaslt_compute_f32_fast_bf8_fnuz:
        return "f32_bf8_r";
    case rocblaslt_compute_f32_fast_f8bf8:
        return "f32_f8bf8_r";
    case rocblaslt_compute_f32_fast_f8bf8_fnuz:
        return "f32_f8bf8_fnuz_r";
    case rocblaslt_compute_f32_fast_bf8f8:
        return "f32_bf8f8_r";
    case rocblaslt_compute_f32_fast_bf8f8_fnuz:
        return "f32_bf8f8_fnuz_r";
    case rocblaslt_compute_f64_emulated_fixedpoint:
        return "f64_emulated_fixedpoint_r";
    case rocblaslt_compute_f32_emulated_fixedpoint:
        return "f32_emulated_fixedpoint_r";
    default:
        return "invalidType";
    }
}

/* =========================================================================
 * Fixed-point (Ozaki Scheme II, INT8) emulated compute types.
 *
 * These helpers are deliberately named "FixedPoint" to distinguish them from
 * other emulation schemes (e.g. BF16x9 FP32 emulation).
 * ========================================================================= */

/* True for the compute types that request fixed-point GEMM emulation. */
constexpr bool isFixedPointEmulatedComputeType(rocblaslt_compute_type type)
{
    return type == rocblaslt_compute_f64_emulated_fixedpoint
           || type == rocblaslt_compute_f32_emulated_fixedpoint;
}

/* Data type (A/B/C/D) emulated by a fixed-point emulated compute type, or the
 * data type that a plain compute type may emulate via the env-var path:
 *   f64_emulated_fixedpoint, f64 -> HIP_R_64F
 *   f32_emulated_fixedpoint, f32 -> HIP_R_32F
 *   anything else               -> HIPBLASLT_DATATYPE_INVALID                 */
constexpr hipDataType fixedPointEmulatedComputeDataType(rocblaslt_compute_type type)
{
    switch(type)
    {
    case rocblaslt_compute_f64_emulated_fixedpoint:
    case rocblaslt_compute_f64:
        return HIP_R_64F;
    case rocblaslt_compute_f32_emulated_fixedpoint:
    case rocblaslt_compute_f32:
        return HIP_R_32F;
    default:
        return HIPBLASLT_DATATYPE_INVALID;
    }
}

/* Native (Tensile) compute type used for the non-emulated / fallback path.
 * Fixed-point emulated types map to f64 / f32; all others are unchanged.     */
constexpr rocblaslt_compute_type fixedPointEmulationNativeComputeType(rocblaslt_compute_type type)
{
    switch(type)
    {
    case rocblaslt_compute_f64_emulated_fixedpoint:
        return rocblaslt_compute_f64;
    case rocblaslt_compute_f32_emulated_fixedpoint:
        return rocblaslt_compute_f32;
    default:
        return type;
    }
}

template <typename>
constexpr inline char rocblaslt_precision_string[] = "invalid";
template <>
constexpr inline char rocblaslt_precision_string<rocblaslt_bfloat16>[] = "bf16_r";
template <>
constexpr inline char rocblaslt_precision_string<rocblaslt_half>[] = "f16_r";
template <>
constexpr inline char rocblaslt_precision_string<float>[] = "f32_r";
template <>
constexpr inline char rocblaslt_precision_string<double>[] = "f64_r";
template <>
constexpr inline char rocblaslt_precision_string<int8_t>[] = "i8_r";
template <>
constexpr inline char rocblaslt_precision_string<uint8_t>[] = "u8_r";
template <>
constexpr inline char rocblaslt_precision_string<int32_t>[] = "i32_r";
template <>
constexpr inline char rocblaslt_precision_string<uint32_t>[] = "u32_r";

std::string prefix(const char* layer, const char* caller);

const char* hipDataType_to_string(hipDataType type);

const char* hipDataType_to_bench_string(hipDataType type);

const char* rocblaslt_compute_type_to_string(rocblaslt_compute_type type);

const char* rocblaslt_matrix_layout_attributes_to_string(rocblaslt_matrix_layout_attribute_ type);

const char* rocblaslt_matmul_desc_attributes_to_string(rocblaslt_matmul_desc_attributes type);

const char* hipblasOperation_to_string(hipblasOperation_t op);

const char* rocblaslt_scaling_format_to_string(RocblasltContractionProblem::ScalingFormat type);

const char* rocblaslt_layer_mode2string(rocblaslt_layer_mode layer_mode);

const char* rocblaslt_epilogue_to_string(rocblaslt_epilogue epilogue);

std::string rocblaslt_matrix_layout_to_string(rocblaslt_matrix_layout mat);

std::string rocblaslt_matmul_desc_to_string(rocblaslt_matmul_desc matmul_desc);

std::ostream* get_logger_os();
uint32_t      get_logger_layer_mode();

template <typename H, typename... Ts>
void log_base(rocblaslt_layer_mode layer_mode, const char* func, H head, Ts&&... xs)
{
    if(get_logger_layer_mode() & layer_mode)
    {
        std::lock_guard<std::mutex> lock(log_mutex);
        std::string                 comma_separator = " ";

        std::ostream* os = get_logger_os();

        std::string prefix_str = prefix(rocblaslt_layer_mode2string(layer_mode), func);

        log_arguments(*os, comma_separator, prefix_str, head, std::forward<Ts>(xs)...);
    }
}

template <typename H, typename... Ts>
void log_error(const char* func, H head, Ts&&... xs)
{
    log_base(rocblaslt_layer_mode_log_error, func, head, std::forward<Ts>(xs)...);
}

// Runs `write`, a logging call, and drops anything it throws. The log stream
// throws when HIPBLASLT_LOG_FILE can't be written, and that must not change
// what a handle's creation or destruction does or returns.
template <typename F>
void log_best_effort(F&& write) noexcept
{
    try
    {
        write();
    }
    catch(...)
    {
    }
}

// if trace logging is turned on with
// (handle->layer_mode & rocblaslt_layer_mode_log_trace) == true
// then
// log_function will call log_arguments to log function
// arguments with a comma separator
template <typename H, typename... Ts>
void log_trace(const char* func, H head, Ts&&... xs)
{
    log_base(rocblaslt_layer_mode_log_trace, func, head, std::forward<Ts>(xs)...);
}

// if trace logging is turned on with
// (handle->layer_mode & rocblaslt_layer_mode_log_hints) == true
// then
// log_function will call log_arguments to log function
// arguments with a comma separator
template <typename H, typename... Ts>
void log_hints(const char* func, H head, Ts&&... xs)
{
    log_base(rocblaslt_layer_mode_log_hints, func, head, std::forward<Ts>(xs)...);
}

// if trace logging is turned on with
// (handle->layer_mode & rocblaslt_layer_mode_log_info) == true
// then
// log_function will call log_arguments to log function
// arguments with a comma separator
template <typename H, typename... Ts>
void log_info(const char* func, H head, Ts&&... xs)
{
    log_base(rocblaslt_layer_mode_log_info, func, head, std::forward<Ts>(xs)...);
}

/**
 * A tuning notice that stays visible without a log level.
 *
 * With the info bit set it goes through log_info like any other diagnostic, so
 * a level-4 run never prints it twice. Otherwise it is written bare to the
 * stream logging already opened, so levels 1 to 3 still honour
 * HIPBLASLT_LOG_FILE, or to stderr when logging is off. It never opens the log
 * file itself, which would create and truncate it for a process that asked for
 * tuning but not for logging.
 *
 * Callers check the tuning mode: reading it here would make this header, which
 * most of the library includes, depend on Tensile.
 *
 * Sink failures are swallowed. open_log_stream arms the log file to throw, and
 * these notices are written from destructors, where an escaping exception
 * terminates the process, and from inside hipBLASLt calls, where it would turn
 * a logging problem into a failed call.
 */
inline void log_tuning_lifecycle(const char* func, const std::string& body)
{
    try
    {
        const std::string full = "tuning-cache: " + body;

        // Outside the lock: log_base takes log_mutex itself.
        if(get_logger_layer_mode() & rocblaslt_layer_mode_log_info)
        {
            log_info(func, full);
            return;
        }

        std::lock_guard<std::mutex> lock(log_mutex);
        std::ostream*               os = get_logger_os();
        *(os ? os : &std::cerr) << full << std::endl;
    }
    catch(...)
    {
    }
}

// if trace logging is turned on with
// (handle->layer_mode & rocblaslt_layer_mode_log_api) == true
// then
// log_function will call log_arguments to log function
// arguments with a comma separator
template <typename H, typename... Ts>
void log_api(const char* func, H head, Ts&&... xs)
{
    log_base(rocblaslt_layer_mode_log_api, func, head, std::forward<Ts>(xs)...);
}

// if bench logging is turned on with
// (handle->layer_mode & rocblaslt_layer_mode_log_bench) == true
// then
// log_bench will call log_arguments to log a string that
// can be input to the executable rocblaslt-bench.
template <typename... Ts>
void log_bench(const char* func, Ts&&... xs)
{
    std::lock_guard<std::mutex> lock(log_mutex);
    std::ostream*               os = get_logger_os();
    *os << "hipblaslt-bench ";
    log_arguments_bench(*os, std::forward<Ts>(xs)...);
    *os << std::endl;
}

inline void log_bench_from_str(std::string s)
{
    std::lock_guard<std::mutex> lock(log_mutex);
    std::ostream*               os = get_logger_os();
    *os << s.c_str();
    *os << std::endl;
}

template <typename... Ts>
inline std::string log_str(const char* func, Ts&&... xs)
{
    std::stringstream ss;
    ss << "hipblaslt-bench ";
    log_arguments_bench(ss, std::forward<Ts>(xs)...);
    return ss.str();
}

// if profile logging is turned on with
// (handle->layer_mode & rocblaslt_layer_mode_log_profile) == true
// log_profile will call argument_profile to profile actual arguments,
// keeping count of the number of times each set of arguments is used
template <typename... Ts>
void log_profile(const char* func, Ts&&... xs)
{
    // Make a tuple with the arguments
    auto tup = std::make_tuple("function", func, std::forward<Ts>(xs)...);

    // Set up profile
    static argument_profile<decltype(tup)> profile(get_logger_os());

    // Add at_quick_exit handler in case the program exits early
    static int aqe = at_quick_exit([] { profile.dump(); });

    // Register signal handlers to flush profile on early termination
    // Works on both Windows and Linux
    static int sig = [] {
        signal(SIGTERM, [](int) { profile.dump(); ::_exit(0); });
        return 0;
    }();

    // Profile the tuple
    profile(std::move(tup));
}

// Convert the current C++ exception to rocblaslt_status
// This allows extern "C" functions to return this function in a catch(...)
// block while converting all C++ exceptions to an equivalent rocblaslt_status
// here
inline rocblaslt_status exception_to_rocblaslt_status(std::exception_ptr e
                                                      = std::current_exception())
try
{
    if(e)
        std::rethrow_exception(e);
    return rocblaslt_status_success;
}
catch(const rocblaslt_status& status)
{
    return status;
}
catch(const std::bad_alloc&)
{
    return rocblaslt_status_memory_error;
}
catch(...)
{
    return rocblaslt_status_internal_error;
}

// For host scalars
template <typename T>
__forceinline__ __device__ __host__ T load_scalar_device_host(T x)
{
    return x;
}

// For device scalars
template <typename T>
__forceinline__ __device__ __host__ T load_scalar_device_host(const T* xp)
{
    return *xp;
}

// For host scalars
template <typename T>
__forceinline__ __device__ __host__ T zero_scalar_device_host(T x)
{
    return static_cast<T>(0);
}

// For device scalars
template <typename T>
__forceinline__ __device__ __host__ T zero_scalar_device_host(const T* xp)
{
    return static_cast<T>(0);
}

inline bool is_grad_enabled(rocblaslt_epilogue value_)
{
    switch(value_)
    {
    case ROCBLASLT_EPILOGUE_DGELU:
    case ROCBLASLT_EPILOGUE_DGELU_BGRAD:
    case ROCBLASLT_EPILOGUE_BGRADA:
    case ROCBLASLT_EPILOGUE_BGRADB:
    case ROCBLASLT_EPILOGUE_DRELU:
    case ROCBLASLT_EPILOGUE_DRELU_BGRAD:
        return true;
    default:
        return false;
    }
};

inline bool is_e_enabled(rocblaslt_epilogue value_)
{
    switch(value_)
    {
    // forward pass:
    case ROCBLASLT_EPILOGUE_RELU_AUX:
    case ROCBLASLT_EPILOGUE_RELU_AUX_BIAS:
    case ROCBLASLT_EPILOGUE_GELU_AUX:
    case ROCBLASLT_EPILOGUE_GELU_AUX_BIAS:
    case ROCBLASLT_EPILOGUE_SWISH_AUX_EXT:
    case ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_AUX_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT:
    // backward pass:
    case ROCBLASLT_EPILOGUE_DGELU:
    case ROCBLASLT_EPILOGUE_DGELU_BGRAD:
    case ROCBLASLT_EPILOGUE_DRELU:
    case ROCBLASLT_EPILOGUE_DRELU_BGRAD:
        return true;
    default:
        return false;
    }
};

inline bool is_bias_enabled(rocblaslt_epilogue value_)
{
    switch(value_)
    {
    case ROCBLASLT_EPILOGUE_BIAS:
    case ROCBLASLT_EPILOGUE_GELU_BIAS:
    case ROCBLASLT_EPILOGUE_RELU_BIAS:
    case ROCBLASLT_EPILOGUE_RELU_AUX_BIAS:
    case ROCBLASLT_EPILOGUE_GELU_AUX_BIAS:
    case ROCBLASLT_EPILOGUE_DGELU_BGRAD:
    case ROCBLASLT_EPILOGUE_BGRADA:
    case ROCBLASLT_EPILOGUE_BGRADB:
    case ROCBLASLT_EPILOGUE_DRELU_BGRAD:
    case ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT:
        return true;
    default:
        return false;
    }
};

inline bool is_act_enabled(rocblaslt_epilogue value_)
{
    switch(value_)
    {
    case ROCBLASLT_EPILOGUE_RELU:
    case ROCBLASLT_EPILOGUE_RELU_BIAS:
    case ROCBLASLT_EPILOGUE_RELU_AUX:
    case ROCBLASLT_EPILOGUE_RELU_AUX_BIAS:
    case ROCBLASLT_EPILOGUE_GELU:
    case ROCBLASLT_EPILOGUE_GELU_BIAS:
    case ROCBLASLT_EPILOGUE_GELU_AUX:
    case ROCBLASLT_EPILOGUE_GELU_AUX_BIAS:
    case ROCBLASLT_EPILOGUE_DGELU:
    case ROCBLASLT_EPILOGUE_DGELU_BGRAD:
    case ROCBLASLT_EPILOGUE_DRELU:
    case ROCBLASLT_EPILOGUE_DRELU_BGRAD:
    case ROCBLASLT_EPILOGUE_SWISH_EXT:
    case ROCBLASLT_EPILOGUE_SWISH_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_SWISH_AUX_EXT:
    case ROCBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_AUX_EXT:
    case ROCBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT:
    case ROCBLASLT_EPILOGUE_SIGMOID:
        return true;
    case ROCBLASLT_EPILOGUE_DEFAULT:
    case ROCBLASLT_EPILOGUE_BIAS:
    default:
        return false;
    }
};

inline bool isBlockScaling(RocblasltContractionProblem::ScalingFormat s)
{
    switch(s)
    {
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
    case RocblasltContractionProblem::ScalingFormat::Block_32x32_UE8M0_EXT:
        return true;
    default:
        return false;
    }
}

inline size_t blockSize(RocblasltContractionProblem::ScalingFormat s)
{
    switch(s)
    {
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0:
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
    case RocblasltContractionProblem::ScalingFormat::Block_32x32_UE8M0_EXT:
        return 32;
    default:
        return 1;
    }
}

inline std::vector<size_t> preSwizzleSizeForScale(RocblasltContractionProblem::ScalingFormat s)
{
    // Returns preSwizzleTile for scale format
    // When preSwizzleTile is set:
    // - MI instruction is forced to 16x16x128
    // - swizzleScale must be enabled
    switch(s)
    {
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        // MI instruction is forced to 16x16x128, so the third element is 4 (i.e., 128/scaleBlockSize)
        return {32, 8, 4};
    default:
        return {};
    }
}

inline std::vector<size_t> preTileSizeForScaleA(RocblasltContractionProblem::ScalingFormat s)
{
    // Returns preTile for scale A: {tileM, tileK}
    switch(s)
    {
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        return {32, 8};
    default:
        return {};
    }
}

inline std::vector<size_t> preTileSizeForScaleB(RocblasltContractionProblem::ScalingFormat s)
{
    // Returns preTile for scale B: {tileK, tileN}
    switch(s)
    {
    case RocblasltContractionProblem::ScalingFormat::Block_32_UE8M0_32_8_EXT:
        return {8, 32};
    default:
        return {};
    }
}

template <typename T>
struct floating_traits
{
    using data_t = T;
};

template <typename T>
using floating_data_t = typename floating_traits<T>::data_t;

// Internal use, whether Tensile supports ldc != ldd
// We assume true if the value is greater than or equal to 906
bool rocblaslt_internal_tensile_supports_ldc_ne_ldd(rocblaslt_handle handle);

// for internal use during testing, fetch arch name
//std::string rocblaslt_internal_get_arch_name();

/*! \brief User defined client arguments.
 *
 * \details This class sets the value of flush and rotating size used in the client which could be further used in the logging, only for internal use.
 */

class UserClientArguments
{
private:
    static bool    m_flush;
    static int32_t m_rotatingBufferSize;
    static int32_t m_coldIterations;
    static int32_t m_hotIterations;

public:
    // Getter and setter for the flush member variable.
    bool GetFlushValue() const
    {
        return m_flush;
    }
    void SetFlushValue(bool newFlush)
    {
        m_flush = newFlush;
    }

    // Getter and setter for the rotatingBufferSize member variable.
    int32_t GetRotatingBufferSizeValue() const
    {
        return m_rotatingBufferSize;
    }
    void SetRotatingBufferSizeValue(int32_t newrotatingBufferSize)
    {
        m_rotatingBufferSize = newrotatingBufferSize;
    }

    // Getter and setter for the coldIterations member variable.
    int32_t GetColdIterationsValue() const
    {
        return m_coldIterations;
    }
    void SetColdIterationsValue(int32_t newColdIterations)
    {
        m_coldIterations = newColdIterations;
    }

    // Getter and setter for the hotIterations member variable.
    int32_t GetHotIterationsValue() const
    {
        return m_hotIterations;
    }
    void SetHotIterationsValue(int32_t newHotIterations)
    {
        m_hotIterations = newHotIterations;
    }
};

//! Estimates based on problem size, solution tile, and  machine hardware
struct hipblasltClientPerformanceArgs
{
    //! Granularity is measured 0..1 with 1.0 meaning no granularity loss
    static double totalGranularity;
    static double tilesPerCu;
    static double tile0Granularity; // loss due to tile0
    static double tile1Granularity;
    static double cuGranularity;
    static double waveGranularity;
    static int    CUs;
    static size_t memWriteBytesD; //! Estimated memory writes D
    static size_t memReadBytes;
};
