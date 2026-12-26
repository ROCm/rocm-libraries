#pragma once

// C-linkage functions that call hipconv's public API, for a consumer that loads a per-GPU hipconv
// shared library (a plugin) at run time.
//
// hipconv_add_plugin (hipconv/CMakeLists.txt) builds such a library from one hipconv_<gpu>.
// The functions take hipconv's own types, so the consumer and the library must be built from
// the same hipconv headers; the consumer checks hipconv_plugin_api_version() after loading.
// Each function catches every exception: a precondition hipconv reports with
// std::invalid_argument returns HIPCONV_PLUGIN_INVALID_ARGUMENT, any other exception
// HIPCONV_PLUGIN_INTERNAL_ERROR, and hipconv_plugin_last_error() gives the message.
//
// Each comment names a function's output parameters with \param[out]; the other parameters are
// inputs.

#include "conv_params.hpp"
#include "device.hpp"
#include "predicted_time.hpp"
#include "tolerance.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace hipconv
{
class ConvKernel;
} // namespace hipconv

// A hipconv::ConvLaunch: a kernel bound to a device and parameters.
using hipconv_plugin_plan_t = struct hipconv_plugin_plan;

// Bump when a function's signature or meaning changes, or one is removed. The functions pass
// hipconv::ConvParams, Device and Tolerance by pointer, so a change to their layout, or to the
// values of an enum they hold or a function returns, also needs a bump.
#define HIPCONV_PLUGIN_API_VERSION 3

#if defined(HIPCONV_PLUGIN_BUILDING) && defined(_WIN32)
#define HIPCONV_PLUGIN_API __declspec(dllexport)
#elif defined(HIPCONV_PLUGIN_BUILDING)
#define HIPCONV_PLUGIN_API __attribute__((visibility("default")))
#else
#define HIPCONV_PLUGIN_API
#endif

enum hipconv_plugin_status_t : int
{
    HIPCONV_PLUGIN_SUCCESS          = 0,
    HIPCONV_PLUGIN_INVALID_ARGUMENT = 1,
    HIPCONV_PLUGIN_INTERNAL_ERROR   = 2,
};

// The strings hipconv_plugin_describe() writes.
enum hipconv_plugin_description_t : int
{
    HIPCONV_PLUGIN_NAME        = 0, // hipconv::name
    HIPCONV_PLUGIN_CONFIG      = 1, // hipconv::describe_config, default fields omitted
    HIPCONV_PLUGIN_KERNEL      = 2, // hipconv::describe_kernel
    HIPCONV_PLUGIN_CONFIG_FULL = 3, // hipconv::describe_config, every field
};

extern "C"
{
    HIPCONV_PLUGIN_API int hipconv_plugin_api_version(void) noexcept;

    // The message of the calling thread's last failed call, or "".
    //
    // After a launch or prepare function writes a HIP error other than hipSuccess to *hip_status,
    // returns the message hipconv::last_error_message() gives for that error.
    HIPCONV_PLUGIN_API const char* hipconv_plugin_last_error(void) noexcept;

    // hipconv::config_version, null-terminated.
    HIPCONV_PLUGIN_API const char* hipconv_plugin_config_version(void) noexcept;

    // hipconv::arch_names: the GPU names the library resolves, null-terminated.
    //
    // Writes the first min(capacity, n) of the n names to `out`. `out` may be null when `capacity`
    // is 0, so a call with (nullptr, 0, &n) gives the size of the array to pass.
    //
    // \param[out] out the names
    // \param[out] count n
    HIPCONV_PLUGIN_API hipconv_plugin_status_t hipconv_plugin_arch_names(const char** out,
                                                                         size_t capacity,
                                                                         size_t* count) noexcept;

    // hipconv::resolve_arch; *out is null for a GPU outside the library.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_resolve_arch(const char* name, hipconv::ArchHandle* out) noexcept;

    // hipconv::has_device_code for HIP device `hip_device`.
    //
    // resolve_arch ignores a GPU name's target features (xnack, sramecc), so a library built for
    // other features than the device's resolves the device and then fails to launch on it.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t hipconv_plugin_has_device_code(int hip_device,
                                                                              bool* out) noexcept;

    // ConvParams::unfolded.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_unfold(const hipconv::ConvParams* par, hipconv::ConvParams* out) noexcept;

    // hipconv::get_valid_configs, best first: of every algorithm when `algorithm` is null, else of
    // `*algorithm` alone.
    //
    // Writes the first min(capacity, n) of the n valid kernels to `out`. `out` may be null when
    // `capacity` is 0, so a call with (..., nullptr, 0, &n) gives the size of the array to pass.
    //
    // \param[out] out the kernels
    // \param[out] count n
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_get_valid_configs(const hipconv::Device* device,
                                     const hipconv::ConvParams* par,
                                     const hipconv::Algorithm* algorithm,
                                     size_t max_ranked,
                                     hipconv::ConvKernel** out,
                                     size_t capacity,
                                     size_t* count) noexcept;

    // hipconv::find_config; *out is null when no kernel supports `par`.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_find_config(const hipconv::Device* device,
                               const hipconv::ConvParams* par,
                               hipconv::ConvKernel** out) noexcept;

    // hipconv::find_kernel; *out is null when `arch` has no kernel of that description.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_find_kernel(hipconv::ArchHandle arch,
                               const char* description,
                               hipconv::ConvKernel** out) noexcept;

    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_algorithm(hipconv::ConvKernel* kernel, hipconv::Algorithm* out) noexcept;

    // hipconv::matches_descriptor.
    //
    // When *out is false because a token is malformed or unknown, writes hipconv's error message,
    // null-terminated and truncated to `capacity` bytes, to `error`, and its length to
    // *error_length; otherwise *error_length is 0. `error` may be null when `capacity` is 0, and
    // `error_length` may be null.
    //
    // \param[out] out
    // \param[out] error
    // \param[out] error_length
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_matches_descriptor(hipconv::ConvKernel* kernel,
                                      const char* spec,
                                      bool* out,
                                      char* error,
                                      size_t capacity,
                                      size_t* error_length) noexcept;

    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_is_applicable(hipconv::ConvKernel* kernel,
                                 const hipconv::Device* device,
                                 const hipconv::ConvParams* par,
                                 bool* out) noexcept;

    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_is_deterministic(hipconv::ConvKernel* kernel,
                                    const hipconv::Device* device,
                                    const hipconv::ConvParams* par,
                                    bool* out) noexcept;

    // hipconv::get_predicted_time.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_get_predicted_time(hipconv::ConvKernel* kernel,
                                      const hipconv::Device* device,
                                      const hipconv::ConvParams* par,
                                      float* out) noexcept;

    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_get_workspace_size(hipconv::ConvKernel* kernel,
                                      const hipconv::Device* device,
                                      const hipconv::ConvParams* par,
                                      size_t* out) noexcept;

    // hipconv::get_tolerance.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_get_tolerance(hipconv::ConvKernel* kernel,
                                 const hipconv::Device* device,
                                 const hipconv::ConvParams* par,
                                 hipconv::Tolerance* out) noexcept;

    // The fields of the kernel's hipconv::ReductionShape (src/tolerance.h), from which hipconv's
    // test harness derives a tighter bound than hipconv_plugin_get_tolerance's.
    //
    // \param[out] instruction_k
    // \param[out] chain
    // \param[out] partials
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_get_reduction_shape(hipconv::ConvKernel* kernel,
                                       const hipconv::Device* device,
                                       const hipconv::ConvParams* par,
                                       int* instruction_k,
                                       size_t* chain,
                                       size_t* partials) noexcept;

    // One of the kernel's descriptions, null-terminated and truncated to `capacity` bytes.
    //
    // *length is the description's length without the terminator; a caller whose capacity was
    // not above it calls again with a larger one. `buf` may be null when `capacity` is 0.
    //
    // \param[out] buf
    // \param[out] length
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_describe(hipconv::ConvKernel* kernel,
                            hipconv_plugin_description_t what,
                            char* buf,
                            size_t capacity,
                            size_t* length) noexcept;

    // hipconv::launch; *hip_status is its result.
    //
    // \param[out] hip_status
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_launch(hipconv::ConvKernel* kernel,
                          const hipconv::Device* device,
                          const hipconv::ConvParams* par,
                          const void* in,
                          const void* wei,
                          void* out,
                          void* workspace,
                          hipStream_t stream,
                          hipError_t* hip_status) noexcept;

    // hipconv::ConvLaunch::make; *out is null when the kernel does not support `par`.
    //
    // Free the plan with hipconv_plugin_plan_destroy.
    //
    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_plan_create(hipconv::ConvKernel* kernel,
                               const hipconv::Device* device,
                               const hipconv::ConvParams* par,
                               hipconv_plugin_plan_t** out) noexcept;

    // Accepts null.
    HIPCONV_PLUGIN_API void hipconv_plugin_plan_destroy(hipconv_plugin_plan_t* plan) noexcept;

    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_plan_workspace_size(const hipconv_plugin_plan_t* plan, size_t* out) noexcept;

    // \param[out] out
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_plan_get_tolerance(const hipconv_plugin_plan_t* plan,
                                      hipconv::Tolerance* out) noexcept;

    // hipconv::ConvLaunch::prepare; *hip_status is its result.
    //
    // \param[out] hip_status
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_plan_prepare(const hipconv_plugin_plan_t* plan,
                                hipStream_t stream,
                                hipError_t* hip_status) noexcept;

    // hipconv::ConvLaunch::launch; *hip_status is its result.
    //
    // \param[out] hip_status
    HIPCONV_PLUGIN_API hipconv_plugin_status_t
    hipconv_plugin_plan_launch(const hipconv_plugin_plan_t* plan,
                               const void* in,
                               const void* wei,
                               void* out,
                               void* workspace,
                               hipStream_t stream,
                               hipError_t* hip_status) noexcept;

} // extern "C"
