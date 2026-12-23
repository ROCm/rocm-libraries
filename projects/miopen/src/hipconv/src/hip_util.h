#pragma once

#include <hip/hip_runtime.h>
#include <array>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

// Thrown when a HIP call fails.
//
// A distinct type carrying the hipError_t so callers can distinguish a HIP
// failure from an ordinary host-side exception such as std::bad_alloc, and
// branch on the specific code.
struct HipError : std::runtime_error
{
    hipError_t code;
    HipError(hipError_t code_, std::string message)
        : std::runtime_error(std::move(message))
        , code(code_)
    {
    }
};

inline void hip_check(hipError_t err, const char* file, int line)
{
    if(err != hipSuccess)
    {
        std::ostringstream s;
        s << "HIP error at " << file << ":" << line << ": " << hipGetErrorString(err);
        throw HipError(err, s.str());
    }
}

#define HIP_CHECK(call) hip_check(call, __FILE__, __LINE__)

// Throw a HipError for an error an earlier HIP call left pending; reading it clears it.
//
// Called before hipconv's first HIP call, so that hipconv does not report the error as its own.
// `skipped` names the operation hipconv does not perform, such as "launch".
inline void check_no_pending_error(const char* skipped)
{
    if(const hipError_t err = hipGetLastError(); err != hipSuccess)
        throw HipError(err,
                       std::string("HIP error pending from an earlier call; hipconv did not ") +
                           skipped + ": " + hipGetErrorString(err));
}

template <typename T>
constexpr bool validate_arg_type()
{
    return !std::is_reference<T>{} && std::is_trivially_copyable<T>{};
}

// HIP headers before 7.14 lack hipLaunchAttributeClusterDimension.
//
// With such headers, hip_cluster_launch returns hipErrorNotSupported for a cluster of more than one
// workgroup. A kernel that synchronizes across a cluster must reject every layer in its
// applicability check when hip_has_cluster_launch is false.
#define HIPCONV_HIP_HAS_CLUSTER_LAUNCH \
    (HIP_VERSION_MAJOR > 7 || (HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR >= 14))
inline constexpr bool hip_has_cluster_launch = HIPCONV_HIP_HAS_CLUSTER_LAUNCH;

// Launch kernel with clusters of the given dimensions. Args is deduced from the kernel alone, so
// an argument converts to the type of its parameter as in a <<<>>> launch.
template <typename... Args>
auto hip_cluster_launch(void (*kernel)(Args...),
                        dim3 const& grid,
                        dim3 const& cluster,
                        dim3 const& block_size,
                        size_t dynamic_shared_bytes,
                        hipStream_t stream,
                        std::type_identity_t<Args>... arg) -> hipError_t
{
    static_assert((validate_arg_type<Args>() && ... && true),
                  "A __global__ function cannot have reference arguments and an argument must be "
                  "trivially copyable");

    hipLaunchConfig_t config{};
    config.gridDim          = grid;
    config.blockDim         = block_size;
    config.dynamicSmemBytes = dynamic_shared_bytes;
    config.stream           = stream;

    // A 1 × 1 × 1 cluster launches as a plain grid.
    bool const clustered = cluster.x * cluster.y * cluster.z > 1;
#if HIPCONV_HIP_HAS_CLUSTER_LAUNCH
    auto attr             = hipLaunchAttribute{};
    attr.id               = hipLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = cluster.x;
    attr.val.clusterDim.y = cluster.y;
    attr.val.clusterDim.z = cluster.z;
    config.attrs          = &attr;
    config.numAttrs       = clustered ? 1 : 0;
#else
    if(clustered)
        return hipErrorNotSupported;
#endif

    auto args = std::array<void*, sizeof...(Args)>{static_cast<void*>(&arg)...};
    void* k   = reinterpret_cast<void*>(kernel);
    return hipLaunchKernelExC(&config, reinterpret_cast<void*>(k), args.data());
}
