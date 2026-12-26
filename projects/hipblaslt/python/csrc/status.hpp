// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>

#include <stdexcept>
#include <string>

namespace hipblaslt_py
{

    class HipblasLtError : public std::runtime_error
    {
    public:
        explicit HipblasLtError(const std::string& msg)
            : std::runtime_error(msg)
        {
        }
    };

    struct StatusName
    {
        hipblasStatus_t value;
        const char*     name;
    };

    // Every hipblasStatus_t. enums.cpp binds Python's Status from this table, and
    // tests/test_enums.py checks it against the header.
#define HIPBLASLT_PY_STATUS(status) \
    {                               \
        status, #status             \
    }
    inline constexpr StatusName status_names[] = {
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_SUCCESS),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_NOT_INITIALIZED),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_ALLOC_FAILED),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_INVALID_VALUE),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_MAPPING_ERROR),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_EXECUTION_FAILED),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_INTERNAL_ERROR),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_NOT_SUPPORTED),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_ARCH_MISMATCH),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_HANDLE_IS_NULLPTR),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_INVALID_ENUM),
        HIPBLASLT_PY_STATUS(HIPBLAS_STATUS_UNKNOWN),
    };
#undef HIPBLASLT_PY_STATUS

    // Takes an int, so a value outside the header's enumerators is never stored in a
    // hipblasStatus_t.
    inline const char* status_name(int code)
    {
        for(const StatusName& n : status_names)
            if(static_cast<int>(n.value) == code)
                return n.name;
        return "HIPBLAS_STATUS_<unmapped>";
    }

    inline void check_status_code(int code, const char* call)
    {
        if(code != HIPBLAS_STATUS_SUCCESS)
            throw HipblasLtError(std::string(call) + " failed: " + status_name(code) + " ("
                                 + std::to_string(code) + ")");
    }

    inline void check_status(hipblasStatus_t s, const char* call)
    {
        check_status_code(static_cast<int>(s), call);
    }

    inline void check_hip(hipError_t e, const char* call)
    {
        if(e != hipSuccess)
            throw HipblasLtError(std::string(call) + " failed: " + hipGetErrorString(e));
    }

} // namespace hipblaslt_py

#define HIPBLASLT_CHECK(expr) ::hipblaslt_py::check_status((expr), #expr)
#define HIP_CHECK(expr) ::hipblaslt_py::check_hip((expr), #expr)
