// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "status.hpp"

#include <hipblaslt/hipblaslt.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace hipblaslt_py
{

    // Raise HipblasLtError unless a HIP device is visible. hipblasLtCreate calls exit() when
    // there's no device, which would end the Python process with no error.
    void require_device();

    class Handle
    {
    public:
        Handle();
        ~Handle()
        {
            release();
        }
        Handle(const Handle&)            = delete;
        Handle& operator=(const Handle&) = delete;

        // Raises HipblasLtError if hipblasLtDestroy fails; the handle is released either way,
        // since the call consumes it. Waits for a matmul still using the handle.
        void close();
        // Held by a matmul from before its launch until its stream is done, so calls on the handle
        // run one at a time (hipBLASLt needs a stream's work done before the handle moves to
        // another) and close() can't destroy it under queued work. Never waited for while holding
        // the GIL.
        std::mutex& mutex() const
        {
            return busy_;
        }
        // The HIP device that was current when the handle was created.
        int device() const
        {
            return device_;
        }
        // Whether a call holds the handle now, for tests.
        bool in_use() const
        {
            std::unique_lock<std::mutex> lock(busy_, std::try_to_lock);
            return !lock.owns_lock();
        }
        bool closed() const
        {
            return h_ == nullptr;
        }
        // Raises HipblasLtError on a closed handle, so a call can't reach hipBLASLt with it.
        hipblasLtHandle_t raw() const;
        // Handles created and not yet destroyed, for the leak test.
        static int live();

    private:
        hipblasStatus_t    release() noexcept;
        hipblasLtHandle_t  h_      = nullptr;
        int                device_ = 0;
        mutable std::mutex busy_;
    };

    class MatmulDesc
    {
    public:
        MatmulDesc(hipblasComputeType_t compute_type, hipDataType scale_type);
        ~MatmulDesc();
        MatmulDesc(const MatmulDesc&)                      = delete;
        MatmulDesc&           operator=(const MatmulDesc&) = delete;
        hipblasLtMatmulDesc_t raw() const
        {
            return d_;
        }
        // hipBLASLt has no attribute to read these back, so the wrapper keeps them.
        hipblasComputeType_t compute_type() const
        {
            return compute_type_;
        }
        hipDataType scale_type() const
        {
            return scale_type_;
        }

        // Held while hipBLASLt uses the object (an attribute call, a matmul's launch), so another
        // thread can't change it then. Never waited for while holding the GIL.
        std::mutex& mutex() const
        {
            return mu_;
        }

    private:
        hipblasLtMatmulDesc_t d_ = nullptr;
        mutable std::mutex    mu_;
        hipblasComputeType_t  compute_type_;
        hipDataType           scale_type_;
    };

    class MatrixLayout
    {
    public:
        MatrixLayout(hipDataType dtype, uint64_t rows, uint64_t cols, int64_t ld);
        ~MatrixLayout();
        MatrixLayout(const MatrixLayout&)                      = delete;
        MatrixLayout&           operator=(const MatrixLayout&) = delete;
        hipblasLtMatrixLayout_t raw() const
        {
            return l_;
        }

        // Held while hipBLASLt uses the object (an attribute call, a matmul's launch), so another
        // thread can't change it then. Never waited for while holding the GIL.
        std::mutex& mutex() const
        {
            return mu_;
        }

    private:
        hipblasLtMatrixLayout_t l_ = nullptr;
        mutable std::mutex      mu_;
    };

    class Preference
    {
    public:
        Preference();
        ~Preference();
        Preference(const Preference&)                            = delete;
        Preference&                 operator=(const Preference&) = delete;
        hipblasLtMatmulPreference_t raw() const
        {
            return p_;
        }

        // Held while hipBLASLt uses the object (an attribute call, a matmul's launch), so another
        // thread can't change it then. Never waited for while holding the GIL.
        std::mutex& mutex() const
        {
            return mu_;
        }

    private:
        hipblasLtMatmulPreference_t p_ = nullptr;
        mutable std::mutex          mu_;
    };

} // namespace hipblaslt_py
