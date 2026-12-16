// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include "status.hpp"

#include <hipblaslt/hipblaslt.h>

#include <atomic>
#include <condition_variable>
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
        // since the call consumes it. Waits for a call still using the handle without the GIL.
        void close();
        // Marks the handle in use while a call waits on its stream without the GIL, so close()
        // on another thread can't destroy it under queued work. Created with the GIL held.
        class Use
        {
        public:
            explicit Use(Handle& h)
                : h_(h)
            {
                ++h_.in_use_;
            }
            ~Use()
            {
                {
                    std::lock_guard<std::mutex> lock(h_.use_mu_);
                    --h_.in_use_;
                }
                h_.use_cv_.notify_all();
            }
            Use(const Use&)            = delete;
            Use& operator=(const Use&) = delete;

        private:
            Handle& h_;
        };
        bool closed() const
        {
            return h_ == nullptr;
        }
        // Raises HipblasLtError on a closed handle, so a call can't reach hipBLASLt with it.
        hipblasLtHandle_t raw() const;
        // Handles created and not yet destroyed, for the leak test.
        static int live();

    private:
        hipblasStatus_t         release() noexcept;
        hipblasLtHandle_t       h_ = nullptr;
        std::atomic<int>        in_use_{0};
        std::mutex              use_mu_;
        std::condition_variable use_cv_;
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

    private:
        hipblasLtMatmulDesc_t d_ = nullptr;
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

    private:
        hipblasLtMatrixLayout_t l_ = nullptr;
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

    private:
        hipblasLtMatmulPreference_t p_ = nullptr;
    };

} // namespace hipblaslt_py
