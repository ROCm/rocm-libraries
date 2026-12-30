/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#pragma once
#ifndef HIPSPARSE_SIMPLE_TEST_HELPERS_HPP
#define HIPSPARSE_SIMPLE_TEST_HELPERS_HPP

#include "hipsparse_local_dnvec.hpp"
#include "hipsparse_local_handle.hpp"
#include "hipsparse_local_spmat.hpp"
#include "utility.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipsparse/hipsparse.h>
#include <initializer_list>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#define ASSERT_HIP_SUCCESS(expr)                                       \
    do                                                                 \
    {                                                                  \
        const hipError_t hip_status_ = (expr);                         \
        ASSERT_EQ(hip_status_, hipSuccess)                             \
            << #expr << " failed: " << hipGetErrorString(hip_status_); \
    } while(false)

#define ASSERT_HIPSPARSE_SUCCESS(expr)                                           \
    do                                                                           \
    {                                                                            \
        const hipsparseStatus_t hipsparse_status_ = (expr);                      \
        ASSERT_EQ(hipsparse_status_, HIPSPARSE_STATUS_SUCCESS)                   \
            << #expr << " failed: " << hipsparseGetErrorName(hipsparse_status_); \
    } while(false)

// Select the public S/D/C/Z entry point of a legacy routine that matches the value type T.
#define HIPSPARSE_TYPED(T, op)                 \
    hipsparse_simple_test::select_function<T>( \
        hipsparseS##op, hipsparseD##op, hipsparseC##op, hipsparseZ##op)
#define HIPSPARSE_TYPED_REAL(T, op) \
    hipsparse_simple_test::select_function<T>(hipsparseS##op, hipsparseD##op, nullptr, nullptr)
#define HIPSPARSE_TYPED_COMPLEX(T, op) \
    hipsparse_simple_test::select_function<T>(nullptr, nullptr, hipsparseC##op, hipsparseZ##op)

namespace hipsparse_simple_test
{
    template <typename T, typename S, typename D, typename C, typename Z>
    constexpr auto select_function(S s, D d, C c, Z z)
    {
        if constexpr(std::is_same_v<T, float>)
        {
            return s;
        }
        else if constexpr(std::is_same_v<T, double>)
        {
            return d;
        }
        else if constexpr(std::is_same_v<T, hipComplex>)
        {
            return c;
        }
        else
        {
            static_assert(std::is_same_v<T, hipDoubleComplex>, "unsupported value type");
            return z;
        }
    }

    using AllTypes     = ::testing::Types<float, double, hipComplex, hipDoubleComplex>;
    using RealTypes    = ::testing::Types<float, double>;
    using ComplexTypes = ::testing::Types<hipComplex, hipDoubleComplex>;

    // Names the instances of a typed test suite after their value type.
    struct TypeName
    {
        template <typename T>
        static std::string GetName(int)
        {
            return select_function<T>("f32", "f64", "c32", "c64");
        }
    };

    template <typename T>
    std::vector<T> make_values(std::initializer_list<double> values)
    {
        std::vector<T> result;
        for(const double value : values)
        {
            result.push_back(make_DataType<T>(value));
        }
        return result;
    }

    // Returns nullptr when condition is true and ptr otherwise. Used to invalidate one
    // argument at a time when looping over the parameters of a routine.
    template <typename T>
    T* null_if(bool condition, T* ptr)
    {
        return condition ? nullptr : ptr;
    }

    // Makes a single argument invalid: null for pointers and -1 for sizes and enums. Returns
    // false when there is no invalid value for the type or the argument already holds it.
    template <typename T>
    bool make_invalid(T& arg)
    {
        T invalid{};
        if constexpr(std::is_pointer_v<T>)
        {
            invalid = nullptr;
        }
        else if constexpr(std::is_enum_v<T> || (std::is_integral_v<T> && std::is_signed_v<T>))
        {
            invalid = static_cast<T>(-1);
        }
        else
        {
            return false;
        }

        if(arg == invalid)
        {
            return false;
        }
        arg = invalid;
        return true;
    }

    template <typename... Args, size_t... I>
    void expect_each_argument_checked(const char* name,
                                      hipsparseStatus_t (*fn)(Args...),
                                      const std::set<int>&       unchecked,
                                      const std::tuple<Args...>& valid_args,
                                      std::index_sequence<I...>)
    {
        const auto check = [&](auto position) {
            if(::testing::Test::HasFatalFailure())
            {
                return;
            }
            auto args = valid_args;
            if(unchecked.count(static_cast<int>(position())) == 0
               && make_invalid(std::get<position()>(args)))
            {
                ASSERT_EQ(std::apply(fn, args), HIPSPARSE_STATUS_INVALID_VALUE)
                    << name << " did not reject invalid argument " << position();
            }
        };
        (check(std::integral_constant<size_t, I>{}), ...);
    }

    // Calls fn once per argument with only that argument invalid and expects
    // HIPSPARSE_STATUS_INVALID_VALUE every time. The arguments passed in must be valid.
    // unchecked holds the zero-based positions of arguments that are not tested because the
    // routine accepts any value for them or because a known_bug test covers them.
    template <typename... Args>
    void expect_each_argument_checked(const char* name,
                                      hipsparseStatus_t (*fn)(Args...),
                                      const std::set<int>& unchecked,
                                      std::common_type_t<Args>... args)
    {
        expect_each_argument_checked(
            name, fn, unchecked, std::tuple<Args...>(args...), std::index_sequence_for<Args...>{});
    }

    // Minimal RAII wrapper around a typed HIP device allocation.
    // Allocation and transfer methods return hipError_t so callers can check
    // them with ASSERT_HIP_SUCCESS and immediately abort the test on failure
    // while guaranteeing automatic hipFree during stack unwinding.
    template <typename T>
    class DeviceBuffer
    {
        T*     ptr_{nullptr};
        size_t size_{0};

    public:
        DeviceBuffer() = default;

        ~DeviceBuffer()
        {
            reset();
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        DeviceBuffer(DeviceBuffer&& other) noexcept
            : ptr_(other.ptr_)
            , size_(other.size_)
        {
            other.ptr_  = nullptr;
            other.size_ = 0;
        }

        DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
        {
            if(this != &other)
            {
                reset();
                ptr_        = other.ptr_;
                size_       = other.size_;
                other.ptr_  = nullptr;
                other.size_ = 0;
            }
            return *this;
        }

        void reset() noexcept
        {
            if(ptr_ != nullptr)
            {
                const hipError_t status = hipFree(ptr_);
                if(status != hipSuccess)
                {
                    log_hip_error("hipFree", status);
                }
                ptr_ = nullptr;
            }
            size_ = 0;
        }

        hipError_t allocate(size_t count)
        {
            reset();
            if(count == 0)
            {
                return hipSuccess;
            }

            void*            raw    = nullptr;
            const hipError_t status = hipMalloc(&raw, count * sizeof(T));
            if(status != hipSuccess)
            {
                return status;
            }

            ptr_  = static_cast<T*>(raw);
            size_ = count;
            return hipSuccess;
        }

        hipError_t copy_from_host(const std::vector<T>& host)
        {
            const hipError_t alloc_status = allocate(host.size());
            if(alloc_status != hipSuccess || host.empty())
            {
                return alloc_status;
            }

            return hipMemcpy(ptr_, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice);
        }

        hipError_t copy_to_host(std::vector<T>& host) const
        {
            host.resize(size_);
            if(size_ == 0)
            {
                return hipSuccess;
            }

            return hipMemcpy(host.data(), ptr_, size_ * sizeof(T), hipMemcpyDeviceToHost);
        }

        T* data() noexcept
        {
            return ptr_;
        }

        const T* data() const noexcept
        {
            return ptr_;
        }

        size_t size() const noexcept
        {
            return size_;
        }
    };

    inline std::string format_name(const ::testing::TestParamInfo<hipsparseFormat_t>& info)
    {
        switch(info.param)
        {
        case HIPSPARSE_FORMAT_CSR:
            return "CSR";
        case HIPSPARSE_FORMAT_CSC:
            return "CSC";
        case HIPSPARSE_FORMAT_COO:
            return "COO";
        case HIPSPARSE_FORMAT_COO_AOS:
            return "COO_AOS";
        case HIPSPARSE_FORMAT_BLOCKED_ELL:
            return "BLOCKED_ELL";
        case HIPSPARSE_FORMAT_BSR:
            return "BSR";
        case HIPSPARSE_FORMAT_SLICED_ELL:
            return "SLICED_ELL";
        default:
            return "UNKNOWN_" + std::to_string(static_cast<int>(info.param));
        }
    }

    // Minimal RAII 4x4 sparse identity matrix descriptor in any supported hipsparseFormat_t.
    // Owns its device buffers and destroys the hipsparseSpMatDescr_t on scope exit.
    class SmallSpMat
    {
        DeviceBuffer<int32_t> d_idx1_;
        DeviceBuffer<int32_t> d_idx2_;
        DeviceBuffer<float>   d_val_f32_;
        DeviceBuffer<double>  d_val_f64_;
        hipsparseSpMatDescr_t descr_{nullptr};

    public:
        SmallSpMat(hipsparseFormat_t fmt, hipDataType value_type = HIP_R_32F)
        {
            void* val_ptr = nullptr;
            if(value_type == HIP_R_64F)
            {
                if(d_val_f64_.copy_from_host({1.0, 1.0, 1.0, 1.0}) != hipSuccess)
                {
                    throw_hipsparse_error("SmallSpMat alloc", HIPSPARSE_STATUS_ALLOC_FAILED);
                }
                val_ptr = d_val_f64_.data();
            }
            else
            {
                if(d_val_f32_.copy_from_host({1.0f, 1.0f, 1.0f, 1.0f}) != hipSuccess)
                {
                    throw_hipsparse_error("SmallSpMat alloc", HIPSPARSE_STATUS_ALLOC_FAILED);
                }
                val_ptr = d_val_f32_.data();
            }

            hipsparseStatus_t status = HIPSPARSE_STATUS_NOT_SUPPORTED;
            switch(fmt)
            {
            case HIPSPARSE_FORMAT_CSR:
                d_idx1_.copy_from_host({0, 1, 2, 3, 4});
                d_idx2_.copy_from_host({0, 1, 2, 3});
                status = hipsparseCreateCsr(&descr_,
                                            4,
                                            4,
                                            4,
                                            d_idx1_.data(),
                                            d_idx2_.data(),
                                            val_ptr,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_BASE_ZERO,
                                            value_type);
                break;
            case HIPSPARSE_FORMAT_CSC:
                d_idx1_.copy_from_host({0, 1, 2, 3, 4});
                d_idx2_.copy_from_host({0, 1, 2, 3});
                status = hipsparseCreateCsc(&descr_,
                                            4,
                                            4,
                                            4,
                                            d_idx1_.data(),
                                            d_idx2_.data(),
                                            val_ptr,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_BASE_ZERO,
                                            value_type);
                break;
            case HIPSPARSE_FORMAT_COO:
                d_idx1_.copy_from_host({0, 1, 2, 3});
                d_idx2_.copy_from_host({0, 1, 2, 3});
                status = hipsparseCreateCoo(&descr_,
                                            4,
                                            4,
                                            4,
                                            d_idx1_.data(),
                                            d_idx2_.data(),
                                            val_ptr,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_BASE_ZERO,
                                            value_type);
                break;
            case HIPSPARSE_FORMAT_COO_AOS:
                d_idx1_.copy_from_host({0, 0, 1, 1, 2, 2, 3, 3});
                status = hipsparseCreateCooAoS(&descr_,
                                               4,
                                               4,
                                               4,
                                               d_idx1_.data(),
                                               val_ptr,
                                               HIPSPARSE_INDEX_32I,
                                               HIPSPARSE_INDEX_BASE_ZERO,
                                               value_type);
                break;
            case HIPSPARSE_FORMAT_BLOCKED_ELL:
                // 4x4 matrix with block size 2 -> 2x2 block grid, 1 block per row (ellCols = 2)
                // Needs 2*2*2 = 8 values; reallocate value buffer to 8 elements.
                if(value_type == HIP_R_64F)
                {
                    d_val_f64_.copy_from_host(std::vector<double>(8, 1.0));
                    val_ptr = d_val_f64_.data();
                }
                else
                {
                    d_val_f32_.copy_from_host(std::vector<float>(8, 1.0f));
                    val_ptr = d_val_f32_.data();
                }
                d_idx1_.copy_from_host({0, 1});
                status = hipsparseCreateBlockedEll(&descr_,
                                                   4,
                                                   4,
                                                   2,
                                                   2,
                                                   d_idx1_.data(),
                                                   val_ptr,
                                                   HIPSPARSE_INDEX_32I,
                                                   HIPSPARSE_INDEX_BASE_ZERO,
                                                   value_type);
                break;
            case HIPSPARSE_FORMAT_BSR:
                // 4x4 matrix with 2x2 blocks -> mb=2, nb=2, nnzb=2 (8 values)
                if(value_type == HIP_R_64F)
                {
                    d_val_f64_.copy_from_host(std::vector<double>(8, 1.0));
                    val_ptr = d_val_f64_.data();
                }
                else
                {
                    d_val_f32_.copy_from_host(std::vector<float>(8, 1.0f));
                    val_ptr = d_val_f32_.data();
                }
                d_idx1_.copy_from_host({0, 1, 2});
                d_idx2_.copy_from_host({0, 1});
                status = hipsparseCreateBsr(&descr_,
                                            2,
                                            2,
                                            2,
                                            2,
                                            2,
                                            d_idx1_.data(),
                                            d_idx2_.data(),
                                            val_ptr,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_32I,
                                            HIPSPARSE_INDEX_BASE_ZERO,
                                            value_type,
                                            HIPSPARSE_ORDER_ROW);
                break;
            case HIPSPARSE_FORMAT_SLICED_ELL:
                // Two slices of two rows, one value per row
                d_idx1_.copy_from_host({0, 2, 4});
                d_idx2_.copy_from_host({0, 1, 2, 3});
                status = hipsparseCreateSlicedEll(&descr_,
                                                  4,
                                                  4,
                                                  4,
                                                  4,
                                                  2,
                                                  d_idx1_.data(),
                                                  d_idx2_.data(),
                                                  val_ptr,
                                                  HIPSPARSE_INDEX_32I,
                                                  HIPSPARSE_INDEX_32I,
                                                  HIPSPARSE_INDEX_BASE_ZERO,
                                                  value_type);
                break;
            default:
                break;
            }

            if(status != HIPSPARSE_STATUS_SUCCESS)
            {
                throw_hipsparse_error("SmallSpMat create", status);
            }
        }

        ~SmallSpMat()
        {
            if(descr_ != nullptr)
            {
                const hipsparseStatus_t status = hipsparseDestroySpMat(descr_);
                if(status != HIPSPARSE_STATUS_SUCCESS)
                {
                    log_hipsparse_error("hipsparseDestroySpMat", status);
                }
            }
        }

        SmallSpMat(const SmallSpMat&) = delete;
        SmallSpMat& operator=(const SmallSpMat&) = delete;

        operator hipsparseSpMatDescr_t() const
        {
            return descr_;
        }
    };

    class LocalMatDescr
    {
        hipsparseMatDescr_t descr_ = nullptr;

    public:
        LocalMatDescr()
        {
            const hipsparseStatus_t status = hipsparseCreateMatDescr(&descr_);
            if(status != HIPSPARSE_STATUS_SUCCESS)
            {
                throw_hipsparse_error("hipsparseCreateMatDescr", status);
            }
        }

        ~LocalMatDescr()
        {
            if(descr_ != nullptr)
            {
                const hipsparseStatus_t status = hipsparseDestroyMatDescr(descr_);
                if(status != HIPSPARSE_STATUS_SUCCESS)
                {
                    log_hipsparse_error("hipsparseDestroyMatDescr", status);
                }
            }
        }

        LocalMatDescr(const LocalMatDescr&) = delete;
        LocalMatDescr& operator=(const LocalMatDescr&) = delete;

        operator hipsparseMatDescr_t() const
        {
            return descr_;
        }
    };
} // namespace hipsparse_simple_test

#endif // HIPSPARSE_SIMPLE_TEST_HELPERS_HPP
