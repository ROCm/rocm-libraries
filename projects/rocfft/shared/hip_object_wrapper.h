/******************************************************************************
* Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
* THE SOFTWARE.
*******************************************************************************/

#ifndef ROCFFT_HIP_OBJ_WRAPPER_H
#define ROCFFT_HIP_OBJ_WRAPPER_H

#include "rocfft_hip.h"
#include <stdexcept>
#include <type_traits>
#include <utility>

// RAII wrapper around HIP objects (or rocfft objects if TSuccess == rocfft_status_success).
// TCreate and TDestroy are the functions creating and destroying the objects, or both nullptr
// for functions only known at runtime (e.g., loaded from a library). In that case, the destroy
// function is given at construction and must remain callable while the wrapper owns an object,
// and objects are created with alloc_with_err_using(create_function, ...).
template <typename T, auto TCreate, auto TDestroy, auto TSuccess = hipSuccess, auto Tinit = nullptr>
struct hip_object_wrapper_t
{
    static constexpr bool runtime_functions = std::is_null_pointer_v<decltype(TDestroy)>;
    static_assert(std::is_null_pointer_v<decltype(TCreate)> == runtime_functions,
                  "TCreate and TDestroy must both be functions, or both nullptr");
    using destroy_t = std::remove_cv_t<decltype(TSuccess)> (*)(T);

    hip_object_wrapper_t()
        : obj(Tinit)
        , owned(true)
        , runtime_destroy(nullptr)
    {
        static_assert(!runtime_functions, "the destroy function must be given at construction");
    }

    explicit hip_object_wrapper_t(destroy_t destroy)
        : obj(Tinit)
        , owned(true)
        , runtime_destroy(destroy)
    {
        static_assert(runtime_functions, "the destroy function is a template argument");
    }

    template <typename... Args>
    void alloc(Args&&... arg)
    {
        const auto ret = alloc_with_err(std::forward<Args>(arg)...);
        if(ret != TSuccess)
        {
            if constexpr(std::is_same_v<decltype(TSuccess), hipError_t>)
                throw hip_runtime_error("hip object allocation failure", ret);
            else
                throw std::runtime_error("object allocation failure");
        }
    }

    template <typename... Args>
    auto alloc_with_err(Args&&... arg)
    {
        static_assert(!runtime_functions, "use alloc_with_err_using");
        free();
        auto ret = TCreate(&obj, std::forward<Args>(arg)...);
        // also owns what a failed creation may leave behind
        owned = true;
        return ret;
    }

    // creates the object with create(&object, arg...) instead of TCreate
    template <typename Create, typename... Args>
    auto alloc_with_err_using(Create create, Args&&... arg)
    {
        if constexpr(runtime_functions)
        {
            if(!runtime_destroy)
                throw std::logic_error("hip_object_wrapper_t: no function to destroy the object");
        }
        free();
        auto ret = create(&obj, std::forward<Args>(arg)...);
        // also owns what a failed creation may leave behind
        owned = true;
        return ret;
    }

    void free()
    {
        if(obj != Tinit && owned)
        {
            if constexpr(runtime_functions)
            {
                // always set when an object is owned: alloc_with_err_using() checks it
                if(runtime_destroy)
                    (void)runtime_destroy(obj);
            }
            else
                (void)TDestroy(obj);
        }
        obj = Tinit;
    }

    operator const T&() const
    {
        return obj;
    }

    operator bool() const
    {
        return obj != Tinit;
    }

    ~hip_object_wrapper_t()
    {
        free();
    }

    hip_object_wrapper_t(const hip_object_wrapper_t&) = delete;
    hip_object_wrapper_t& operator=(const hip_object_wrapper_t&) = delete;
    hip_object_wrapper_t(hip_object_wrapper_t&& other)
        : obj(other.obj)
        , owned(other.owned)
        , runtime_destroy(other.runtime_destroy)
    {
        other.obj   = Tinit;
        other.owned = false;
    }

    hip_object_wrapper_t& operator=(hip_object_wrapper_t&& other)
    {
        std::swap(obj, other.obj);
        std::swap(owned, other.owned);
        std::swap(runtime_destroy, other.runtime_destroy);
        return *this;
    }

    static hip_object_wrapper_t make_nonowned(T p)
    {
        hip_object_wrapper_t ret;
        ret.obj   = p;
        ret.owned = false;
        return ret;
    }

    const T get_raw() const
    {
        return obj;
    }

    // relinquish the object, which the caller becomes responsible for
    T release()
    {
        return std::exchange(obj, Tinit);
    }

private:
    T    obj;
    bool owned = true;
    // used only if runtime_functions
    destroy_t runtime_destroy = nullptr;
};

typedef hip_object_wrapper_t<hipStream_t, hipStreamCreate, hipStreamDestroy>  hipStream_wrapper_t;
typedef hip_object_wrapper_t<hipEvent_t, hipEventCreate, hipEventDestroy>     hipEvent_wrapper_t;
typedef hip_object_wrapper_t<hipModule_t, hipModuleLoadData, hipModuleUnload> hipModule_wrapper_t;

#endif // ROCFFT_HIP_OBJ_WRAPPER_H
