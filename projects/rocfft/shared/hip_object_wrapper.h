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
#include <type_traits>
#include <utility>

// RAII wrapper around HIP objects (or rocfft objects if TSuccess == rocfft_status_success)
template <typename T, auto TCreate, auto TDestroy, auto TSuccess = hipSuccess, auto Tinit = nullptr>
struct hip_object_wrapper_t
{
    hip_object_wrapper_t()
        : obj(Tinit)
        , owned(true)
    {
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
        free();
        auto ret = TCreate(&obj, std::forward<Args>(arg)...);
        owned    = (ret == TSuccess);
        return ret;
    }

    void free()
    {
        if(obj != Tinit && owned)
        {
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
    {
        other.obj   = Tinit;
        other.owned = false;
    }

    hip_object_wrapper_t& operator=(hip_object_wrapper_t&& other)
    {
        std::swap(obj, other.obj);
        std::swap(owned, other.owned);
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
};

typedef hip_object_wrapper_t<hipStream_t, hipStreamCreate, hipStreamDestroy>  hipStream_wrapper_t;
typedef hip_object_wrapper_t<hipEvent_t, hipEventCreate, hipEventDestroy>     hipEvent_wrapper_t;
typedef hip_object_wrapper_t<hipModule_t, hipModuleLoadData, hipModuleUnload> hipModule_wrapper_t;

// hip_object_wrapper_t assumes a pointer-to-wrapped-type is the first
// argument to the create function, so declare a lambda to allow the
// wrapper to handle hipStreamEndCapture having the pointer-to-graph
// second
namespace
{
    auto hipgraph_create_from_stream_capture
        = [](hipGraph_t* graph, hipStream_t stream) { return hipStreamEndCapture(stream, graph); };
}
typedef hip_object_wrapper_t<hipGraph_t, hipgraph_create_from_stream_capture, hipGraphDestroy>
    hipGraph_wrapper_t;
typedef hip_object_wrapper_t<hipGraphExec_t, hipGraphInstantiate, hipGraphExecDestroy>
    hipGraphExec_wrapper_t;

#endif // ROCFFT_HIP_OBJ_WRAPPER_H
