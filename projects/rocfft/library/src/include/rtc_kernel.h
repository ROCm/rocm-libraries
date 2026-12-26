// Copyright (C) 2021 - 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef ROCFFT_RTC_H
#define ROCFFT_RTC_H

#include "load_store_ops.h"
#include "rocfft/rocfft.h"
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../../../shared/arithmetic.h"
#include "../../../shared/hip_object_wrapper.h"
#include "../../../shared/rocfft_complex.h"
#include "../device/kernels/callback.h"
#include "rtc_generator.h"

struct DeviceCallIn;
class TreeNode;
class LeafNode;
struct GridParam;
// Helper class that handles alignment of kernel arguments
class RTCKernelArgs
{
public:
    RTCKernelArgs() = default;
    explicit RTCKernelArgs(KIntType itype)
        : itype(itype)
    {
    }
    // append a value for an argument declared as "integer_type"
    void append_kint(size_t value, const std::optional<KIntType>& forced_itype = std::nullopt)
    {
        const auto arg_type = forced_itype.has_value() ? forced_itype.value() : itype;

        switch(arg_type)
        {
        case KIntType::U32:
        {
            if(value > std::numeric_limits<unsigned int>::max())
                throw std::runtime_error("index value overflows 32-bit kernel kint_type");
            unsigned int v = static_cast<unsigned int>(value);
            append(&v, sizeof(v));
            break;
        }
        case KIntType::U64:
        {
            unsigned long long v = value;
            append(&v, sizeof(v));
            break;
        }
        }
    }
    void append_ptr(const void* ptr)
    {
        append(&ptr, sizeof(void*));
    }
    void append_size_t(size_t s)
    {
        append(&s, sizeof(size_t));
    }
    void append_unsigned_int(unsigned int i)
    {
        append(&i, sizeof(unsigned int));
    }
    void append_unsigned_long_long(unsigned long long i)
    {
        append(&i, sizeof(unsigned long long));
    }
    void append_int(int i)
    {
        append(&i, sizeof(int));
    }
    void append_double(double d)
    {
        append(&d, sizeof(double));
    }
    void append_float(float f)
    {
        append(&f, sizeof(float));
    }
    void append_half(rocfft_fp16 f)
    {
        append(&f, sizeof(rocfft_fp16));
    }
    template <typename T>
    void append_struct(const T& data)
    {
        append(&data, sizeof(T), 8);
    }

    size_t size_bytes() const
    {
        return buf.size();
    }
    void* data()
    {
        return buf.data();
    }

private:
    void append(const void* src, size_t nbytes, size_t align = 0)
    {
        // values need to be aligned to their width (i.e. 8-byte values
        // need 8-byte alignment, 4-byte needs 4-byte alignment)
        if(align == 0)
            align = nbytes;

        size_t oldsize = buf.size();
        size_t padding = oldsize % align ? align - (oldsize % align) : 0;
        buf.resize(oldsize + padding + nbytes);
        std::copy_n(static_cast<const char*>(src), nbytes, buf.begin() + oldsize + padding);
    }

    std::vector<char> buf;
    KIntType          itype = KIntType::U32;
};

// Base class for a runtime compiled kernel.  Subclassed for
// different kernel types that each have their own details about how
// to be launched.
struct RTCKernel
{
    // try to compile kernel for node, and attach compiled kernel to
    // node if successful.  returns nullptr if there is no matching
    // supported scheme + problem size.  throws runtime_error on
    // error.
    static std::shared_future<std::unique_ptr<RTCKernel>>
        runtime_compile(const LeafNode&    node,
                        const std::string& gpu_arch,
                        std::string&       kernel_name,
                        CallbackType       cbtype = CallbackType::NONE);

    // take already-compiled code object and prepare to launch the
    // named kernel.  itype is the width the kernel was generated with,
    // so that get_launch_args can pack "integer_type" arguments to match.
    RTCKernel(const std::string&                       kernel_name,
              KIntType                                 itype,
              std::shared_future<hipModule_wrapper_t>& module,
              dim3                                     gridDim  = {},
              dim3                                     blockDim = {});

    virtual ~RTCKernel()
    {
        kernel = nullptr;

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
        std::lock_guard<std::mutex> lock(active_modules_mutex);
        // decrement refcount and remove the module from the map if it's no longer used
        auto it = active_modules.find(rtc_module_key{kernel_name, deviceId});
        if(it != active_modules.end())
        {
            it->second.refcount--;
            if(it->second.refcount == 0)
                active_modules.erase(it);
        }
#endif
    }

    // disallow copies, since we expect this to be managed by smart ptr
    RTCKernel(const RTCKernel&) = delete;
    RTCKernel(RTCKernel&&)      = delete;

    void operator=(const RTCKernel&) = delete;

    // normal launch from within rocFFT execution plan
    void launch(DeviceCallIn& data, const hipDeviceProp_t& deviceProp);
    // direct launch with kernel args
    void launch(RTCKernelArgs&         kargs,
                dim3                   gridDim,
                dim3                   blockDim,
                unsigned int           lds_bytes,
                const hipDeviceProp_t& deviceProp,
                hipStream_t            stream = nullptr);

    // normal launch from within rocFFT execution plan
    bool get_occupancy(dim3 blockDim, unsigned int lds_bytes, int& occupancy);

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
    // Subclasses implement this - each kernel type has different
    // parameters
    virtual RTCKernelArgs get_launch_args(DeviceCallIn& data) = 0;
#endif

    // function to construct the correct RTCKernel object, given a
    // kernel name and its code object module
    using rtckernel_construct_t = std::function<std::unique_ptr<RTCKernel>(
        const std::string&, std::shared_future<hipModule_wrapper_t>&, dim3, dim3)>;

    // grid parameters for this kernel.  may be set by runtime
    // compilation, if compilation of this kernel type knows how to.
    // Otherwise, TreeNode::SetupGridParam_internal will do it
    // later.
    dim3 gridDim;
    dim3 blockDim;

    const std::string kernel_name;
    const KIntType    itype;
    const int         deviceId = hipInvalidDeviceId;

protected:
    // Argument buffer that packs arguments declared as integer_type" at
    // the width this kernel was generated with.  get_launch_args
    // implementations must build their arguments through this - a
    // default-constructed RTCKernelArgs always packs 32-bit, which
    // silently misaligns every argument of a 64-bit kernel.
    RTCKernelArgs make_launch_args() const
    {
        return RTCKernelArgs(itype);
    }

    // Hang on to the module that was used to construct this kernel, to
    // ensure that the module lives long enough.  Normally we'd expect
    // the module to be kept alive by the active_modules map below, but
    // it's possible to have standalone RTCKernels too.
    const std::shared_future<hipModule_wrapper_t> module;
    hipFunction_t                                 kernel = nullptr;

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
    struct RTCGenerator
    {
        kernel_name_gen_t     generate_name;
        kernel_src_gen_t      generate_src;
        rtckernel_construct_t construct_rtckernel;

        virtual bool valid() const
        {
            return generate_name && generate_src && construct_rtckernel;
        }
        // generator is the correct type, but kernel is already compiled
        virtual bool is_pre_compiled() const
        {
            return false;
        }

        // if known at compile time, the grid parameters of the kernel
        // to launch with
        dim3 gridDim;
        dim3 blockDim;
    };

    // runtime compile a kernel, given a generator struct that
    // indicates how to generate code for it
    static std::shared_future<std::unique_ptr<RTCKernel>>
        runtime_compile(const RTCGenerator&            generator,
                        const std::string&             gpu_arch,
                        std::string&                   kernel_name,
                        const std::optional<LoadOps>&  loadOps,
                        const std::optional<StoreOps>& storeOps);

    // Keep track of modules that have been requested, so that if two
    // identical kernel requests come at the same time, we only
    // create one module.  Modules are per-device so that needs to be
    // part of the key.
    struct rtc_module_key
    {
        std::string kernel_name;
        int         deviceId = 0;
        bool        operator<(const rtc_module_key& other) const
        {
            if(kernel_name < other.kernel_name)
                return true;
            if(kernel_name > other.kernel_name)
                return false;
            return deviceId < other.deviceId;
        };
    };

    // Cache of actively used HIP modules.  As kernels are requested
    // for plans in RTCKernel::runtime_compile, a std::shared_future
    // for the module is added here.  Subsequent requests for the same
    // kernel will increase the refcount of the module and avoid
    // creating a new duplicate module.
    //
    // As RTCKernel objects are destroyed, the refcounts are decreased,
    // and the modules are freed when nothing references them anymore.
    struct rtc_module_t
    {
        std::shared_future<hipModule_wrapper_t> module;
        size_t                                  refcount = 0;
    };
    static std::map<rtc_module_key, rtc_module_t> active_modules;
    static std::mutex                             active_modules_mutex;
#endif

    static int get_current_hip_device();
};

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS

// helper functions to construct pieces of RTC kernel names
static const char* rtc_array_type_name(rocfft_array_type type)
{
    // hermitian is the same as complex in terms of generated code,
    // so give them the same names in kernels
    switch(type)
    {
    case rocfft_array_type_complex_interleaved:
    case rocfft_array_type_hermitian_interleaved:
        return "_CI";
    case rocfft_array_type_complex_planar:
    case rocfft_array_type_hermitian_planar:
        return "_CP";
    case rocfft_array_type_real:
        return "_R";
    default:
        return "_UN";
    }
}

static const char* rtc_kint_name(KIntType itype)
{
    switch(itype)
    {
    case KIntType::U32:
        return "_i32";
    case KIntType::U64:
        return "_i64";
    }

    throw std::runtime_error("Invalid integer type");
}

static const char* rtc_kint_type(KIntType itype)
{
    switch(itype)
    {
    case KIntType::U32:
        return "unsigned int";
    case KIntType::U64:
        return "unsigned long long";
    }

    throw std::runtime_error("Invalid integer type");
}

static const char* rtc_kint_type_decl(KIntType itype)
{
    switch(itype)
    {
    case KIntType::U32:
        return "typedef unsigned int integer_type;\n";
    case KIntType::U64:
        return "typedef unsigned long long integer_type;\n";
    }

    throw std::runtime_error("Invalid integer type");
}

static const char* rtc_precision_name(rocfft_precision precision)
{
    switch(precision)
    {
    case rocfft_precision_single:
        return "_sp";
    case rocfft_precision_double:
        return "_dp";
    case rocfft_precision_half:
        return "_half";
    }
}

static const char* rtc_precision_type_decl(rocfft_precision precision, bool is_complex = true)
{
    switch(precision)
    {
    case rocfft_precision_single:
        return is_complex ? "typedef rocfft_complex<float> scalar_type;\n"
                          : "typedef float scalar_type;\n";
    case rocfft_precision_double:
        return is_complex ? "typedef rocfft_complex<double> scalar_type;\n"
                          : "typedef double scalar_type;\n";
    case rocfft_precision_half:
        return is_complex ? "typedef rocfft_complex<rocfft_fp16> scalar_type;\n"
                          : "typedef rocfft_fp16 scalar_type;\n";
    }
}

static const char* rtc_cbtype_name(CallbackType cbtype)
{
    switch(cbtype)
    {
    case CallbackType::NONE:
        return "";
    case CallbackType::USER_LOAD_STORE:
        return "_CB";
    case CallbackType::USER_LOAD_STORE_R2C:
        return "_CBr2c";
    case CallbackType::USER_LOAD_STORE_C2R:
        return "_CBc2r";
    }
}

// Pack `num_blocks` 1-D thread blocks of `block_size` threads into a 1-D or 2-D
// launch grid whose dimensions fit within both the 2^32 - 1 work-items-per-dim
// dispatch limit and `prop.maxGridSize` (when populated).
//
// Kernels using a split (`gridDim.y > 1`) grid must derive their linear block/thread
// index across both X and Y in 64 bits and tolerate excess threads/blocks from
// rounding up past `num_blocks`.
static inline dim3 flat_grid_dim_for_blocks(size_t                 num_blocks,
                                            unsigned int           block_size,
                                            const hipDeviceProp_t& prop)
{
    if(block_size == 0)
        throw std::runtime_error("block_size must be non-zero");
    if(num_blocks == 0)
        return {0, 1, 1};

    constexpr size_t max_items = std::numeric_limits<uint32_t>::max();
    size_t           max_x     = max_items / block_size;
    if(prop.maxGridSize[0] > 0)
        max_x = std::min<size_t>(max_x, static_cast<size_t>(prop.maxGridSize[0]));
    if(num_blocks <= max_x)
        return {static_cast<unsigned int>(num_blocks), 1, 1};

    const size_t max_y  = prop.maxGridSize[1] > 0
                              ? std::min<size_t>(max_items, static_cast<size_t>(prop.maxGridSize[1]))
                              : max_items;
    const size_t grid_y = DivRoundingUp<size_t>(num_blocks, max_x);
    if(grid_y > max_y)
        throw std::runtime_error("work item count too large to dispatch as a 2D grid");
    const size_t grid_x = DivRoundingUp<size_t>(num_blocks, grid_y);
    return {static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y), 1};
}

static inline dim3
    flat_grid_dim(size_t work_items, unsigned int block_size, const hipDeviceProp_t& prop)
{
    if(block_size == 0)
        throw std::runtime_error("block_size must be non-zero");
    return flat_grid_dim_for_blocks(
        DivRoundingUp<size_t>(work_items, block_size), block_size, prop);
}

// Thread index for a one-thread-per-element grid laid out by flat_grid_dim.
//
// A grid that fits in X alone indexes in integer_type, keeping the index 32-bit
// for the common case.  Once the grid spills into Y, compute the index in 64-bit
// size_t so rounding up past 2^32 - 1 threads cannot wrap even if integer_type is U32.
static inline const char* flat_grid_thread_index(bool splitGrid)
{
    if(!splitGrid)
        return "threadIdx.x + static_cast<integer_type>(blockIdx.x) * blockDim.x";

    return "threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x"
           " + static_cast<size_t>(blockIdx.y) * gridDim.x * blockDim.x";
}
#endif

#endif
