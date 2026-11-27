// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * rocke_runtime/kernel.hpp -- from a kernel built with the C builder
 * (rocke/ir.h) to a result on the device, with no Python in the process:
 * lower, compile to a code object, load, pack arguments, launch.
 *
 *   Python                                      C++ (this file)
 *   helpers/compile.py compile_kernel        -> rocke::compile_kernel
 *   helpers/compile.py KernelArtifact        -> rocke::KernelArtifact
 *   runtime/packing.py pack_args             -> rocke::KernelArgs
 *   runtime/hip_module.py Runtime.load_module,
 *     Module.get_function                    -> rocke::Module
 *   runtime/hip_module.py Runtime.launch     -> rocke::launch
 *   runtime/device_array.py DeviceArray      -> rocke::DeviceBuffer (bytes only)
 *
 * A developer and test helper, not part of the engine: header-only, C++ only,
 * never compiled into rocke_core. Use it through the CMake target
 * rocke_runtime (option ROCKE_BUILD_RUNTIME), which adds HIP.
 *
 * Every failure throws std::runtime_error: a lowering failure with the
 * engine's message, a COMGR failure as rocke_runtime/comgr.hpp describes, a
 * HIP failure with the call's name and HIP's error string.
 */
#ifndef ROCKE_RUNTIME_KERNEL_HPP
#define ROCKE_RUNTIME_KERNEL_HPP

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "rocke/arch_target.h"
#include "rocke/ir.h"
#include "rocke/lower_llvm.h"
#include "rocke_runtime/comgr.hpp"

namespace rocke
{

// What compile_kernel made of one kernel. `kernel_name` is the symbol to pass
// to Module::function. Times are wall time in milliseconds.
struct KernelArtifact
{
    std::string kernel_name;
    std::string llvm_ir;
    std::vector<std::byte> hsaco;
    double lower_ms = 0;
    CompileTimings comgr;
};

namespace detail
{

inline void hip_check(hipError_t status, const std::string& where)
{
    if(status != hipSuccess)
        throw std::runtime_error(where + ": " + hipGetErrorString(status));
}

// Python's _is_zero_agpr_alloc: the kernel's agpr_alloc attribute, an int pair
// or "min,max" text, allows no AGPR at all.
inline bool zero_agpr_alloc(const rocke_attr_value_t* value)
{
    if(!value)
        return false;
    if(value->kind == ROCKE_ATTR_INT_LIST)
        return value->u.ilist.count == 2 && value->u.ilist.ints[0] == 0
               && value->u.ilist.ints[1] == 0;
    if(value->kind != ROCKE_ATTR_STR || !value->u.s)
        return false;
    // Two integers, both zero, around one comma; blanks around either are
    // allowed as Python's int() allows them.
    const char* text = value->u.s;
    for(const char terminator : {',', '\0'})
    {
        char* end = nullptr;
        if(std::strtol(text, &end, 10) != 0 || end == text)
            return false;
        while(*end == ' ')
            ++end;
        if(*end != terminator)
            return false;
        text = end + 1;
    }
    return true;
}

// Python's _comgr_options_for_kernel. The VGPR MFMA form is part of the
// kernel, not a hint: a kernel that asks for it, or that allows no AGPR, is a
// different kernel without the option, so it is never left out.
inline std::vector<std::string> comgr_options(const rocke_kernel_def_t* kernel)
{
    std::vector<std::string> options = {"-O3"};
    const rocke_attr_value_t* form = rocke_attr_get(&kernel->attrs, "mfma_vgpr_form");
    const bool wants_form = form
                            && ((form->kind == ROCKE_ATTR_BOOL && form->u.b)
                                || (form->kind == ROCKE_ATTR_INT && form->u.i != 0));
    if(wants_form || zero_agpr_alloc(rocke_attr_get(&kernel->attrs, "agpr_alloc")))
    {
        options.emplace_back("-mllvm");
        options.emplace_back("-amdgpu-mfma-vgpr-form");
    }
    return options;
}

} // namespace detail

// Lower `kernel` for `arch` and compile it to a code object.
//
// `arch` is a target id: "gfx950", or with features, "gfx942:sramecc+:xnack-"
// (what hipDeviceProp_t::gcnArchName holds). Its base architecture selects the
// lowering and the id, without a profile suffix, names the compiler target.
// Nothing here queries a device.
//
// The IR is lowered with ROCKE_LLVM_FLAVOR_AUTO and compiled by the COMGR
// library that choice read its compiler version from (rocke_runtime/comgr.hpp
// says how it is found). The COMGR options are those the Python compile_kernel
// derives from the kernel's attributes: "-O3", plus "-mllvm
// -amdgpu-mfma-vgpr-form" for a kernel with mfma_vgpr_form or a zero
// agpr_alloc. Backend flags require positive evidence for the loaded compiler's
// LLVM major. This helper targets the requested processor without generic fallback.
inline KernelArtifact compile_kernel(const rocke_kernel_def_t* kernel, const std::string& arch)
{
    if(!kernel)
        throw std::runtime_error("compile_kernel: no kernel");
    char lower_arch[128];
    char compiler_target[128];
    if(!rocke_base_arch_from_target_id(arch.c_str(), lower_arch, sizeof lower_arch)
       || !rocke_compiler_target_from_target_id(
           arch.c_str(), compiler_target, sizeof compiler_target))
        throw std::runtime_error("compile_kernel: no target id");

    KernelArtifact artifact;
    artifact.kernel_name = kernel->name;
    char* text = nullptr;
    char reason[ROCKE_ERR_MSG_CAP] = {0};
    const auto start = std::chrono::steady_clock::now();
    const rocke_status_t status = rocke_lower_kernel_to_llvm_ex(
        kernel, ROCKE_LLVM_FLAVOR_AUTO, lower_arch, &text, reason, sizeof reason);
    artifact.lower_ms
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
    if(status != ROCKE_OK || !text)
        throw std::runtime_error("lowering kernel '" + artifact.kernel_name + "' for " + lower_arch
                                 + " failed: " + reason);
    artifact.llvm_ir = text;
    std::free(text);
    artifact.hsaco = Compiler::compile(artifact.llvm_ir,
                                       Compiler::isa_for(compiler_target),
                                       detail::comgr_options(kernel),
                                       &artifact.comgr);
    return artifact;
}

// The kernel argument buffer of one launch: each argument at the next offset
// that is a multiple of its size (8 bytes for a pointer, i64 or f64, 4 for i32
// or f32), in parameter order, as the AMDGPU kernarg ABI lays them out. Append
// the arguments in the order of the kernel's rocke_b_param calls.
class KernelArgs
{
public:
    KernelArgs& ptr(const void* p)
    {
        return put(&p, sizeof p);
    }
    KernelArgs& i32(int32_t v)
    {
        return put(&v, sizeof v);
    }
    KernelArgs& i64(int64_t v)
    {
        return put(&v, sizeof v);
    }
    KernelArgs& f32(float v)
    {
        return put(&v, sizeof v);
    }
    KernelArgs& f64(double v)
    {
        return put(&v, sizeof v);
    }

    const void* data() const
    {
        return bytes_.data();
    }
    size_t size() const
    {
        return bytes_.size();
    }

private:
    // Every argument type here is aligned to its own size.
    KernelArgs& put(const void* value, size_t size)
    {
        static_assert(sizeof(void*) == 8, "a kernel pointer argument is 8 bytes");
        bytes_.resize((bytes_.size() + size - 1) / size * size);
        const auto* first = static_cast<const std::byte*>(value);
        bytes_.insert(bytes_.end(), first, first + size);
        return *this;
    }

    std::vector<std::byte> bytes_;
};

struct Dim3
{
    unsigned x = 1;
    unsigned y = 1;
    unsigned z = 1;
};

// Device memory, freed with the object.
class DeviceBuffer
{
public:
    explicit DeviceBuffer(size_t nbytes)
        : size_(nbytes)
    {
        detail::hip_check(hipMalloc(&ptr_, nbytes), "hipMalloc");
    }
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr))
        , size_(std::exchange(other.size_, 0))
    {
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer()
    {
        // A destructor has no way to report the status.
        if(ptr_)
            static_cast<void>(hipFree(ptr_));
    }

    void* get() const
    {
        return ptr_;
    }
    size_t size() const
    {
        return size_;
    }

    void upload(const void* host, size_t nbytes)
    {
        require_fits(nbytes, "upload");
        detail::hip_check(hipMemcpy(ptr_, host, nbytes, hipMemcpyHostToDevice),
                          "hipMemcpy to device");
    }

    void download(void* host, size_t nbytes) const
    {
        require_fits(nbytes, "download");
        detail::hip_check(hipMemcpy(host, ptr_, nbytes, hipMemcpyDeviceToHost),
                          "hipMemcpy to device");
    }

private:
    void require_fits(size_t nbytes, const char* what) const
    {
        if(nbytes > size_)
            throw std::runtime_error(std::string("DeviceBuffer ") + what + " of "
                                     + std::to_string(nbytes) + " bytes exceeds its "
                                     + std::to_string(size_));
    }

    void* ptr_ = nullptr;
    size_t size_ = 0;
};

// A loaded code object, unloaded with the object.
class Module
{
public:
    explicit Module(const std::vector<std::byte>& hsaco)
        : image_(hsaco)
    {
        detail::hip_check(hipModuleLoadData(&module_, image_.data()), "hipModuleLoadData");
    }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module()
    {
        if(module_)
            static_cast<void>(hipModuleUnload(module_));
    }

    hipFunction_t function(const std::string& name) const
    {
        hipFunction_t fn = nullptr;
        detail::hip_check(hipModuleGetFunction(&fn, module_, name.c_str()),
                          "hipModuleGetFunction(" + name + ")");
        return fn;
    }

private:
    // HIP does not promise to copy the image it is handed, so the module keeps
    // its own for as long as it is loaded, as the Python runtime does.
    std::vector<std::byte> image_;
    hipModule_t module_ = nullptr;
};

// Queue one launch of `fn` on `stream` (nullptr is the default stream) and
// return without waiting. `args` is read when the kernel starts, not when it
// is queued, so it must stay alive and unchanged until synchronize() returns.
inline void launch(hipFunction_t fn,
                   Dim3 grid,
                   Dim3 block,
                   const KernelArgs& args,
                   unsigned shared_bytes = 0,
                   hipStream_t stream = nullptr)
{
    size_t size = args.size();
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                     const_cast<void*>(args.data()),
                     HIP_LAUNCH_PARAM_BUFFER_SIZE,
                     &size,
                     HIP_LAUNCH_PARAM_END};
    detail::hip_check(hipModuleLaunchKernel(fn,
                                            grid.x,
                                            grid.y,
                                            grid.z,
                                            block.x,
                                            block.y,
                                            block.z,
                                            shared_bytes,
                                            stream,
                                            nullptr,
                                            extra),
                      "hipModuleLaunchKernel");
}

// Wait for every launch queued on the current device.
inline void synchronize()
{
    detail::hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
}

} // namespace rocke

#endif // ROCKE_RUNTIME_KERNEL_HPP
