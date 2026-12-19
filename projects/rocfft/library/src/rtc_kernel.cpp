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

#include "rtc_kernel.h"
#include "../../shared/array_predicate.h"
#include "../../shared/device_properties.h"
#include "../../shared/environment.h"
#include "device/generator/stockham_gen.h"

#include "device/kernel-generator-embed.h"
#include "kernel_launch.h"
#include "logging.h"
#include "rtc_bluestein_kernel.h"
#include "rtc_cache.h"
#include "rtc_compile.h"
#include "rtc_realcomplex_kernel.h"
#include "rtc_stockham_kernel.h"
#include "rtc_transpose_kernel.h"
#include "tree_node.h"

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
std::map<RTCKernel::rtc_module_key, RTCKernel::rtc_module_t>& RTCKernel::active_modules()
{
    static auto* modules = new std::map<rtc_module_key, rtc_module_t>;
    return *modules;
}

std::mutex& RTCKernel::active_modules_mutex()
{
    static auto* mutex = new std::mutex;
    return *mutex;
}
#endif

int RTCKernel::get_current_hip_device()
{
    int device = hipInvalidDeviceId;
    if(hipGetDevice(&device) != hipSuccess || device == hipInvalidDeviceId)
        throw std::runtime_error("hipGetDevice failed");
    return device;
}

RTCKernel::RTCKernel(const std::string&                       kernel_name,
                     KIntType                                 itype,
                     std::shared_future<hipModule_wrapper_t>& module,
                     dim3                                     gridDim,
                     dim3                                     blockDim)
    : gridDim(gridDim)
    , blockDim(blockDim)
    , kernel_name(kernel_name)
    , itype(itype)
    , deviceId(get_current_hip_device())
    , module(module)
{
#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
    // if we're only compiling, no need to actually load the code objects
    if(rocfft_getenv("ROCFFT_INTERNAL_COMPILE_ONLY") == "1")
        return;
#endif

    if(hipModuleGetFunction(&kernel, module.get(), kernel_name.c_str()) != hipSuccess)
        throw std::runtime_error("failed to get function " + kernel_name);
}

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
void RTCKernel::launch(DeviceCallIn& data, const hipDeviceProp_t& deviceProp)
{
    RTCKernelArgs kargs = get_launch_args(data);

    const auto& gp = data.gridParam;

    launch(kargs,
           {gp.b_x, gp.b_y, gp.b_z},
           {gp.wgs_x, gp.wgs_y, gp.wgs_z},
           gp.lds_bytes,
           deviceProp,
           data.rocfft_stream);
}
#endif

void RTCKernel::launch(RTCKernelArgs&         kargs,
                       dim3                   gridDim,
                       dim3                   blockDim,
                       unsigned int           lds_bytes,
                       const hipDeviceProp_t& deviceProp,
                       hipStream_t            stream)
{
    launch_limits_check(kernel_name, gridDim, blockDim, deviceProp);
    auto  size     = kargs.size_bytes();
    void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                      kargs.data(),
                      HIP_LAUNCH_PARAM_BUFFER_SIZE,
                      &size,
                      HIP_LAUNCH_PARAM_END};

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
    if(LOG_PLAN_ENABLED())
    {
        int        max_blocks_per_sm;
        hipError_t ret = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blocks_per_sm, kernel, blockDim.x * blockDim.y * blockDim.z, lds_bytes);
        rocfft_ostream* kernelplan_stream = LogSingleton::GetInstance().GetPlanOS();
        if(ret == hipSuccess)
            *kernelplan_stream << "Kernel occupancy: " << max_blocks_per_sm << std::endl;
        else
            *kernelplan_stream << "Can not retrieve occupancy info." << std::endl;
    }
#endif

    if(hipModuleLaunchKernel(kernel,
                             gridDim.x,
                             gridDim.y,
                             gridDim.z,
                             blockDim.x,
                             blockDim.y,
                             blockDim.z,
                             lds_bytes,
                             stream,
                             nullptr,
                             config)
       != hipSuccess)
        throw std::runtime_error("hipModuleLaunchKernel failure");
}

bool RTCKernel::get_occupancy(dim3 blockDim, unsigned int lds_bytes, int& occupancy)
{
    hipError_t ret = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
        &occupancy, kernel, blockDim.x * blockDim.y * blockDim.z, lds_bytes);

    return ret == hipSuccess;
}

std::shared_future<std::unique_ptr<RTCKernel>>
    RTCKernel::runtime_compile(const LeafNode&    node,
                               const std::string& gpu_arch,
                               std::string&       kernel_name,
                               CallbackType       cbtype)
{
#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
    RTCGenerator generator;
    // try each type of generator until one is valid
    generator = RTCKernelStockham::generate_from_node(node, gpu_arch, cbtype);
    if(!generator.valid())
        generator = RTCKernelTranspose::generate_from_node(node, gpu_arch, cbtype);
    if(!generator.valid())
        generator = RTCKernelRealComplex::generate_from_node(node, gpu_arch, cbtype);
    if(!generator.valid())
        generator = RTCKernelRealComplexEven::generate_from_node(node, gpu_arch, cbtype);
    if(!generator.valid())
        generator = RTCKernelRealComplexEvenTranspose::generate_from_node(node, gpu_arch, cbtype);
    if(!generator.valid())
        generator = RTCKernelBluesteinSingle::generate_from_node(node, gpu_arch, cbtype);
    if(!generator.valid())
        generator = RTCKernelBluesteinMulti::generate_from_node(node, gpu_arch, cbtype);

    if(generator.valid())
    {
        return runtime_compile(generator, gpu_arch, kernel_name, node.loadOps, node.storeOps);
    }
    // a pre-compiled rtc-stockham-kernel goes here
    else if(generator.is_pre_compiled())
    {
        kernel_name = generator.generate_name();
    }
#endif
    // kernel harness being generated or no kernel found, return
    // null RTCKernel
    std::promise<std::unique_ptr<RTCKernel>> p;
    p.set_value(nullptr);
    return p.get_future();
}

#ifndef ROCFFT_DEBUG_GENERATE_KERNEL_HARNESS
std::shared_future<std::unique_ptr<RTCKernel>>
    RTCKernel::runtime_compile(const RTCKernel::RTCGenerator& generator,
                               const std::string&             gpu_arch,
                               std::string&                   kernel_name,
                               const std::optional<LoadOps>&  loadOps,
                               const std::optional<StoreOps>& storeOps)
{
    int deviceId = get_current_hip_device();

    kernel_name = generator.generate_name();

    // Check the active modules cache to see if we can reuse an
    // existing active module (incrementing its refcount) or if
    // we need to create a whole new module for this kernel
    rtc_module_key                          module_key{kernel_name, deviceId};
    std::promise<hipModule_wrapper_t>       module_promise;
    std::shared_future<hipModule_wrapper_t> module_future;
    bool                                    need_compile = false;
    {
        std::lock_guard<std::mutex> lock(active_modules_mutex());
        auto&                       modules = active_modules();
        auto                        it      = modules.find(module_key);
        if(it == modules.end())
        {
            it                = modules.emplace(module_key, rtc_module_t{}).first;
            it->second.module = module_promise.get_future();
            need_compile      = true;
        }
        // increment refcount of this module
        it->second.refcount++;
        module_future = it->second.module;
    }

    // Construct kernel object from module
    std::promise<std::unique_ptr<RTCKernel>>       kernel_promise;
    std::shared_future<std::unique_ptr<RTCKernel>> kernel_future = kernel_promise.get_future();

    auto make_kernel
        = [deviceId, generator, kernel_name, gpu_arch, need_compile, loadOps, storeOps](
              std::promise<hipModule_wrapper_t>        module_promise,
              std::shared_future<hipModule_wrapper_t>  module_future,
              std::promise<std::unique_ptr<RTCKernel>> kernel_promise) {
              auto module_promise_fulfilled = !need_compile;
              try
              {
                  rocfft_scoped_device rd(deviceId);
                  if(need_compile)
                  {
                      bool has_spirv = (loadOps && loadOps->has_spirv())
                                       || (storeOps && storeOps->has_spirv());

                      std::vector<char> code
                          = RTCCache::cached_compile(kernel_name,
                                                     has_spirv ? ARCH_SPIRV : gpu_arch,
                                                     generator.generate_src,
                                                     generator_sum());

                      // If this is SPIR-V, link it together with the
                      // user-specified callbacks to produce a launchable
                      // code object
                      if(has_spirv)
                      {
                          hipLink_wrapper_t linker;
                          // load and store may share one module; linking it twice
                          // would define each of its symbols twice
                          const bool link_load  = loadOps && loadOps->has_spirv();
                          const bool link_store = storeOps && storeOps->has_spirv()
                                                  && !(link_load
                                                       && storeOps->spirv_cb.bitcode_data
                                                              == loadOps->spirv_cb.bitcode_data);
                          if(link_load)
                              linker.link(loadOps->spirv_cb.bitcode_data.data(),
                                          loadOps->spirv_cb.bitcode_data.size(),
                                          "loadcb.spv");
                          if(link_store)
                              linker.link(storeOps->spirv_cb.bitcode_data.data(),
                                          storeOps->spirv_cb.bitcode_data.size(),
                                          "storecb.spv");
                          linker.link(code.data(), code.size(), (kernel_name + ".spv").c_str());
                          code = linker.complete();

                          // TODO: store linked code in cache
                          //
                          // We're already caching the SPIR-V, but not the linked code.
                          // Linking would need to be repeated in subsequent processes
                          // that want the same kernel+callbacks, but at least the module
                          // cache would ensure that concurrent uses of same
                          // kernel+callbacks in one process will only use one module.
                      }

                      hipModule_wrapper_t module;
                      module.alloc(code.data());
                      module_promise.set_value(std::move(module));
                      module_promise_fulfilled = true;
                  }
                  kernel_promise.set_value(generator.construct_rtckernel(
                      kernel_name, module_future, generator.gridDim, generator.blockDim));
              }
              catch(const std::exception& e)
              {
                  if(LOG_RTC_ENABLED())
                      (*LogSingleton::GetInstance().GetRTCOS()) << e.what() << std::endl;
                  if(!module_promise_fulfilled)
                      module_promise.set_exception(std::current_exception());
                  kernel_promise.set_exception(std::current_exception());
              }
              catch(...)
              {
                  if(LOG_RTC_ENABLED())
                      (*LogSingleton::GetInstance().GetRTCOS())
                          << "Unknown exception in make_kernel" << std::endl;
                  if(!module_promise_fulfilled)
                      module_promise.set_exception(std::current_exception());
                  kernel_promise.set_exception(std::current_exception());
              }
          };

    std::thread compile_thread(make_kernel,
                               std::move(module_promise),
                               std::move(module_future),
                               std::move(kernel_promise));
    // we'll wait for the future so the thread can continue
    // without being managed by this object
    compile_thread.detach();

    return kernel_future;
}
#endif
