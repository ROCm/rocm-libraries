// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "CompiledProgram.hpp"
#include "HiprtcModuleCache.hpp"
#include "IKernelCompiler.hpp"
#include "device/ScopedDevice.hpp"

#include <memory>

namespace hip_kernel_provider::compilation
{

class HiprtcKernelCompiler : public IKernelCompiler
{
public:
    /// Compiles @p kernelFileName and loads it on the current device -- the one the caller
    /// read the device properties behind @p options from. The kernels of the result are
    /// bound to that device: they launch there and refuse a stream from another device.
    std::unique_ptr<ICompiledProgram>
        compile(const std::string& kernelFileName,
                const std::vector<std::string>& options) const override
    {
        const int deviceOrdinal = device::currentDeviceOrdinal();

        // Try to use a cached Program object based on a key of filename, compilation
        // options and device. A nullptr will be returned if this fails, in which case
        // create the compilation objects directly, which will generate a more helpful
        // exception if the program cannot be created.
        const auto program = moduleCache().getOrLoad(kernelFileName, options, deviceOrdinal);
        if(program)
        {
            return std::make_unique<CompiledProgram>(program);
        }
        return std::make_unique<CompiledProgram>(std::make_shared<Program>(
            kernelFileName, Program::compileBinary(kernelFileName, options), deviceOrdinal));
    }

    static HiprtcModuleCache& moduleCache()
    {
        static HiprtcModuleCache s_cache;
        return s_cache;
    }
};

} // namespace hip_kernel_provider::compilation
