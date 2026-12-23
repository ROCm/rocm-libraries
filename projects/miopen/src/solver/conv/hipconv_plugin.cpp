// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/solver/hipconv_plugin.hpp>

#include <miopen/env.hpp>
#include <miopen/errors.hpp>
#include <miopen/filesystem.hpp>
#include <miopen/logger.hpp>
#include <miopen/plugin_library.hpp>

#include <algorithm>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

MIOPEN_DECLARE_ENV_VAR_STR(MIOPEN_HIPCONV_LIB_PATH)

namespace miopen {
namespace solver {
namespace conv {

const HipConvPlugin* HipConvPlugin::Get(const std::string& device_name)
{
    static std::mutex mutex;
    // Never erased: kernel handles and ArchHandles point into the plugins.
    static std::unordered_map<std::string, std::unique_ptr<HipConvPlugin>> plugins;

    const auto gpu = plugin_library::StripDeviceSuffix(device_name);
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = plugins.find(gpu);
    if(it == plugins.end())
    {
        std::unique_ptr<HipConvPlugin> plugin(new HipConvPlugin);
        if(!plugin->Load(gpu))
            plugin.reset();
        it = plugins.emplace(gpu, std::move(plugin)).first;
    }
    return it->second.get();
}

bool HipConvPlugin::Load(const std::string& gpu)
{
    // kpack ships a MIOpenCK* library in the artifact of the GPU its name ends with.
    const fs::path filename{std::string{library_prefix} + "MIOpenCKHipConv_" + gpu +
                            std::string{dynamic_library_postfix}};
    void* const handle =
        plugin_library::OpenFromSearchPath(filename, env::value(MIOPEN_HIPCONV_LIB_PATH));
    if(handle == nullptr)
    {
        MIOPEN_LOG_I2("No hipconv plugin for " << gpu << ": " << plugin_library::GetLastError());
        return false;
    }
    path = filename.string();

    bool missing   = false;
    const auto get = [&](auto& fn, const char* symbol) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
            plugin_library::Resolve(handle, symbol));
        if(fn == nullptr)
        {
            MIOPEN_LOG_W(path << " lacks " << symbol);
            missing = true;
        }
    };

    decltype(&hipconv_plugin_api_version) api_version           = nullptr;
    decltype(&hipconv_plugin_config_version) get_config_version = nullptr;
    get(api_version, "hipconv_plugin_api_version");
    if(missing)
        return false;
    if(const int version = api_version(); version != HIPCONV_PLUGIN_API_VERSION)
    {
        MIOPEN_LOG_W(path << " has plugin API version " << version << ", expected "
                          << HIPCONV_PLUGIN_API_VERSION);
        return false;
    }

    get(get_config_version, "hipconv_plugin_config_version");
    get(last_error, "hipconv_plugin_last_error");
    get(resolve_arch, "hipconv_plugin_resolve_arch");
    get(has_device_code, "hipconv_plugin_has_device_code");
    get(unfold, "hipconv_plugin_unfold");
    get(get_valid_configs, "hipconv_plugin_get_valid_configs");
    get(find_config, "hipconv_plugin_find_config");
    get(find_kernel, "hipconv_plugin_find_kernel");
    get(is_applicable, "hipconv_plugin_is_applicable");
    get(is_deterministic, "hipconv_plugin_is_deterministic");
    get(predicted_time, "hipconv_plugin_get_predicted_time");
    get(get_workspace_size, "hipconv_plugin_get_workspace_size");
    get(describe, "hipconv_plugin_describe");
    get(launch, "hipconv_plugin_launch");
    if(missing)
        return false;
    config_version = get_config_version();
    return true;
}

void HipConvPlugin::Check(hipconv_plugin_status_t status) const
{
    if(status == HIPCONV_PLUGIN_SUCCESS)
        return;
    MIOPEN_THROW(status == HIPCONV_PLUGIN_INVALID_ARGUMENT ? miopenStatusBadParm
                                                           : miopenStatusInternalError,
                 path + ": " + last_error());
}

std::string_view HipConvPlugin::ConfigVersion() const { return config_version; }

std::optional<hipconv::ArchHandle> HipConvPlugin::ResolveArch(const std::string& name) const
{
    hipconv::ArchHandle arch = nullptr;
    Check(resolve_arch(name.c_str(), &arch));
    if(arch == nullptr)
        return std::nullopt;
    return arch;
}

bool HipConvPlugin::HasDeviceCode(int hip_device) const
{
    bool out = false;
    Check(has_device_code(hip_device, &out));
    return out;
}

hipconv::ConvParams HipConvPlugin::Unfolded(const hipconv::ConvParams& par) const
{
    hipconv::ConvParams out{};
    Check(unfold(&par, &out));
    return out;
}

std::vector<hipconv::ConvKernelHandle> HipConvPlugin::GetValidConfigs(
    const hipconv::Device& device, const hipconv::ConvParams& par, std::size_t max_ranked) const
{
    // Each call ranks every config, so guess a capacity instead of asking for the count first.
    std::vector<hipconv::ConvKernelHandle> kernels(std::min<std::size_t>(max_ranked, 256));
    const auto fill = [&] {
        std::size_t count = 0;
        Check(get_valid_configs(
            &device, &par, nullptr, max_ranked, kernels.data(), kernels.size(), &count));
        return count;
    };
    std::size_t count = fill();
    if(count > kernels.size())
    {
        kernels.resize(count);
        count = fill();
    }
    kernels.resize(std::min(count, kernels.size()));
    return kernels;
}

hipconv::ConvKernelHandle HipConvPlugin::FindConfig(const hipconv::Device& device,
                                                    const hipconv::ConvParams& par) const
{
    hipconv::ConvKernelHandle kernel = nullptr;
    Check(find_config(&device, &par, &kernel));
    return kernel;
}

hipconv::ConvKernelHandle HipConvPlugin::FindKernel(hipconv::ArchHandle arch,
                                                    const std::string& description) const
{
    hipconv::ConvKernelHandle kernel = nullptr;
    Check(find_kernel(arch, description.c_str(), &kernel));
    return kernel;
}

bool HipConvPlugin::IsApplicable(hipconv::ConvKernelHandle kernel,
                                 const hipconv::Device& device,
                                 const hipconv::ConvParams& par) const
{
    bool out = false;
    Check(is_applicable(kernel, &device, &par, &out));
    return out;
}

bool HipConvPlugin::IsDeterministic(hipconv::ConvKernelHandle kernel,
                                    const hipconv::Device& device,
                                    const hipconv::ConvParams& par) const
{
    bool out = false;
    Check(is_deterministic(kernel, &device, &par, &out));
    return out;
}

float HipConvPlugin::GetPredictedTime(hipconv::ConvKernelHandle kernel,
                                      const hipconv::Device& device,
                                      const hipconv::ConvParams& par) const
{
    float out = hipconv::PREDICTED_TIME_UNAVAILABLE;
    Check(predicted_time(kernel, &device, &par, &out));
    return out;
}

std::size_t HipConvPlugin::GetWorkspaceSize(hipconv::ConvKernelHandle kernel,
                                            const hipconv::Device& device,
                                            const hipconv::ConvParams& par) const
{
    std::size_t out = 0;
    Check(get_workspace_size(kernel, &device, &par, &out));
    return out;
}

std::string HipConvPlugin::Describe(hipconv::ConvKernelHandle kernel,
                                    hipconv_plugin_description_t what) const
{
    std::size_t length = 0;
    Check(describe(kernel, what, nullptr, 0, &length));
    std::string text(length + 1, '\0');
    Check(describe(kernel, what, text.data(), text.size(), &length));
    text.resize(length);
    return text;
}

std::string HipConvPlugin::Name(hipconv::ConvKernelHandle kernel) const
{
    return Describe(kernel, HIPCONV_PLUGIN_NAME);
}

std::string HipConvPlugin::DescribeConfig(hipconv::ConvKernelHandle kernel) const
{
    return Describe(kernel, HIPCONV_PLUGIN_CONFIG);
}

std::string HipConvPlugin::DescribeKernel(hipconv::ConvKernelHandle kernel) const
{
    return Describe(kernel, HIPCONV_PLUGIN_KERNEL);
}

hipError_t HipConvPlugin::Launch(hipconv::ConvKernelHandle kernel,
                                 const hipconv::Device& device,
                                 const hipconv::ConvParams& par,
                                 const void* in,
                                 const void* wei,
                                 void* out,
                                 void* workspace,
                                 hipStream_t stream) const
{
    hipError_t status = hipSuccess;
    Check(launch(kernel, &device, &par, in, wei, out, workspace, stream, &status));
    return status;
}

std::string HipConvPlugin::LastError() const { return last_error(); }

} // namespace conv
} // namespace solver
} // namespace miopen
