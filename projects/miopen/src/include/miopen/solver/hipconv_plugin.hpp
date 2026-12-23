// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipconv/hipconv.hpp>
#include <hipconv/plugin_api.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace miopen {
namespace solver {
namespace conv {

/// hipconv's API, called through the plugin library MIOpenCKHipConv_<gfx> of one GPU.
///
/// The plugin holds hipconv's kernels for that GPU alone and exports the C-linkage functions of
/// hipconv/plugin_api.hpp. Each method mirrors the corresponding hipconv function and throws
/// a MIOpen exception when the plugin reports an error. A kernel handle or ArchHandle is valid
/// only with the plugin that returned it.
class HipConvPlugin
{
public:
    /// The plugin for the device `device_name`, loaded on first use, or nullptr when it is
    /// missing or was built from other hipconv headers. Thread-safe.
    static const HipConvPlugin* Get(const std::string& device_name);

    std::string_view ConfigVersion() const;
    std::optional<hipconv::ArchHandle> ResolveArch(const std::string& name) const;
    /// Whether the plugin holds device code that HIP device `hip_device` can load.
    bool HasDeviceCode(int hip_device) const;
    hipconv::ConvParams Unfolded(const hipconv::ConvParams& par) const;
    std::vector<hipconv::ConvKernelHandle> GetValidConfigs(const hipconv::Device& device,
                                                           const hipconv::ConvParams& par,
                                                           std::size_t max_ranked) const;
    /// nullptr when no kernel supports `par`.
    hipconv::ConvKernelHandle FindConfig(const hipconv::Device& device,
                                         const hipconv::ConvParams& par) const;
    /// nullptr when `arch` has no kernel of that description.
    hipconv::ConvKernelHandle FindKernel(hipconv::ArchHandle arch,
                                         const std::string& description) const;
    bool IsApplicable(hipconv::ConvKernelHandle kernel,
                      const hipconv::Device& device,
                      const hipconv::ConvParams& par) const;
    bool IsDeterministic(hipconv::ConvKernelHandle kernel,
                         const hipconv::Device& device,
                         const hipconv::ConvParams& par) const;
    float GetPredictedTime(hipconv::ConvKernelHandle kernel,
                           const hipconv::Device& device,
                           const hipconv::ConvParams& par) const;
    std::size_t GetWorkspaceSize(hipconv::ConvKernelHandle kernel,
                                 const hipconv::Device& device,
                                 const hipconv::ConvParams& par) const;
    std::string Name(hipconv::ConvKernelHandle kernel) const;
    std::string DescribeConfig(hipconv::ConvKernelHandle kernel) const;
    std::string DescribeKernel(hipconv::ConvKernelHandle kernel) const;
    hipError_t Launch(hipconv::ConvKernelHandle kernel,
                      const hipconv::Device& device,
                      const hipconv::ConvParams& par,
                      const void* in,
                      const void* wei,
                      void* out,
                      void* workspace,
                      hipStream_t stream) const;
    /// hipconv's message for the calling thread's last failed call, such as a Launch that
    /// returned a HIP error.
    std::string LastError() const;

private:
    HipConvPlugin() = default;
    bool Load(const std::string& gpu);
    void Check(hipconv_plugin_status_t status) const;
    std::string Describe(hipconv::ConvKernelHandle kernel, hipconv_plugin_description_t what) const;

    std::string path;
    std::string config_version;
    decltype(&hipconv_plugin_last_error) last_error                 = nullptr;
    decltype(&hipconv_plugin_resolve_arch) resolve_arch             = nullptr;
    decltype(&hipconv_plugin_has_device_code) has_device_code       = nullptr;
    decltype(&hipconv_plugin_unfold) unfold                         = nullptr;
    decltype(&hipconv_plugin_get_valid_configs) get_valid_configs   = nullptr;
    decltype(&hipconv_plugin_find_config) find_config               = nullptr;
    decltype(&hipconv_plugin_find_kernel) find_kernel               = nullptr;
    decltype(&hipconv_plugin_is_applicable) is_applicable           = nullptr;
    decltype(&hipconv_plugin_is_deterministic) is_deterministic     = nullptr;
    decltype(&hipconv_plugin_get_predicted_time) predicted_time     = nullptr;
    decltype(&hipconv_plugin_get_workspace_size) get_workspace_size = nullptr;
    decltype(&hipconv_plugin_describe) describe                     = nullptr;
    decltype(&hipconv_plugin_launch) launch                         = nullptr;
};

} // namespace conv
} // namespace solver
} // namespace miopen
