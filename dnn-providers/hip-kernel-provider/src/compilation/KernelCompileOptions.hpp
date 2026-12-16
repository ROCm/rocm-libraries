// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "core/Utils.hpp"

namespace hip_kernel_provider::compilation
{

class KernelCompileOptions
{
public:
    KernelCompileOptions(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* inputTensorAttrs,
        const hipDeviceProp_t& deviceProps)
        : KernelCompileOptions(inputTensorAttrs, std::string(deviceProps.gcnArchName))
    {
    }

    /// Overload for callers that hold an arch name rather than a hipDeviceProp_t.
    /// `gcnArchName` is the only field this class reads, and the kernel ingestor's
    /// device facts are a plain struct rather than HIP's (ingestor/DeviceProperties.hpp).
    ///
    /// @param archName Raw gcnArchName, suffix intact, as `--offload-arch` wants.
    KernelCompileOptions(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* inputTensorAttrs,
        const std::string& archName)
    {
        // Kernels use C++17 features (if constexpr, scoped-enum brace-init).
        _baseCompileOptions.emplace_back("-std=c++17");

        // Add device arch to compile options
        _baseCompileOptions.emplace_back("--offload-arch=" + archName);

        // Add data type and layout options
        addDataTypeAndLayoutOptions(inputTensorAttrs);
        addArchName(archName);
    }

    /// Overload for callers with no input tensor to derive dtype and layout from.
    ///
    /// The tensor overloads probe the layout, which classifies stride order against NCHW/
    /// NHWC or NCDHW/NDHWC and throws on any other rank (`core::utils::isChannelLastLayout`).
    /// That is right for the convolutional packs and wrong for a pack whose operands are
    /// rank-2 rows -- there is no channel axis to be last.
    ///
    /// Only meaningful for a pack whose kernels are pre-built: `buildIngestorKernelCode`
    /// ignores these options entirely on the KPACK path, since a kpack blob's build defines
    /// were baked at pack time. A pack that compiles from source wants a tensor overload,
    /// because the HIP_PLUGIN_USE_* defines omitted here are what select its element type.
    ///
    /// @param archName Raw gcnArchName, suffix intact, as `--offload-arch` wants.
    explicit KernelCompileOptions(const std::string& archName)
    {
        _baseCompileOptions.emplace_back("-std=c++17");
        _baseCompileOptions.emplace_back("--offload-arch=" + archName);
        addArchName(archName);
    }

    ~KernelCompileOptions() = default;

    KernelCompileOptions(const KernelCompileOptions&) = delete;
    KernelCompileOptions& operator=(const KernelCompileOptions&) = delete;
    KernelCompileOptions(KernelCompileOptions&&) = default;
    KernelCompileOptions& operator=(KernelCompileOptions&&) = default;

    /// The base options in the order they were added, then one `-D<name>=<value>` per define,
    /// sorted by name. The order is a function of the define set alone -- not of insertion,
    /// removal or the map's hashing -- so the same defines always give the same option vector,
    /// and with it the same code-object cache key, on every platform.
    operator std::vector<std::string>() const
    {
        std::vector<const std::pair<const std::string, std::string>*> defines;
        defines.reserve(_mutableCompileOptionsMap.size());
        for(const auto& define : _mutableCompileOptionsMap)
        {
            defines.push_back(&define);
        }
        std::sort(defines.begin(), defines.end(), [](const auto* lhs, const auto* rhs) {
            return lhs->first < rhs->first;
        });

        std::vector<std::string> compileOptions = _baseCompileOptions;
        compileOptions.reserve(compileOptions.size() + defines.size());
        for(const auto* define : defines)
        {
            std::string option = "-D";
            option += define->first;
            option += '=';
            option += define->second;
            compileOptions.emplace_back(std::move(option));
        }
        return compileOptions;
    }

    template <typename T,
              typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
    void add(const std::string& name, T value)
    {
        _mutableCompileOptionsMap[name] = std::to_string(value);
    }

    void add(const std::string& name, const std::string& value)
    {
        _mutableCompileOptionsMap[name] = value;
    }

    void add(const std::string& name, bool value)
    {
        _mutableCompileOptionsMap[name] = value ? "1" : "0";
    }

    template <typename T,
              typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
    void update(const std::string& name, T value)
    {
        updateIfExists(name, std::to_string(value));
    }

    void update(const std::string& name, const std::string& value)
    {
        updateIfExists(name, value);
    }

    void update(const std::string& name, bool value)
    {
        updateIfExists(name, value ? "1" : "0");
    }

    void remove(const std::string& name)
    {
        _mutableCompileOptionsMap.erase(name);
    }

private:
    void addDataTypeAndLayoutOptions(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensorAttrs)
    {
        const auto inputDataType = tensorAttrs->data_type();
        const auto isLayoutChannelLast = core::utils::isChannelLastLayout(tensorAttrs);

        add("HIP_PLUGIN_USE_FP32",
            inputDataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT);
        add("HIP_PLUGIN_USE_FP16",
            inputDataType == hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);
        add("HIP_PLUGIN_USE_BFP16",
            inputDataType == hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16);
        add("HIP_PLUGIN_USE_RNE_BFLOAT16", true);
        add("HIP_PLUGIN_USE_FPMIX", false);
        add("HIP_PLUGIN_USE_BFPMIX", false);
        add("HIP_PLUGIN_USE_FPUPCAST", false);
        add("HIP_PLUGIN_USE_BFPUPCAST", false);
        add("HIP_PLUGIN_LAYOUT_CHANNEL_LAST", isLayoutChannelLast);
        // Decision: the DPP/row_bcast inline-asm path stays disabled. Kernel gating uses a per-arch
        // denylist (batchnorm/Configuration.hpp) and the GFX*X flags below do not cover gfx117x or
        // gfx125x, so enabling this would compile row_bcast asm on unsupported targets. Before
        // enabling, gate on __GFX9__ as MIOpen does (MIOpen #12889, #13321, #7587).
        add("HIP_PLUGIN_USE_AMDGCN", 0);
    }

    void addArchName(const std::string& archName)
    {
        const bool isGfx103X = (archName.find("gfx103") == 0);
        add("HIP_PLUGIN_GFX103X", isGfx103X);

        const bool isGfx110X = (archName.find("gfx110") == 0);
        add("HIP_PLUGIN_GFX110X", isGfx110X);

        const bool isGfx120X = (archName.find("gfx120") == 0);
        add("HIP_PLUGIN_GFX120X", isGfx120X);

        const bool isGfx115X = (archName.find("gfx115") == 0);
        add("HIP_PLUGIN_GFX115X", isGfx115X);
    }

    void updateIfExists(const std::string& name, std::string value)
    {
        const auto it = _mutableCompileOptionsMap.find(name);
        if(it != _mutableCompileOptionsMap.end())
        {
            it->second = std::move(value);
        }
    }

protected:
    std::vector<std::string> _baseCompileOptions;
    std::unordered_map<std::string, std::string> _mutableCompileOptionsMap;
};

} // namespace hip_kernel_provider::compilation
