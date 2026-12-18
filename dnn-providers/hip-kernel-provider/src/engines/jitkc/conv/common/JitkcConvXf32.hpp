// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstdlib>
#include <string>
#include <string_view>

/**
 * @file JitkcConvXf32.hpp
 * @brief The opt-in of the native xf32 siblings (jitkc:conv_igemm_{fwd,bwd}_xf32,
 *        jitkc:conv_gemm_{fwd,bwd}_xf32; gfx942 only). The default TF32-class sibling on every GPU
 *        is bf16x3 (`*_tf32`), one algorithm and one result on every family; xf32 runs only where
 *        the caller sets the environment variable. Both keep the tensor_core numerical note.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// Set to anything but empty, "0", "false" or "off" (any case of those two words): the xf32
/// siblings serve; unset, they decline every graph.
inline constexpr const char* XF32_OPT_IN_ENV = "HIP_KERNEL_PROVIDER_JITKC_CONV_XF32";

/// Whether the caller opted in to the native xf32 siblings (XF32_OPT_IN_ENV).
inline bool xf32OptedIn()
{
    const char* value = std::getenv(XF32_OPT_IN_ENV);
    if(value == nullptr || *value == '\0')
    {
        return false;
    }
    const std::string_view text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

/// Empty when the xf32 siblings may serve, else why not (their engines' admits).
inline std::string xf32OptInRefusal()
{
    if(xf32OptedIn())
    {
        return {};
    }
    return std::string("native xf32 is opt-in: set ") + XF32_OPT_IN_ENV
           + "=1 (the default TF32-class sibling is bf16x3, *_tf32)";
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
