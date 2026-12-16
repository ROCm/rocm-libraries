// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Fp4E2M1.hpp>
#include <hipdnn_data_sdk/types/Fp6E2M3.hpp>
#include <hipdnn_data_sdk/types/Fp6E3M2.hpp>
#include <hipdnn_data_sdk/types/Fp8E4M3.hpp>
#include <hipdnn_data_sdk/types/Fp8E4M3Fnuz.hpp>
#include <hipdnn_data_sdk/types/Fp8E5M2.hpp>
#include <hipdnn_data_sdk/types/Fp8E5M2Fnuz.hpp>
#include <hipdnn_data_sdk/types/Fp8E8M0.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace hipdnn_gpu_ref::detail
{

template <typename T>
struct HipRtcTypeName;

template <>
struct HipRtcTypeName<float>
{
    static constexpr const char* VALUE = "float";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::half>
{
    static constexpr const char* VALUE = "_Float16";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::bfloat16>
{
    static constexpr const char* VALUE = "__bf16";
};

template <>
struct HipRtcTypeName<double>
{
    static constexpr const char* VALUE = "double";
};

template <>
struct HipRtcTypeName<bool>
{
    static constexpr const char* VALUE = "bool";
};

template <>
struct HipRtcTypeName<int8_t>
{
    static constexpr const char* VALUE = "signed char";
};

template <>
struct HipRtcTypeName<uint8_t>
{
    static constexpr const char* VALUE = "unsigned char";
};

template <>
struct HipRtcTypeName<int32_t>
{
    static constexpr const char* VALUE = "int";
};

template <>
struct HipRtcTypeName<int64_t>
{
    static constexpr const char* VALUE = "long long";
};

// fp8 E4M3 (OCP) maps to the device type gpu_ref::GpuRefFp8E4M3 from GpuRefTypes.h. The SDPA
// kernel's `using namespace gpu_ref` brings it into scope.
template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp8_e4m3>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp8E4M3";
};

// fp8 E4M3 FNUZ (gfx942) maps to gpu_ref::GpuRefFp8E4M3Fnuz, as above.
template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp8_e4m3_fnuz>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp8E4M3Fnuz";
};

// fp8 E5M2 (OCP) and E5M2 FNUZ map to gpu_ref::GpuRefFp8E5M2 / GpuRefFp8E5M2Fnuz, as above.
template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp8_e5m2>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp8E5M2";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp8_e5m2_fnuz>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp8E5M2Fnuz";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp4_e2m1>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp4E2M1";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp6_e2m3>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp6E2M3";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp6_e3m2>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp6E3M2";
};

template <>
struct HipRtcTypeName<hipdnn_data_sdk::types::fp8_e8m0>
{
    static constexpr const char* VALUE = "gpu_ref::GpuRefFp8E8M0";
};

/// The HipRTC type name of a graph data type, for the `-D<ROLE>_TYPE=` kernel defines. A plan
/// that reads its tensor types at run time uses this instead of HipRtcTypeName<T>. Throws
/// std::invalid_argument for a type no kernel can name (INT4, UNSET).
inline const char* hipRtcTypeName(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(type)
    {
    case DataType::FLOAT:
        return HipRtcTypeName<float>::VALUE;
    case DataType::HALF:
        return HipRtcTypeName<hipdnn_data_sdk::types::half>::VALUE;
    case DataType::BFLOAT16:
        return HipRtcTypeName<hipdnn_data_sdk::types::bfloat16>::VALUE;
    case DataType::DOUBLE:
        return HipRtcTypeName<double>::VALUE;
    case DataType::BOOLEAN:
        return HipRtcTypeName<bool>::VALUE;
    case DataType::INT8:
        return HipRtcTypeName<int8_t>::VALUE;
    case DataType::UINT8:
        return HipRtcTypeName<uint8_t>::VALUE;
    case DataType::INT32:
        return HipRtcTypeName<int32_t>::VALUE;
    case DataType::INT64:
        return HipRtcTypeName<int64_t>::VALUE;
    case DataType::FP8_E4M3:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp8_e4m3>::VALUE;
    case DataType::FP8_E4M3_FNUZ:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp8_e4m3_fnuz>::VALUE;
    case DataType::FP8_E5M2:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp8_e5m2>::VALUE;
    case DataType::FP8_E5M2_FNUZ:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp8_e5m2_fnuz>::VALUE;
    case DataType::FP4_E2M1:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp4_e2m1>::VALUE;
    case DataType::FP6_E2M3:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp6_e2m3>::VALUE;
    case DataType::FP6_E3M2:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp6_e3m2>::VALUE;
    case DataType::FP8_E8M0:
        return HipRtcTypeName<hipdnn_data_sdk::types::fp8_e8m0>::VALUE;
    default:
        throw std::invalid_argument(std::string("hipRtcTypeName: no HipRTC type for data type ")
                                    + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(type));
    }
}

/// True for the types the HIP fp4/fp6/fp8-E8M0 (MX) headers define; a kernel compiled with any
/// of them needs -DGPU_REF_USE_HIP_MX, which also puts the HIP include directory on the path.
constexpr bool isHipMxType(hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    return type == DataType::FP4_E2M1 || type == DataType::FP6_E2M3 || type == DataType::FP6_E3M2
           || type == DataType::FP8_E8M0;
}

/// "-D<role>=<HipRTC type name>", e.g. typeDefine("X_TYPE", DataType::HALF) is
/// "-DX_TYPE=_Float16". Plans that read tensor types at run time build their defines with this.
inline std::string typeDefine(const char* role, hipdnn_flatbuffers_sdk::data_objects::DataType type)
{
    return std::string("-D") + role + "=" + hipRtcTypeName(type);
}

/// The graph data type of a native C++ type. The define builders take graph data types, so a
/// templated entry point turns its element types into them with this and calls the same builder.
using hipdnn_test_sdk::utilities::nativeTypeToDataType;

} // namespace hipdnn_gpu_ref::detail
