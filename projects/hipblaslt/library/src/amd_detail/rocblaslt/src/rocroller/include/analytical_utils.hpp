// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/*********************************************************
 * Helper for describing a kernel's operands to Origami. *
 *********************************************************/

#pragma once

#include <hipblaslt/hipblaslt.h>

#include "origami/hardware.hpp"
#include "origami/types.hpp"

#include <string_view>

/**
 * @brief Whether origami has hardware constants for a device architecture.
 *
 * origami::hardware_t::get_hardware_for_device throws for any other architecture,
 * such as gfx908 or gfx1103.
 *
 * @param gcnArchName The device's gcnArchName, with or without feature qualifiers
 *                    (for example "gfx90a:sramecc+:xnack-").
 */
inline bool origamiHasHardwareModel(std::string_view gcnArchName)
{
    return origami::hardware_t::arch_name_to_enum(gcnArchName.substr(0, gcnArchName.find(':')))
           != origami::hardware_t::architecture_t::Count;
}

/**
 * @brief Convert hipDataType to analytical::DataType
 */
inline origami::data_type_t hipDataType_to_analytical_type(hipDataType type)
{
    switch(type)
    {
    case HIP_R_16F:
        return origami::data_type_t::Half;
    case HIP_R_32F:
        return origami::data_type_t::Float;
    case HIP_R_16BF:
        return origami::data_type_t::BFloat16;
    case HIP_R_8F_E4M3:
        return origami::data_type_t::Float8;
    case HIP_R_8F_E5M2:
        return origami::data_type_t::BFloat8;
    case HIP_R_6F_E2M3:
        return origami::data_type_t::Float6;
    case HIP_R_6F_E3M2:
        return origami::data_type_t::BFloat6;
    case HIP_R_4F_E2M1:
        return origami::data_type_t::Float4;
    default:
        return origami::data_type_t::None;
    }
}
