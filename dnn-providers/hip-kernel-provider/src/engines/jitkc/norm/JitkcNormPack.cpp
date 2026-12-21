// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/adapter/JitkcEnginePacks.hpp"
#include "engines/jitkc/adapter/JitkcFamilyPack.hpp"
#include "engines/jitkc/norm/JitkcNormEngines.hpp"

/**
 * @file JitkcNormPack.cpp
 * @brief The norm family's one pack, Norm (hkp_engine.cmake beside this file): every norm
 *        engine's description folded by jitkcFamilyPack(), in the order listed below
 *        (docs/jitkc-engines.md, "Shared family code").
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

// Every engine of the family. A new norm engine declares its description in
// JitkcNormEngines.hpp, lists it here and adds its source to the family's hkp_jitkc_pack().
JitkcEnginePack jitkcEnginePackNorm()
{
    return jitkcFamilyPack<&jitkcRmsNormEngine>(HKP_JITKC_PACK_LABEL);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
