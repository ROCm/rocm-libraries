// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/JitkcEnginePacks.hpp"

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

namespace hip_kernel_provider::kernel_ingestor_engine
{

const std::vector<JitkcEnginePack>& jitkcEnginePacks()
{
    // Function-local static: built on first use from the generated list, so the order is the
    // packs' sorted labels whatever the link order.
    static const std::vector<JitkcEnginePack> s_packs = [] {
        std::vector<JitkcEnginePack> packs;
#define HKP_JITKC_ENGINE_PACK(pack, label) packs.push_back(jitkcEnginePack##pack());
#include "JitkcEnginePacks.inc"
#undef HKP_JITKC_ENGINE_PACK
        return packs;
    }();
    return s_packs;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
