// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests of origamiHasHardwareModel, which the rocRoller heuristic checks before
// it ranks kernels through origami. The relative include avoids shadowing the clients'
// headers with the library's internal ones.

#include "../../../library/src/amd_detail/rocblaslt/src/rocroller/include/analytical_utils.hpp"

#include <gtest/gtest.h>

#include <string>

namespace
{
    using Arch = origami::hardware_t::architecture_t;

    // Devices report feature qualifiers after the architecture name.
    TEST(HostUnitOrigamiHardwareModel, smoke_EveryOrigamiArchitectureIsModeled)
    {
        for(int a = 0; a < static_cast<int>(Arch::Count); ++a)
        {
            const std::string name{origami::hardware_t::arch_enum_to_name(static_cast<Arch>(a))};
            SCOPED_TRACE(name);
            EXPECT_TRUE(origamiHasHardwareModel(name));
            EXPECT_TRUE(origamiHasHardwareModel(name + ":sramecc+:xnack-"));
        }
    }

    // rocRoller builds kernels for gfx908, gfx1012 and gfx1030, which origami has no
    // constants for. A heuristic query on gfx1103 must likewise report no rocRoller kernels.
    TEST(HostUnitOrigamiHardwareModel, smoke_OtherArchitecturesAreNotModeled)
    {
        for(const char* name :
            {"gfx908", "gfx908:sramecc+:xnack-", "gfx1012", "gfx1030", "gfx1103", "", ":xnack-"})
        {
            SCOPED_TRACE(name);
            EXPECT_FALSE(origamiHasHardwareModel(name));
        }
    }
}
