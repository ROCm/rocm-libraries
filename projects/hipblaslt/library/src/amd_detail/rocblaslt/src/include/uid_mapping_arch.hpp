// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// A process loads one TensileLite library, for the architecture of the first
// device it initializes, and that library's SolutionUID map names only that
// architecture's solutions. These functions tell from the map's file name
// whether it can serve a device.

#include <string>

namespace rocblaslt
{
    /**
     * The architecture a lazy library's UID map is for, read from its file name
     * TensileLiteLibrary_lazy_<arch>_UidMapping.dat (optionally with ".zlib").
     *
     * @param uidMappingPath The map's path.
     * @return The architecture, or empty when the name has another form.
     * @throws Nothing beyond allocation failure.
     */
    inline std::string uidMappingArch(const std::string& uidMappingPath)
    {
        static const std::string prefix = "TensileLiteLibrary_lazy_";
        static const std::string suffix = "_UidMapping.dat";

        std::string name = uidMappingPath.substr(uidMappingPath.find_last_of("/\\") + 1);
        static const std::string zlib = ".zlib";
        if(name.size() > zlib.size()
           && name.compare(name.size() - zlib.size(), zlib.size(), zlib) == 0)
            name.resize(name.size() - zlib.size());
        if(name.size() <= prefix.size() + suffix.size()
           || name.compare(0, prefix.size(), prefix) != 0
           || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
            return {};
        return name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
    }

    /**
     * Whether a UID map can resolve UIDs for a device. A map whose file name
     * does not give its architecture is assumed to serve the device.
     *
     * @param uidMappingPath The map's path.
     * @param deviceArch     The device's architecture, as
     *                       rocblaslt_internal_get_arch_name returns it.
     * @return False only when the map names another architecture.
     * @throws Nothing beyond allocation failure.
     */
    inline bool uidMappingServesArch(const std::string& uidMappingPath,
                                     const std::string& deviceArch)
    {
        const std::string mapArch = uidMappingArch(uidMappingPath);
        return mapArch.empty() || mapArch == deviceArch;
    }
}
