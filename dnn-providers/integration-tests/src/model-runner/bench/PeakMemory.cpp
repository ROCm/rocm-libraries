// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/bench/PeakMemory.hpp"

#include <fstream>
#include <sstream>
#include <string>

namespace hipdnn_integration_tests::model_runner::bench
{

std::uint64_t peakResidentKb()
{
#if defined(__linux__)
    std::ifstream status("/proc/self/status");
    std::string line;
    while(std::getline(status, line))
    {
        if(line.rfind("VmHWM:", 0) == 0)
        {
            std::istringstream fields(line.substr(6));
            std::uint64_t kb = 0;
            fields >> kb;
            return kb;
        }
    }
#endif
    return 0;
}

} // namespace hipdnn_integration_tests::model_runner::bench
