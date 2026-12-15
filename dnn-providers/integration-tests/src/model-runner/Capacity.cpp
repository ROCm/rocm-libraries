// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Capacity.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>

namespace hipdnn_integration_tests::model_runner
{

namespace
{

constexpr std::uint64_t SCRATCH_BYTES_PER_ELEMENT = 4;
constexpr std::uint32_t SCRATCH_ELEMENT_BYTES = 2;
const char* const CGROUP_MOUNT = "/sys/fs/cgroup";

std::optional<std::uint64_t> memAvailableBytes()
{
    std::ifstream file("/proc/meminfo");
    std::string key;
    while(file >> key)
    {
        std::uint64_t kibibytes = 0;
        if(key == "MemAvailable:" && file >> kibibytes)
        {
            return kibibytes * 1024;
        }
        file.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return std::nullopt;
}

std::optional<std::uint64_t> parseBytes(const std::string& text)
{
    std::string digits = text;
    while(!digits.empty() && std::isspace(static_cast<unsigned char>(digits.back())) != 0)
    {
        digits.pop_back();
    }
    if(digits.empty() || !std::all_of(digits.begin(), digits.end(), [](char c) {
           return std::isdigit(static_cast<unsigned char>(c)) != 0;
       }))
    {
        return std::nullopt;
    }
    std::uint64_t value = 0;
    std::istringstream(digits) >> value;
    return value;
}

std::string readFile(const std::string& path)
{
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void addProblem(std::string& message, const std::string& part)
{
    message += message.empty() ? "does not fit: " : "; ";
    message += part;
}

} // namespace

Footprint footprint(const std::vector<TensorBytes>& tensors,
                    bool oracleOnDevice,
                    std::uint64_t hostMaskBytes,
                    std::uint64_t deviceMaskBytes)
{
    std::uint64_t inputBytes = 0;
    std::uint64_t engineOutputBytes = 0;
    std::vector<TensorBytes> deviceFilled;
    for(const TensorBytes& tensor : tensors)
    {
        const std::uint64_t bytes = tensor.elements * tensor.elementBytes;
        if(!tensor.isInput)
        {
            engineOutputBytes += bytes;
            continue;
        }
        inputBytes += bytes;
        if(tensor.deviceFilled)
        {
            deviceFilled.push_back(tensor);
        }
    }
    const std::uint64_t oracleOutputBytes = engineOutputBytes;

    std::sort(deviceFilled.begin(),
              deviceFilled.end(),
              [](const TensorBytes& a, const TensorBytes& b) { return a.uid < b.uid; });
    std::uint64_t allocated = 0;
    std::uint64_t fillPeak = 0;
    for(const TensorBytes& tensor : deviceFilled)
    {
        allocated += tensor.elements * tensor.elementBytes;
        const std::uint64_t scratch = tensor.elementBytes == SCRATCH_ELEMENT_BYTES
                                          ? SCRATCH_BYTES_PER_ELEMENT * tensor.elements
                                          : 0;
        fillPeak = std::max(fillPeak, allocated + scratch);
    }

    Footprint result;
    result.hostBytes = inputBytes + engineOutputBytes + oracleOutputBytes + hostMaskBytes;
    const std::uint64_t executionBytes = inputBytes + engineOutputBytes
                                         + (oracleOnDevice ? oracleOutputBytes : 0)
                                         + deviceMaskBytes;
    result.deviceBytes = std::max(fillPeak, executionBytes);
    return result;
}

std::string capacityProblem(const Footprint& needed,
                            std::optional<std::uint64_t> availableHost,
                            std::optional<std::uint64_t> availableDevice,
                            std::uint64_t maxLaunchThreads,
                            std::uint64_t largestOutputElements,
                            std::int64_t largestOutputUid)
{
    std::string message;
    if(availableHost.has_value() && needed.hostBytes > *availableHost)
    {
        addProblem(message,
                   "host memory needs " + std::to_string(needed.hostBytes) + " bytes, "
                       + std::to_string(*availableHost) + " available");
    }
    if(availableDevice.has_value() && needed.deviceBytes > *availableDevice)
    {
        addProblem(message,
                   "device memory needs " + std::to_string(needed.deviceBytes) + " bytes, "
                       + std::to_string(*availableDevice) + " available");
    }
    if(largestOutputElements > maxLaunchThreads)
    {
        addProblem(message,
                   "output tensor " + std::to_string(largestOutputUid) + " has "
                       + std::to_string(largestOutputElements)
                       + " elements, above the GPU reference's launch limit of "
                       + std::to_string(maxLaunchThreads));
    }
    return message;
}

std::vector<std::string> cgroupLevels(const std::string& procSelfCgroup)
{
    std::string path;
    std::istringstream lines(procSelfCgroup);
    for(std::string line; std::getline(lines, line);)
    {
        if(line.rfind("0::", 0) == 0)
        {
            path = line.substr(3);
        }
    }
    std::vector<std::string> levels;
    while(!path.empty() && path != "/")
    {
        levels.push_back(path);
        path.erase(path.rfind('/'));
    }
    levels.emplace_back();
    return levels;
}

std::optional<std::uint64_t> cgroupHeadroom(const std::vector<CgroupFiles>& levels)
{
    std::optional<std::uint64_t> least;
    for(const CgroupFiles& level : levels)
    {
        const std::optional<std::uint64_t> limit = parseBytes(level.memoryMax);
        const std::optional<std::uint64_t> used = parseBytes(level.memoryCurrent);
        if(!limit.has_value() || !used.has_value())
        {
            continue;
        }
        const std::uint64_t room = *limit > *used ? *limit - *used : 0;
        least = least.has_value() ? std::min(*least, room) : room;
    }
    return least;
}

std::optional<std::uint64_t> availableHostBytes()
{
    std::vector<CgroupFiles> files;
    for(const std::string& level : cgroupLevels(readFile("/proc/self/cgroup")))
    {
        const std::string directory = std::string(CGROUP_MOUNT) + level;
        files.push_back(
            {readFile(directory + "/memory.max"), readFile(directory + "/memory.current")});
    }
    const std::optional<std::uint64_t> meminfo = memAvailableBytes();
    const std::optional<std::uint64_t> cgroup = cgroupHeadroom(files);
    if(meminfo.has_value() && cgroup.has_value())
    {
        return std::min(*meminfo, *cgroup);
    }
    return meminfo.has_value() ? meminfo : cgroup;
}

} // namespace hipdnn_integration_tests::model_runner
