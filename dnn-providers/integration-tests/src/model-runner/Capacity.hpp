// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace hipdnn_integration_tests::model_runner
{

// One tensor of a case: the bytes its allocation spans.
struct TensorBytes
{
    std::int64_t uid = 0;
    // Elements the allocation spans.
    std::uint64_t elements = 0;
    std::uint32_t elementBytes = 0;
    // An input (otherwise an output).
    bool isInput = false;
    // The input is generated on the device, so its fill needs the device buffer first.
    bool deviceFilled = false;
};

// The most bytes a case holds at once on each side.
struct Footprint
{
    std::uint64_t hostBytes = 0;
    std::uint64_t deviceBytes = 0;
};

// Host: every input, the engine outputs and the oracle outputs. Device: every input, the engine
// outputs and, when the oracle runs on the device, the oracle outputs; during the fill, the
// device-filled inputs in ascending uid order, each with the float scratch (4 bytes per
// element) of a half or bfloat16 tensor that lives until the next fill starts. `hostMaskBytes` and
// `deviceMaskBytes` are the temporary keep mask that a reference draws for a seeded dropout case on
// that side (0 for a side that draws none); each is held on top of the buffers above. Engine
// workspace is not counted.
Footprint footprint(const std::vector<TensorBytes>& tensors,
                    bool oracleOnDevice,
                    std::uint64_t hostMaskBytes = 0,
                    std::uint64_t deviceMaskBytes = 0);

// An empty string when the case fits. Otherwise one message naming each side that is short, with
// the bytes needed and the bytes available, and the output (by uid) that is above the launch
// limit of the GPU reference. A side whose available bytes are unknown is not checked.
// `largestOutputElements` is 0 when the GPU reference does not run.
std::string capacityProblem(const Footprint& needed,
                            std::optional<std::uint64_t> availableHost,
                            std::optional<std::uint64_t> availableDevice,
                            std::uint64_t maxLaunchThreads,
                            std::uint64_t largestOutputElements,
                            std::int64_t largestOutputUid);

// The memory.max and memory.current texts of one control group directory; empty when the file
// does not exist.
struct CgroupFiles
{
    std::string memoryMax;
    std::string memoryCurrent;
};

// The text of /proc/self/cgroup to the directories, relative to the cgroup mount, that limit
// the process: its own group first, then each ancestor, ending with the mount itself ("").
std::vector<std::string> cgroupLevels(const std::string& procSelfCgroup);

// The least room left under the numeric memory.max of the levels. A memory.max of "max", a
// missing file or a text that is not a number gives no limit at that level. Empty when no level
// has a limit.
std::optional<std::uint64_t> cgroupHeadroom(const std::vector<CgroupFiles>& levels);

// Free host bytes: the smaller of MemAvailable in /proc/meminfo and the room left under the
// limits of the process's control group v2 and its ancestors. Empty when neither is known.
std::optional<std::uint64_t> availableHostBytes();

} // namespace hipdnn_integration_tests::model_runner
