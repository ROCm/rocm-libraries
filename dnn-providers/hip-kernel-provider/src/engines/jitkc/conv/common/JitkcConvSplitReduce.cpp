// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/conv/common/JitkcConvSplitReduce.hpp"

#include <array>
#include <limits>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

constexpr size_t REDUCE_RANK = 6;
constexpr std::array<const char*, REDUCE_RANK> EXTENT_NAMES{"e0", "e1", "e2", "e3", "e4", "e5"};
constexpr std::array<const char*, REDUCE_RANK> STRIDE_NAMES{
    "y_s0", "y_s1", "y_s2", "y_s3", "y_s4", "y_s5"};

int64_t* intNamed(std::vector<std::pair<std::string, int64_t>>& ints, const char* name)
{
    for(auto& [key, value] : ints)
    {
        if(key == name)
        {
            return &value;
        }
    }
    return nullptr;
}

} // namespace

int64_t splitReduceRunWidth(int64_t elements)
{
    if(elements < 4 || elements % 4 != 0)
    {
        return 0;
    }
    int64_t width = 4;
    while(width < SPLIT_REDUCE_ROW && elements % (width * 2) == 0)
    {
        width *= 2;
    }
    return elements / width <= std::numeric_limits<int32_t>::max() ? width : 0;
}

bool splitReduceFullLaneRows(ConvLaunch& reduce, bool fusedEpilogue)
{
    if(fusedEpilogue)
    {
        return false;
    }
    // Groups G > 1 run 256 / G lanes a row: the rule is the groups-1 walk's (the descriptor's
    // default when the knob is absent).
    const auto groups = reduce.knobs.find("groups");
    if(groups != reduce.knobs.end()
       && (!std::holds_alternative<int64_t>(groups->second)
           || std::get<int64_t>(groups->second) != 1))
    {
        return false;
    }
    std::array<int64_t*, REDUCE_RANK> extents{};
    std::array<int64_t*, REDUCE_RANK> strides{};
    for(size_t axis = 0; axis < REDUCE_RANK; ++axis)
    {
        extents[axis] = intNamed(reduce.ints, EXTENT_NAMES[axis]);
        strides[axis] = intNamed(reduce.ints, STRIDE_NAMES[axis]);
        if(extents[axis] == nullptr || strides[axis] == nullptr)
        {
            return false;
        }
    }
    // y indexed like the partials: e5 innermost, each axis the product of the inner ones apart.
    int64_t elements = 1;
    for(size_t axis = REDUCE_RANK; axis-- > 0;)
    {
        const int64_t extent = *extents[axis];
        if(extent != 1 && *strides[axis] != elements)
        {
            return false;
        }
        elements *= extent;
    }
    const int64_t width = splitReduceRunWidth(elements);
    if(width == 0)
    {
        return false;
    }
    for(size_t axis = 0; axis < 4; ++axis)
    {
        *extents[axis] = 1;
        *strides[axis] = 0;
    }
    *extents[4] = elements / width;
    *extents[5] = width;
    *strides[4] = width;
    *strides[5] = 1;
    return true;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
