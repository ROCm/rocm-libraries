/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2021 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <miopen/activ/problem_description.hpp>
#include <miopen/names.hpp>

#include <sstream>
#include <utility>
#include <vector>

namespace miopen {

namespace activ {

namespace {

// The lengths and strides of the dimensions longer than 1. The stride of a unit dimension
// never contributes to an offset, so it can take any value, even in a packed tensor.
std::vector<std::pair<std::size_t, std::size_t>> NonUnitDims(const TensorDescriptor& desc)
{
    const auto& lens    = desc.GetLengths();
    const auto& strides = desc.GetStrides();

    std::vector<std::pair<std::size_t, std::size_t>> dims;
    for(std::size_t i = 0; i < lens.size(); ++i)
    {
        if(lens[i] != 1)
            dims.emplace_back(lens[i], strides[i]);
    }
    return dims;
}

void AppendTensor(std::ostringstream& ss, const char* name, const TensorDescriptor& desc)
{
    ss << '-' << name << desc.GetType();
    if(const auto ct = desc.GetCastType())
        ss << 'c' << GetDataTypeName(*ct);
    ss << 'l';
    for(const auto len : desc.GetLengths())
        ss << len << 'x';
    ss << 's';
    for(const auto stride : desc.GetStrides())
        ss << stride << 'x';
}

} // namespace

bool ProblemDescription::IsPackedInOneOrder() const
{
    if(!xDesc.IsPacked() || !yDesc.IsPacked())
        return false;

    // Packed tensors with the same non-unit dimensions map each offset to the same element,
    // whatever their unit dimensions or rank.
    const auto x_dims = NonUnitDims(xDesc);
    if(NonUnitDims(yDesc) != x_dims)
        return false;

    if(direction == Direction::Forward)
        return true;

    return dxDesc.IsPacked() && dyDesc.IsPacked() && NonUnitDims(dxDesc) == x_dims &&
           NonUnitDims(dyDesc) == x_dims;
}

NetworkConfig ProblemDescription::MakeNetworkConfig() const
{
    // The solvers bake the lengths and strides of every tensor into the kernel or its
    // invoker, and choose between themselves from them. Each field is delimited so that
    // two problems share a key only when they describe the same tensors.
    std::ostringstream ss;

    ss << "activ-" << ((direction == Direction::Backward) ? "bwd" : "fwd");
    ss << "-m" << activDesc.GetMode();

    AppendTensor(ss, "x", xDesc);
    AppendTensor(ss, "y", yDesc);
    if(direction == Direction::Backward)
    {
        AppendTensor(ss, "dx", dxDesc);
        AppendTensor(ss, "dy", dyDesc);
    }

    return NetworkConfig{ss.str()};
}

} // namespace activ

} // namespace miopen
