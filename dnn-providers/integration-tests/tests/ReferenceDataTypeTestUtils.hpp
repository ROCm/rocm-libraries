// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// Helpers shared by the per-operation data-type tests of the reference executors:
//
//   expectExecutorsFollowRule()  no device: for every combination of the probed types, the CPU and
//                                GPU executors accept the graph exactly when the shared rule does
//                                (and, on the GPU, an executor-specific limit allows it). The rule
//                                reads the node's own compute type, so both executors run with
//                                ReferenceComputePolicy::GRAPH, which does not raise it
//   expectExecutorsAgree()       device: one graph run on both executors from the same random
//                                inputs, every output compared element-wise within a tolerance.
//                                The executors run with ReferenceComputePolicy::GRAPH unless a
//                                test asks otherwise, so a HALF or BFLOAT16 compute type runs in
//                                that type on both sides
//
// A test that needs a device belongs to a suite whose name ends in "Device" (standard tier); the
// rule checks need none and stay in quick. The device agreement suites keep one case per data type
// under a `Standard` instantiation and run the rest under `Comprehensive` (comprehensive tier).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"

namespace hipdnn_integration_tests::test_utils::reference_types
{

namespace data = hipdnn_flatbuffers_sdk::data_objects;

using TypeCombo = std::vector<data::DataType>;

/// Builds a graph of one operation whose tensor roles take the types in `combo`, in the order
/// the test defines.
using ComboGraphBuilder = std::function<flatbuffers::FlatBufferBuilder(const TypeCombo& combo)>;

/// A rule or limit over one combination.
using ComboPredicate = std::function<bool(const TypeCombo& combo)>;

inline std::string describe(const TypeCombo& combo)
{
    std::ostringstream oss;
    oss << "(";
    for(size_t i = 0; i < combo.size(); ++i)
    {
        oss << (i == 0 ? "" : ", ") << combo[i];
    }
    oss << ")";
    return oss.str();
}

/// For every combination of `probedTypes[role]` over all roles, the CPU executor accepts the graph
/// exactly when `rule` does, and the GPU executor exactly when `rule` and `gpuLimit` do. Returns
/// how many combinations the rule accepted, so a test can check the probe reached them. Both
/// executors use the GRAPH policy: the default one raises a HALF or BFLOAT16 compute type to
/// FLOAT before the rule sees it.
inline size_t expectExecutorsFollowRule(const std::vector<std::vector<data::DataType>>& probedTypes,
                                        const ComboGraphBuilder& buildGraph,
                                        const ComboPredicate& rule,
                                        const ComboPredicate& gpuLimit = nullptr,
                                        const ComboPredicate& cpuLimit = nullptr)
{
    CpuReferenceGraphExecutorAdapter cpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);
    gpu_graph_executor::GpuReferenceGraphExecutor gpuExecutor(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH);

    size_t accepted = 0;
    TypeCombo combo(probedTypes.size());
    std::vector<size_t> index(probedTypes.size(), 0);
    while(true)
    {
        for(size_t role = 0; role < probedTypes.size(); ++role)
        {
            combo[role] = probedTypes[role][index[role]];
        }
        const auto graph = buildGraph(combo);
        const bool ruleAccepts = rule(combo);
        accepted += ruleAccepts ? 1 : 0;
        const bool cpuExpected = ruleAccepts && (!cpuLimit || cpuLimit(combo));
        const bool gpuExpected = ruleAccepts && (!gpuLimit || gpuLimit(combo));
        EXPECT_EQ(cpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()), cpuExpected)
            << "CPU " << describe(combo);
        EXPECT_EQ(gpuExecutor.isApplicable(graph.GetBufferPointer(), graph.GetSize()), gpuExpected)
            << "GPU " << describe(combo);

        size_t role = probedTypes.size();
        while(role > 0)
        {
            --role;
            if(++index[role] < probedTypes[role].size())
            {
                break;
            }
            index[role] = 0;
            if(role == 0)
            {
                return accepted;
            }
        }
        if(probedTypes.empty())
        {
            return accepted;
        }
    }
}

/// A sample of the storage and compute types a graph can name that a reference could plausibly
/// be asked about: the float types, an integer type, two fp8 types (OCP and FNUZ), BOOLEAN and
/// UNSET. The rule tests cover every enumerator.
inline const std::vector<data::DataType>& commonProbedTypes()
{
    static const std::vector<data::DataType> s_types = {data::DataType::UNSET,
                                                        data::DataType::FLOAT,
                                                        data::DataType::HALF,
                                                        data::DataType::BFLOAT16,
                                                        data::DataType::DOUBLE,
                                                        data::DataType::INT8,
                                                        data::DataType::FP8_E4M3,
                                                        data::DataType::FP8_E5M2_FNUZ,
                                                        data::DataType::BOOLEAN};
    return s_types;
}

inline size_t elementBytes(data::DataType type)
{
    size_t bytes = 0;
    hipdnn_test_sdk::detail::visitStorageType(type, [&](auto tag) { bytes = sizeof(tag); });
    return bytes;
}

inline size_t subByteBitWidth(data::DataType type)
{
    switch(type)
    {
    case data::DataType::FP4_E2M1:
        return 4;
    case data::DataType::FP6_E2M3:
    case data::DataType::FP6_E3M2:
        return 6;
    default:
        return 0;
    }
}

inline std::vector<uint8_t> packSubByteBytes(data::DataType type,
                                             const std::vector<uint8_t>& unpacked)
{
    const size_t bits = subByteBitWidth(type);
    if(bits == 0)
    {
        return unpacked;
    }
    const size_t packedSize = (unpacked.size() * bits + 7) / 8;
    std::vector<uint8_t> packed(packedSize, 0);
    const auto mask = static_cast<uint8_t>((1u << bits) - 1u);
    for(size_t i = 0; i < unpacked.size(); ++i)
    {
        const auto code = static_cast<uint8_t>(unpacked[i] & mask);
        const size_t bitOffset = i * bits;
        const size_t byteIndex = bitOffset / 8;
        const auto bitIndex = static_cast<unsigned>(bitOffset % 8);
        packed[byteIndex] = static_cast<uint8_t>(packed[byteIndex] | (code << bitIndex));
        if(bitIndex > 8u - bits)
        {
            const size_t highShift = 8u - bitIndex;
            packed[byteIndex + 1]
                = static_cast<uint8_t>(packed[byteIndex + 1] | (code >> highShift));
        }
    }
    return packed;
}

inline std::vector<uint8_t>
    unpackSubByteBytes(data::DataType type, const std::vector<uint8_t>& packed, size_t elementCount)
{
    const size_t bits = subByteBitWidth(type);
    if(bits == 0)
    {
        return packed;
    }
    std::vector<uint8_t> unpacked(elementCount, 0);
    const auto mask = static_cast<uint8_t>((1u << bits) - 1u);
    for(size_t i = 0; i < elementCount; ++i)
    {
        const size_t bitOffset = i * bits;
        const size_t byteIndex = bitOffset / 8;
        const auto bitIndex = static_cast<unsigned>(bitOffset % 8);
        const unsigned low = static_cast<unsigned>(packed[byteIndex]) >> bitIndex;
        const unsigned high = (bitIndex > 8u - bits) ? (static_cast<unsigned>(packed[byteIndex + 1])
                                                        << (8u - bitIndex))
                                                     : 0u;
        unpacked[i] = static_cast<uint8_t>((low | high) & mask);
    }
    return unpacked;
}

/// Elements a buffer must hold for `tensor`, strides included; 0 when a dimension is empty.
inline int64_t elementSpace(const data::TensorAttributes& tensor)
{
    const std::vector<int64_t> dims(tensor.dims()->begin(), tensor.dims()->end());
    const std::vector<int64_t> strides(tensor.strides()->begin(), tensor.strides()->end());
    return static_cast<int64_t>(hipdnn_test_sdk::detail::elementSpace(dims, strides));
}

/// `count` random values of `type`: uniform on [low, high) for floating-point types, integers in
/// [low, high] for integer types, and a coin flip for BOOLEAN.
inline std::vector<uint8_t>
    randomBytes(data::DataType type, int64_t count, uint32_t seed, double low, double high)
{
    std::vector<uint8_t> bytes(static_cast<size_t>(count) * elementBytes(type));
    std::mt19937 generator(seed);
    hipdnn_test_sdk::detail::visitStorageType(type, [&](auto tag) {
        using T = decltype(tag);
        auto* typed = reinterpret_cast<T*>(bytes.data());
        for(int64_t i = 0; i < count; ++i)
        {
            if constexpr(std::is_same_v<T, bool>)
            {
                typed[i] = (generator() & 1U) != 0U;
            }
            else if constexpr(std::is_integral_v<T>)
            {
                std::uniform_int_distribution<int64_t> distribution(static_cast<int64_t>(low),
                                                                    static_cast<int64_t>(high));
                typed[i] = static_cast<T>(distribution(generator));
            }
            else
            {
                std::uniform_real_distribution<double> distribution(low, high);
                typed[i] = hipdnn_test_sdk::detail::storeAs<T>(distribution(generator));
            }
        }
    });
    return bytes;
}

inline std::vector<double> toDoubles(data::DataType type, const std::vector<uint8_t>& bytes)
{
    std::vector<double> values;
    hipdnn_test_sdk::detail::visitStorageType(type, [&](auto tag) {
        using T = decltype(tag);
        const auto* typed = reinterpret_cast<const T*>(bytes.data());
        values.resize(bytes.size() / sizeof(T));
        for(size_t i = 0; i < values.size(); ++i)
        {
            values[i] = hipdnn_test_sdk::detail::loadAs<double>(typed[i]);
        }
    });
    return values;
}

struct AgreementOptions
{
    /// Inputs are drawn from [low, high); integer inputs from [low, high].
    double low = -1.0;
    double high = 1.0;
    /// Per-input overrides of the range, by UID.
    std::unordered_map<int64_t, std::pair<double, double>> inputRanges;
    /// |cpu - gpu| <= atol + rtol * |cpu| for every output element.
    double atol = 1e-3;
    double rtol = 1e-3;
    uint32_t seed = 1234;
    /// GRAPH runs every node in the compute type the graph names; the default of the executors
    /// would raise HALF and BFLOAT16 to FLOAT and leave the narrow kernels unexercised.
    hipdnn_test_sdk::utilities::ReferenceComputePolicy policy
        = hipdnn_test_sdk::utilities::ReferenceComputePolicy::GRAPH;
};

/// Runs `graph` on both executors from the same random inputs and compares every tensor in
/// `outputUids`. Inputs are the non-virtual tensors not in `outputUids` that carry no baked
/// value. Both executors must accept the graph; the test skips when there is no device.
inline void expectExecutorsAgree(const flatbuffers::FlatBufferBuilder& graph,
                                 const std::set<int64_t>& outputUids,
                                 const AgreementOptions& options = {})
{
    auto* buffer = graph.GetBufferPointer();
    const size_t size = graph.GetSize();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(buffer, size);

    CpuReferenceGraphExecutorAdapter cpuExecutor(options.policy);
    gpu_graph_executor::GpuReferenceGraphExecutor gpuExecutor(options.policy);
    ASSERT_TRUE(cpuExecutor.isApplicable(buffer, size));
    ASSERT_TRUE(gpuExecutor.isApplicable(buffer, size));
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
    {
        GTEST_SKIP() << "no device";
    }

    std::unordered_map<int64_t, std::vector<uint8_t>> host;
    std::unordered_map<int64_t, void*> cpuPack;
    std::unordered_map<int64_t, void*> gpuPack;
    std::vector<hipdnn_data_sdk::utilities::Workspace<>> device;
    device.reserve(wrapper.getTensorMap().size());

    for(const auto& [uid, tensor] : wrapper.getTensorMap())
    {
        if(tensor->virtual_() || tensor->value_type() != data::TensorValue::NONE)
        {
            continue;
        }
        const auto count = elementSpace(*tensor);
        std::vector<uint8_t> bytes;
        if(outputUids.count(uid) != 0)
        {
            bytes.assign(static_cast<size_t>(count) * elementBytes(tensor->data_type()), 0);
        }
        else
        {
            auto range = std::make_pair(options.low, options.high);
            const auto found = options.inputRanges.find(uid);
            if(found != options.inputRanges.end())
            {
                range = found->second;
            }
            bytes = randomBytes(tensor->data_type(),
                                count,
                                options.seed + static_cast<uint32_t>(uid),
                                range.first,
                                range.second);
        }
        const auto gpuUpload = packSubByteBytes(tensor->data_type(), bytes);
        device.emplace_back(std::max<size_t>(gpuUpload.size(), 1));
        ASSERT_EQ(
            hipMemcpy(
                device.back().get(), gpuUpload.data(), gpuUpload.size(), hipMemcpyHostToDevice),
            hipSuccess);
        gpuPack[uid] = device.back().get();
        host[uid] = std::move(bytes);
        cpuPack[uid] = host[uid].data();
    }

    gpuExecutor.execute(buffer, size, gpuPack);
    cpuExecutor.execute(buffer, size, cpuPack);

    for(const auto uid : outputUids)
    {
        const auto* tensor = wrapper.getTensorMap().at(uid);
        const auto& cpuBytes = host.at(uid);
        const size_t elemCount = cpuBytes.size() / elementBytes(tensor->data_type());
        const size_t bits = subByteBitWidth(tensor->data_type());
        const size_t gpuByteCount = bits > 0 ? (elemCount * bits + 7) / 8 : cpuBytes.size();
        std::vector<uint8_t> gpuRaw(gpuByteCount);
        ASSERT_EQ(hipMemcpy(gpuRaw.data(), gpuPack.at(uid), gpuRaw.size(), hipMemcpyDeviceToHost),
                  hipSuccess);
        const auto gpuBytes = unpackSubByteBytes(tensor->data_type(), gpuRaw, elemCount);
        const auto expected = toDoubles(tensor->data_type(), cpuBytes);
        const auto actual = toDoubles(tensor->data_type(), gpuBytes);
        size_t reported = 0;
        for(size_t i = 0; i < expected.size(); ++i)
        {
            const double e = expected[i];
            const double a = actual[i];
            const bool same = (std::isnan(e) && std::isnan(a)) || e == a
                              || std::fabs(e - a) <= options.atol + options.rtol * std::fabs(e);
            if(!same && reported++ < 10)
            {
                ADD_FAILURE() << "output " << uid << " element " << i << ": CPU " << e << ", GPU "
                              << a;
            }
        }
    }
}

} // namespace hipdnn_integration_tests::test_utils::reference_types
