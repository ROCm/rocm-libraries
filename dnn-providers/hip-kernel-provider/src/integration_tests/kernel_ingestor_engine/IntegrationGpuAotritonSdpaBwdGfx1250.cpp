// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <hip_kernel_provider_common/HipDeviceUtils.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"

namespace hip_kernel_provider
{
namespace
{
using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_data_sdk::utilities;

class IntegrationGpuAotritonSdpaBwdGfx1250
    : public test_utilities::IntegrationGraphVerificationHarness<float, bool>
{
};

TEST_P(IntegrationGpuAotritonSdpaBwdGfx1250, Fp16GradientSurvivesWeightNarrowing)
{
    if(hip_kernel_provider_common::getDeviceString(_stream) != "gfx1250")
    {
        GTEST_SKIP() << "Requires gfx1250";
    }
    const bool underflow = GetParam();
    constexpr int64_t D = 64;
    const int64_t sq = underflow ? 128 : 1;
    const auto qElements = static_cast<size_t>(sq * D);
    const std::vector<int64_t> qDims{1, 1, sq, D}, kvDims{1, 1, 2, D};
    Graph graph;
    graph.set_io_data_type(DataType::HALF)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto input = [&](int64_t uid, const std::vector<int64_t>& dims, DataType type) {
        return graph.tensor(TensorAttributes().set_uid(uid).set_dim(dims)
                                .set_stride(generateStrides(dims)).set_data_type(type));
    };
    auto q = input(1, qDims, DataType::HALF);
    auto k = input(2, kvDims, DataType::HALF);
    auto v = input(3, kvDims, DataType::HALF);
    auto o = input(4, qDims, DataType::HALF);
    auto dO = input(5, qDims, DataType::HALF);
    auto stats = input(6, {1, 1, sq, 1}, DataType::FLOAT);
    auto [dQ, dK, dV] = graph.sdpa_backward(q, k, v, o, dO, stats,
                                           SdpaBackwardAttributes().set_attn_scale(1.0F));
    dQ->set_output(true).set_uid(7).set_data_type(DataType::HALF);
    dK->set_output(true).set_uid(8).set_data_type(DataType::HALF);
    dV->set_output(true).set_uid(9).set_data_type(DataType::HALF);
    auto result = graph.validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph.build_operation_graph(_handle);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    const auto engine = engineNameToId("hipkernel:aotriton_sdpa_bwd_gfx1250");
    std::vector<int64_t> engines;
    result = graph.get_ranked_engine_ids(engines);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_NE(std::find(engines.begin(), engines.end(), engine), engines.end());
    result = graph.create_execution_plan_ext(engine, {});
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph.check_support();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = graph.build_plans();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    int64_t bytes = 0;
    result = graph.get_workspace_size(bytes);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_GE(bytes, 0);
    Workspace scratch(static_cast<size_t>(bytes));

    // FP16 payloads: use binary powers so there is an exact expected dK.
    std::vector<uint16_t> qHost(qElements), dOHost(qElements), oHost(qElements);
    std::vector<uint16_t> kHost(2 * D), vHost(2 * D);
    const std::vector<float> statsHost(static_cast<size_t>(sq), std::log(2.0F));
    for(size_t i = 0; i < qElements; i += D)
    {
        qHost[i] = underflow ? 0x7800 : 0x1400; // 2^15 or 2^-10
        dOHost[i] = underflow ? 0x0c00 : 0x5c00; // 2^-12 or 2^8
    }
    vHost[0] = underflow ? 0x0400 : 0x6400; // 2^-14 or 2^10
    vHost[D] = static_cast<uint16_t>(vHost[0] | 0x8000);
    const auto upload = [](Workspace<>& dst, const auto& values) {
        using Value = typename std::decay_t<decltype(values)>::value_type;
        ASSERT_EQ(hipMemcpy(dst.get(), values.data(), values.size() * sizeof(Value),
                            hipMemcpyHostToDevice), hipSuccess);
    };
    Workspace qDev(qElements * sizeof(uint16_t)), kDev(2 * D * sizeof(uint16_t));
    Workspace vDev(2 * D * sizeof(uint16_t)), oDev(qElements * sizeof(uint16_t));
    Workspace dODev(qElements * sizeof(uint16_t)), statsDev(statsHost.size() * sizeof(float));
    Workspace dQDev(qElements * sizeof(uint16_t)), dKDev(2 * D * sizeof(uint16_t));
    Workspace dVDev(2 * D * sizeof(uint16_t));
    ASSERT_NO_FATAL_FAILURE(upload(qDev, qHost));
    ASSERT_NO_FATAL_FAILURE(upload(kDev, kHost));
    ASSERT_NO_FATAL_FAILURE(upload(vDev, vHost));
    ASSERT_NO_FATAL_FAILURE(upload(oDev, oHost));
    ASSERT_NO_FATAL_FAILURE(upload(dODev, dOHost));
    ASSERT_NO_FATAL_FAILURE(upload(statsDev, statsHost));
    ASSERT_EQ(hipMemsetAsync(dKDev.get(), 0xff, 2 * D * sizeof(uint16_t), _stream), hipSuccess);
    std::unordered_map<int64_t, void*> pack{{1, qDev.get()}, {2, kDev.get()}, {3, vDev.get()},
                                            {4, oDev.get()}, {5, dODev.get()}, {6, statsDev.get()},
                                            {7, dQDev.get()}, {8, dKDev.get()}, {9, dVDev.get()}};
    result = graph.execute(_handle, pack, scratch.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
    std::vector<uint16_t> actual(2 * D), expected(2 * D);
    ASSERT_EQ(hipMemcpy(actual.data(), dKDev.get(), actual.size() * sizeof(uint16_t),
                        hipMemcpyDeviceToHost), hipSuccess);
    expected[0] = underflow ? 0x2800 : 0x5800; // 1/32 or 128
    expected[D] = static_cast<uint16_t>(expected[0] | 0x8000);
    EXPECT_EQ(actual, expected);
}

INSTANTIATE_TEST_SUITE_P(Packed,
                         IntegrationGpuAotritonSdpaBwdGfx1250,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "Underflow" : "Overflow";
                         });
} // namespace
} // namespace hip_kernel_provider
