// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hip_kernel_provider_common/HipDeviceUtils.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/SdpaAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "engines/kernel_ingestor_engine/packs/Gfx1151WmmaAttentionCatalog.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{
namespace
{

using hipdnn_data_sdk::types::bfloat16;
using hipdnn_data_sdk::types::fp8_e4m3;
using hipdnn_data_sdk::types::half;

struct DenseCase
{
    const char* name;
    const char* engineName;
    DataType dataType;
    bool fp8Kv;
    int64_t batch;
    int64_t queryHeads;
    int64_t kvHeads;
    int64_t seqQ;
    int64_t seqKv;
    int64_t headSize;
    bool causal;
    float kScale = 1.0F;
    float vScale = 1.0F;
    int64_t headSizeV = 0;
    bool hasBias = false;
    bool runtimeDescale = false;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const DenseCase& c, std::ostream* os)
{
    *os << c.name;
}

class DeviceBuf
{
public:
    explicit DeviceBuf(size_t bytes)
    {
        EXPECT_EQ(hipMalloc(&_ptr, bytes), hipSuccess);
    }
    ~DeviceBuf()
    {
        if(_ptr != nullptr)
        {
            (void)hipFree(_ptr);
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    void* get() const
    {
        return _ptr;
    }

private:
    void* _ptr = nullptr;
};

std::vector<DenseCase> denseCases()
{
    return {
        {"prefill_bf16_d512_causal",
         "hipkernel:Gfx1151WmmaAttention",
         DataType::BFLOAT16,
         false,
         4,
         8,
         2,
         256,
         256,
         512,
         true},
        {"prefill_fp16_fp8kv_d128_descale",
         "hipkernel:Gfx1151WmmaAttention",
         DataType::HALF,
         true,
         4,
         8,
         2,
         256,
         256,
         128,
         false,
         0.5F,
         1.25F},
        {"decode_bf16_d512",
         "hipkernel:Gfx1151WmmaAttentionDecode",
         DataType::BFLOAT16,
         false,
         2,
         8,
         2,
         1,
         128,
         512,
         false},
        {"decode_fp16_fp8kv_d128_descale",
         "hipkernel:Gfx1151WmmaAttentionDecode",
         DataType::HALF,
         true,
         2,
         8,
         2,
         1,
         128,
         128,
         false,
         0.75F,
         0.5F},
        {"decode_bf16_fp8kv_d512_descale",
         "hipkernel:Gfx1151WmmaAttentionDecode",
         DataType::BFLOAT16,
         true,
         2,
         8,
         2,
         1,
         128,
         512,
         false,
         1.5F,
         0.5F},
        {"prefill_bf16_fp8kv_d512_descale",
         "hipkernel:Gfx1151WmmaAttention",
         DataType::BFLOAT16,
         true,
         4,
         8,
         2,
         256,
         256,
         512,
         false,
         0.5F,
         1.25F},
        {"prefill_bf16_d512v128_asymmetric",
         "hipkernel:Gfx1151WmmaAttention",
         DataType::BFLOAT16,
         false,
         4,
         8,
         2,
         256,
         256,
         512,
         false,
         1.0F,
         1.0F,
         128},
        {"prefill_fp16_fp8kv_d128_bias_descale",
         "hipkernel:Gfx1151WmmaAttention",
         DataType::HALF,
         true,
         4,
         8,
         2,
         256,
         256,
         128,
         false,
         0.75F,
         1.25F,
         0,
         true},
        {"prefill_fp16_fp8kv_d128_runtime_descale",
         "hipkernel:Gfx1151WmmaAttention",
         DataType::HALF,
         true,
         4,
         8,
         2,
         256,
         256,
         128,
         false,
         0.5F,
         1.5F,
         0,
         false,
         true},
    };
}

class IntegrationGpuGfx1151WmmaAttentionDense
    : public test_utilities::IntegrationGraphVerificationHarness<float, DenseCase>
{
protected:
    using Harness = test_utilities::IntegrationGraphVerificationHarness<float, DenseCase>;

    void SetUp() override
    {
        Harness::SetUp();
        if(IsSkipped() || HasFatalFailure())
        {
            return;
        }
        const auto arch = hip_kernel_provider_common::getDeviceString(_stream);
        if(std::find(GFX1151_WMMA_ATTENTION_ARCHS.begin(), GFX1151_WMMA_ATTENTION_ARCHS.end(), arch)
           == GFX1151_WMMA_ATTENTION_ARCHS.end())
        {
            GTEST_SKIP() << "hipkernel:Gfx1151WmmaAttention ships no object for " << arch;
        }
    }
};

template <typename QType, typename KVType>
void runDenseCase(hipdnnHandle_t handle, hipStream_t stream, const DenseCase& c)
{
    using hipdnn_data_sdk::utilities::Tensor;
    using hipdnn_test_sdk::utilities::CpuFpReferenceSdpa;
    using hipdnn_test_sdk::utilities::SdpaFwdOptions;

    const int64_t headSizeV = c.headSizeV > 0 ? c.headSizeV : c.headSize;
    const auto graph = std::make_shared<Graph>();
    graph->set_name(c.name)
        .set_io_data_type(c.dataType)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const auto makeTensor = [](int64_t uid,
                               const char* name,
                               DataType dt,
                               const std::vector<int64_t>& dims,
                               const std::vector<int64_t>& strides) {
        auto t = std::make_shared<TensorAttributes>();
        t->set_uid(uid).set_name(name).set_data_type(dt).set_dim(dims).set_stride(strides);
        return t;
    };

    const std::vector<int64_t> qDims{c.batch, c.queryHeads, c.seqQ, c.headSize};
    const std::vector<int64_t> kDims{c.batch, c.kvHeads, c.seqKv, c.headSize};
    const std::vector<int64_t> vDims{c.batch, c.kvHeads, c.seqKv, headSizeV};
    const std::vector<int64_t> oDims{c.batch, c.queryHeads, c.seqQ, headSizeV};
    const std::vector<int64_t> qStrides{
        c.seqQ * c.queryHeads * c.headSize, c.headSize, c.queryHeads * c.headSize, 1};
    const std::vector<int64_t> kStrides{
        c.seqKv * c.kvHeads * c.headSize, c.headSize, c.kvHeads * c.headSize, 1};
    const std::vector<int64_t> vStrides{
        c.seqKv * c.kvHeads * headSizeV, headSizeV, c.kvHeads * headSizeV, 1};
    const std::vector<int64_t> oStrides{
        c.seqQ * c.queryHeads * headSizeV, headSizeV, c.queryHeads * headSizeV, 1};

    const DataType kvDt = c.fp8Kv ? DataType::FP8_E4M3 : c.dataType;
    const auto q = makeTensor(1, "Q", c.dataType, qDims, qStrides);
    const auto k = makeTensor(2, "K", kvDt, kDims, kStrides);
    const auto v = makeTensor(3, "V", kvDt, vDims, vStrides);

    SdpaAttributes attrs;
    attrs.set_name(c.name).set_attn_scale(1.0F / std::sqrt(static_cast<float>(c.headSize)));
    if(c.causal)
    {
        attrs.set_diagonal_alignment(DiagonalAlignment::BOTTOM_RIGHT)
            .set_diagonal_band_right_bound(0);
    }
    if(c.hasBias)
    {
        const std::vector<int64_t> biasDims{1, c.queryHeads, c.seqQ, c.seqKv};
        const std::vector<int64_t> biasStrides{
            c.queryHeads * c.seqQ * c.seqKv, c.seqQ * c.seqKv, c.seqKv, 1};
        attrs.set_bias(makeTensor(7, "bias", c.dataType, biasDims, biasStrides));
    }
    if(c.fp8Kv)
    {
        const auto makeDescale = [&](int64_t uid, const char* name, float val) {
            auto t = std::make_shared<TensorAttributes>();
            if(c.runtimeDescale)
            {
                t->set_uid(uid)
                    .set_name(name)
                    .set_data_type(DataType::FLOAT)
                    .set_dim({1})
                    .set_stride({1})
                    .set_is_pass_by_value(true);
            }
            else
            {
                t->set_uid(uid).set_name(name).set_value(val);
            }
            return t;
        };
        attrs.set_descale_k(makeDescale(5, "descale_k", c.kScale));
        attrs.set_descale_v(makeDescale(6, "descale_v", c.vScale));
    }

    auto outputs = graph->sdpa(q, k, v, attrs);
    outputs[0]
        ->set_uid(4)
        .set_name("O")
        .set_output(true)
        .set_data_type(c.dataType)
        .set_dim(oDims)
        .set_stride(oStrides);

    ASSERT_EQ(graph->validate().code, ErrorCode::OK);
    ASSERT_EQ(graph->build_operation_graph(handle).code, ErrorCode::OK);
    ASSERT_EQ(graph
                  ->create_execution_plan_ext(
                      hipdnn_data_sdk::utilities::engineNameToId(c.engineName), {})
                  .code,
              ErrorCode::OK);
    ASSERT_EQ(graph->check_support().code, ErrorCode::OK);
    ASSERT_EQ(graph->build_plans(BuildPlanPolicy::ALL).code, ErrorCode::OK);
    int64_t workspaceSize = 0;
    ASSERT_EQ(graph->get_workspace_size(workspaceSize).code, ErrorCode::OK);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

    Tensor<QType> qHost(qDims);
    Tensor<KVType> kHost(kDims);
    Tensor<KVType> vHost(vDims);
    Tensor<double> oRef(oDims);
    Tensor<double> biasRef({1, c.queryHeads, c.seqQ, c.seqKv});
    std::vector<QType> biasFlat;
    for(int64_t b = 0; b < c.batch; ++b)
    {
        for(int64_t h = 0; h < c.queryHeads; ++h)
        {
            for(int64_t s = 0; s < c.seqQ; ++s)
            {
                for(int64_t d = 0; d < c.headSize; ++d)
                {
                    qHost.setHostValue(QType(dist(rng)), {b, h, s, d});
                }
            }
        }
        for(int64_t h = 0; h < c.kvHeads; ++h)
        {
            for(int64_t s = 0; s < c.seqKv; ++s)
            {
                for(int64_t d = 0; d < c.headSize; ++d)
                {
                    kHost.setHostValue(KVType(dist(rng)), {b, h, s, d});
                }
                for(int64_t d = 0; d < headSizeV; ++d)
                {
                    vHost.setHostValue(KVType(dist(rng)), {b, h, s, d});
                }
            }
        }
    }
    if(c.hasBias)
    {
        biasFlat.resize(static_cast<size_t>(c.queryHeads * c.seqQ * c.seqKv));
        for(int64_t h = 0; h < c.queryHeads; ++h)
        {
            for(int64_t sq = 0; sq < c.seqQ; ++sq)
            {
                for(int64_t sk = 0; sk < c.seqKv; ++sk)
                {
                    const auto val = QType(dist(rng));
                    const auto idx = static_cast<size_t>((h * c.seqQ + sq) * c.seqKv + sk);
                    biasFlat[idx] = val;
                    biasRef.setHostValue(static_cast<double>(val), {0, h, sq, sk});
                }
            }
        }
    }

    Tensor<float> descaleK({1});
    Tensor<float> descaleV({1});
    SdpaFwdOptions<double> opts;
    opts.setScale(1.0F / std::sqrt(static_cast<float>(c.headSize)));
    if(c.causal)
    {
        opts.setBand(-1, 0, false);
    }
    if(c.hasBias)
    {
        opts.attnMask = &biasRef;
    }
    if(c.fp8Kv)
    {
        descaleK.setHostValue(c.kScale, {0});
        descaleV.setHostValue(c.vScale, {0});
        opts.setDescales(nullptr, &descaleK, &descaleV);
    }
    CpuFpReferenceSdpa::forward<QType, KVType, KVType, double, double>(
        qHost, kHost, vHost, oRef, opts);

    const auto qElems = static_cast<size_t>(c.batch * c.queryHeads * c.seqQ * c.headSize);
    const auto kElems = static_cast<size_t>(c.batch * c.kvHeads * c.seqKv * c.headSize);
    const auto vElems = static_cast<size_t>(c.batch * c.kvHeads * c.seqKv * headSizeV);
    const auto oElems = static_cast<size_t>(c.batch * c.queryHeads * c.seqQ * headSizeV);
    std::vector<QType> qFlat(qElems);
    std::vector<KVType> kFlat(kElems);
    std::vector<KVType> vFlat(vElems);
    for(int64_t b = 0; b < c.batch; ++b)
    {
        for(int64_t s = 0; s < c.seqQ; ++s)
        {
            for(int64_t h = 0; h < c.queryHeads; ++h)
            {
                for(int64_t d = 0; d < c.headSize; ++d)
                {
                    const auto idx = static_cast<size_t>(
                        ((b * c.seqQ + s) * c.queryHeads + h) * c.headSize + d);
                    qFlat[idx] = qHost.getHostValue({b, h, s, d});
                }
            }
        }
        for(int64_t s = 0; s < c.seqKv; ++s)
        {
            for(int64_t h = 0; h < c.kvHeads; ++h)
            {
                for(int64_t d = 0; d < c.headSize; ++d)
                {
                    const auto idx
                        = static_cast<size_t>(((b * c.seqKv + s) * c.kvHeads + h) * c.headSize + d);
                    kFlat[idx] = kHost.getHostValue({b, h, s, d});
                }
                for(int64_t d = 0; d < headSizeV; ++d)
                {
                    const auto idx
                        = static_cast<size_t>(((b * c.seqKv + s) * c.kvHeads + h) * headSizeV + d);
                    vFlat[idx] = vHost.getHostValue({b, h, s, d});
                }
            }
        }
    }

    const DeviceBuf qDev(qElems * sizeof(QType));
    const DeviceBuf kDev(kElems * sizeof(KVType));
    const DeviceBuf vDev(vElems * sizeof(KVType));
    const DeviceBuf oDev(oElems * sizeof(QType));
    ASSERT_EQ(hipMemcpy(qDev.get(), qFlat.data(), qElems * sizeof(QType), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(kDev.get(), kFlat.data(), kElems * sizeof(KVType), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(vDev.get(), vFlat.data(), vElems * sizeof(KVType), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemset(oDev.get(), 0xFF, oElems * sizeof(QType)), hipSuccess);

    const DeviceBuf biasDev(c.hasBias ? biasFlat.size() * sizeof(QType) : size_t{16});
    if(c.hasBias)
    {
        ASSERT_EQ(hipMemcpy(biasDev.get(),
                            biasFlat.data(),
                            biasFlat.size() * sizeof(QType),
                            hipMemcpyHostToDevice),
                  hipSuccess);
    }

    const DeviceBuf workspaceDev(static_cast<size_t>(std::max<int64_t>(workspaceSize, 16)));
    std::unordered_map<int64_t, void*> pack{
        {1, qDev.get()}, {2, kDev.get()}, {3, vDev.get()}, {4, oDev.get()}};
    if(c.hasBias)
    {
        pack.emplace(7, biasDev.get());
    }
    float kScaleRuntime = c.kScale;
    float vScaleRuntime = c.vScale;
    if(c.fp8Kv && c.runtimeDescale)
    {
        pack.emplace(5, &kScaleRuntime);
        pack.emplace(6, &vScaleRuntime);
    }
    ASSERT_EQ(graph->execute(handle, pack, workspaceSize > 0 ? workspaceDev.get() : nullptr).code,
              ErrorCode::OK);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);

    std::vector<QType> oGot(oElems);
    ASSERT_EQ(hipMemcpy(oGot.data(), oDev.get(), oElems * sizeof(QType), hipMemcpyDeviceToHost),
              hipSuccess);

    const double tol = c.dataType == DataType::BFLOAT16 ? 4e-2 : 2e-2;
    int64_t mismatches = 0;
    for(int64_t b = 0; b < c.batch; ++b)
    {
        for(int64_t s = 0; s < c.seqQ; ++s)
        {
            for(int64_t h = 0; h < c.queryHeads; ++h)
            {
                for(int64_t d = 0; d < headSizeV; ++d)
                {
                    const auto idx = static_cast<size_t>(
                        ((b * c.seqQ + s) * c.queryHeads + h) * headSizeV + d);
                    const auto got = static_cast<double>(oGot[idx]);
                    const double want = oRef.getHostValue({b, h, s, d});
                    if(!std::isfinite(got) || std::abs(got - want) > tol + 1e-3 * std::abs(want))
                    {
                        if(mismatches < 5)
                        {
                            ADD_FAILURE() << c.name << " mismatch at (" << b << "," << h << "," << s
                                          << "," << d << "): got=" << got << " want=" << want;
                        }
                        ++mismatches;
                    }
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0);
}

TEST_P(IntegrationGpuGfx1151WmmaAttentionDense, MatchesHipdnnReference)
{
    const auto& c = GetParam();
    if(c.fp8Kv)
    {
        if(c.dataType == DataType::BFLOAT16)
        {
            runDenseCase<bfloat16, fp8_e4m3>(_handle, _stream, c);
        }
        else
        {
            runDenseCase<half, fp8_e4m3>(_handle, _stream, c);
        }
    }
    else if(c.dataType == DataType::BFLOAT16)
    {
        runDenseCase<bfloat16, bfloat16>(_handle, _stream, c);
    }
    else
    {
        runDenseCase<half, half>(_handle, _stream, c);
    }
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         IntegrationGpuGfx1151WmmaAttentionDense,
                         ::testing::ValuesIn(denseCases()),
                         [](const auto& info) { return std::string(info.param.name); });

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENABLE_SDPA
