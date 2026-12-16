// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// BF16 RCR: isolate a single input crossing the signed 32-bit element offset limit.
#include "test_gemm_pipeline_comp_tdm_v3_util.hpp"

namespace {

using T                = ck_tile::bf16_t;
constexpr int K        = 4096;
constexpr int Small    = 256;
constexpr int Boundary = (1LL << 31) / K;
constexpr int Large    = Boundary + 256;

using Config = V3Bf16Config<128, 128, 64, 2, 2, RowMajor, ColumnMajor>;
using Setup  = V3KernelOf<Config>;

template <template <class, class...> class Pipeline>
struct Instance
{
    using Kernel = ck_tile::GemmKernel<Setup::Partitioner,
                                       Pipeline<Setup::Problem>,
                                       ck_tile::TdmEpilogue<Setup::EpilogueProblem>>;
};

using V1 = Instance<ck_tile::GemmPipelineAgBgCrCompTDMV1>;
using V2 = Instance<ck_tile::GemmPipelineAgBgCrCompTDMV2>;
using V3 = Instance<ck_tile::GemmPipelineAgBgCrCompTDMV3>;
using PC = Instance<ck_tile::GemmPipelineAgBgCrCompTDMProducerConsumer>;
using RA = Instance<ck_tile::GemmPipelineAgBgCrCompTDMRunAhead>;

// Model a pipeline forwarding the global-load opt-in to UniversalGemmKernel. The stock
// dense TDM pipelines do not expose it, but the TDM load still takes an index_t offset.
struct GlobalLoadV3 : Setup::Pipeline
{
    static constexpr bool LargeTensors = true;
};
using Bypass = ck_tile::GemmKernel<Setup::Partitioner, GlobalLoadV3, Setup::Epilogue>;

template <typename Kernel>
bool Supported(int m, int n, int split = 1)
{
    const ck_tile::GemmHostArgs args(nullptr, nullptr, nullptr, split, m, n, K, K, K, n);
    return Kernel::IsSupportedArgument(Kernel::MakeKernelArgs(args));
}

template <typename Kernel>
void RunLarge(int m, int n, int split = 1)
{
    ASSERT_TRUE(Supported<Kernel>(m, n, split));
    const bool large_a  = m > n;
    const int rows      = std::max(m, n);
    const int samples[] = {0, 1, Boundary - 1, Boundary, Boundary + 1, rows - 1};

    // A wrapped negative index in the bypass reproducer must hit zeros, not another allocation.
    constexpr size_t prefix = std::is_same_v<Kernel, Bypass> ? size_t{1} << 31 : 0;
    ck_tile::DeviceMem big((prefix + size_t(rows) * K) * sizeof(T));
    ck_tile::DeviceMem small(Small * K * sizeof(T));
    ck_tile::DeviceMem c(size_t(m) * n * sizeof(T));
    big.SetZero();
    c.SetZero();
    T* base = static_cast<T*>(big.GetDeviceBuffer()) + prefix;

    // Only the sampled rows of A (or columns of B) need host storage. Each vector of the
    // other operand has 32 signed units, so even split-K partial sums are exact in BF16.
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> value(-5, 5);
    std::vector<T> data(std::size(samples) * K);
    for(auto& x : data)
        x = ck_tile::type_convert<T>(static_cast<float>(value(rng)));
    for(size_t i = 0; i < std::size(samples); ++i)
        HIP_CHECK_ERROR(hipMemcpy(base + size_t(samples[i]) * K,
                                  data.data() + i * K,
                                  K * sizeof(T),
                                  hipMemcpyHostToDevice));
    std::vector<T> other(Small * K, ck_tile::type_convert<T>(0.0f));
    for(int j = 0; j < Small; ++j)
        for(int k = j % 128; k < K; k += 128)
            other[j * K + k] = ck_tile::type_convert<T>((rng() & 1) ? 1.0f : -1.0f);
    small.ToDevice(other.data());

    const ck_tile::GemmHostArgs args(large_a ? base : small.GetDeviceBuffer(),
                                     large_a ? small.GetDeviceBuffer() : base,
                                     c.GetDeviceBuffer(),
                                     split,
                                     m,
                                     n,
                                     K,
                                     K,
                                     K,
                                     n);
    auto kargs = Kernel::MakeKernelArgs(args);
    ASSERT_TRUE(Kernel::IsSupportedArgument(kargs));
    ck_tile::launch_kernel(
        ck_tile::stream_config{nullptr, false},
        ck_tile::make_kernel<1>(
            Kernel{}, Kernel::GridSize(m, n, split), Kernel::BlockSize(), 0, kargs));
    std::vector<T> result(size_t(m) * n);
    c.FromDevice(result.data());
    for(size_t i = 0; i < std::size(samples); ++i)
        for(int j = 0; j < Small; ++j)
        {
            float sum = 0;
            for(int k = j % 128; k < K; k += 128)
                sum += ck_tile::type_convert<float>(data[i * K + k]) *
                       ck_tile::type_convert<float>(other[j * K + k]);
            const int row = large_a ? samples[i] : j;
            const int col = large_a ? j : samples[i];
            ASSERT_EQ(ck_tile::bit_cast<uint16_t>(result[size_t(row) * n + col]), bf16_rne(sum))
                << "C[" << row << ", " << col << "]";
        }
}

template <class I>
class DenseTdmLarge : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
using Pipelines = ::testing::Types<V1, V2, V3, PC, RA>;
TYPED_TEST_SUITE(DenseTdmLarge, Pipelines);

TYPED_TEST(DenseTdmLarge, HostRejectsLargeA)
{
    ASSERT_TRUE(Supported<typename TypeParam::Kernel>(Small, Small));
    EXPECT_FALSE(Supported<typename TypeParam::Kernel>(Large, Small));
}

TYPED_TEST(DenseTdmLarge, HostRejectsLargeB)
{
    ASSERT_TRUE(Supported<typename TypeParam::Kernel>(Small, Small));
    EXPECT_FALSE(Supported<typename TypeParam::Kernel>(Small, Large));
}

TYPED_TEST(DenseTdmLarge, LargeA) { RunLarge<typename TypeParam::Kernel>(Large, Small); }
TYPED_TEST(DenseTdmLarge, LargeB) { RunLarge<typename TypeParam::Kernel>(Small, Large); }

using DenseTdmLargeV3 = DenseTdmLarge<V3>;
TEST_F(DenseTdmLargeV3, PartialLastTile) { RunLarge<V3::Kernel>(Large - 1, Small); }
TEST_F(DenseTdmLargeV3, SplitK) { RunLarge<Setup::type>(Large, Small, 2); }
TEST_F(DenseTdmLargeV3, LargeTensorsBypass) { RunLarge<Bypass>(Large, Small); }

} // namespace
