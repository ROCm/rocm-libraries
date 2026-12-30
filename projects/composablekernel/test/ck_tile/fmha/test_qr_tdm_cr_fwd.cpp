// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck_tile/host.hpp"
#include "ck_tile/ops/fmha/kernel/fmha_fwd_kernel.hpp"

#include "example/ck_tile/01_fmha/fmha_fwd.hpp"
#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <vector>

namespace {

template <typename Data>
__global__ void CompareRepeatedOutput(
    const Data* reference, const Data* output, std::size_t size, int iteration, int* first_mismatch)
{
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < size &&
       ck_tile::bit_cast<uint16_t>(reference[i]) != ck_tile::bit_cast<uint16_t>(output[i]))
        atomicMin(first_mismatch, iteration);
}

template <bool Mask, bool Pad = false, int M = 128, int KeyTile = M>
struct Model
{
    using Data             = ck_tile::bf16_t;
    static constexpr int D = 128, V = 128, N = KeyTile;
    using Shape    = ck_tile::TileFmhaShape<ck_tile::sequence<M, N, 32, V, 32, D>,
                                            ck_tile::sequence<M == 256 ? 8 : 4, 1, 1>,
                                            ck_tile::sequence<16, 16, 32>,
                                            ck_tile::sequence<M == 256 ? 8 : 4, 1, 1>,
                                            ck_tile::sequence<16, 16, 32>,
                                            true>;
    using Traits   = ck_tile::TileFmhaTraits<Pad,
                                             Pad,
                                             false,
                                             false,
                                             false,
                                             ck_tile::BlockAttentionBiasEnum::NO_BIAS,
                                             false,
                                             false,
                                             false,
                                             ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE,
                                             1,
                                             false,
                                             false>;
    using Problem  = ck_tile::BlockFmhaPipelineProblem<Data,
                                                       Data,
                                                       Data,
                                                       float,
                                                       float,
                                                       Data,
                                                       uint8_t,
                                                       float,
                                                       Data,
                                                       float,
                                                       Data,
                                                       Shape,
                                                       false,
                                                       ck_tile::ComposedAttention<0, true>,
                                                       ck_tile::SimplifiedGenericAttentionMask<Mask>,
                                                       false,
                                                       Traits>;
    using Pipeline = ck_tile::BlockFmhaPipelineQRKSVSTdmCr<Problem>;
    using Epilogue =
        ck_tile::Default2DEpilogue<ck_tile::Default2DEpilogueProblem<float, Data, true, true>>;
    using Kernel        = ck_tile::FmhaFwdKernel<Pipeline, Epilogue>;
    using CompactKernel = ck_tile::FmhaFwdKernel<
        ck_tile::FmhaTdmCrCompactPipelineVariant<Pipeline, ck_tile::FmhaTdmCrTuning<>>,
        Epilogue>;
};

class CrForward : public ::testing::Test
{
    protected:
    void SetUp() override
    {
        int count         = 0;
        const auto status = hipGetDeviceCount(&count);
        if(status == hipErrorNoDevice || (status == hipSuccess && count == 0))
            GTEST_SKIP() << "No HIP device";
        ASSERT_EQ(status, hipSuccess);
        if(ck_tile::get_device_name().compare(0, 7, "gfx1250") != 0)
            GTEST_SKIP() << "CR requires gfx1250";
    }
};

enum class InputPattern
{
    Rescaling,
    Random,
    Outlier,
    ValueTiles
};

struct ForwardTestOptions
{
    InputPattern input_pattern = InputPattern::Rescaling;
    bool output_head_major     = false;
    int output_padding         = 0;
    int output_offset          = 0;
    int input_padding          = 0;
    int input_offset           = 0;
    int repeats                = 1;
    bool fixed_tolerance       = false;
    bool check_all_rows        = false;
    int num_heads              = 8;
    std::optional<bool> default_compact_tuning;
};

// Rescaling inputs use exact multiples of 1/16 and a later K tile with larger
// logits. Random inputs expose sparse stale LDS values. Repetition preserves
// the selected input pattern and scale.
template <bool Mask, int M = 128, bool Pad = false, int B = 2, int KeyTile = M>
void CheckForward(
    int sq, int sk, int kv_heads, int mask_type = 1, int left = -1, ForwardTestOptions options = {})
{
    static_assert(B > 0);
    using Data      = ck_tile::bf16_t;
    constexpr int D = 128;
    using Test      = Model<Mask, Pad, M, KeyTile>;
    using Kernel    = typename Test::Kernel;
    const int H     = options.num_heads;
    ASSERT_GT(H, 0);
    ASSERT_GT(kv_heads, 0);
    ASSERT_EQ(H % kv_heads, 0);
    const int QDim = D;
    const int V    = Test::V;
    std::vector<Data> q(B * sq * H * QDim), k(B * sk * kv_heads * QDim), v(B * sk * kv_heads * V);
    const bool output_head_major  = options.output_head_major;
    const int output_padding      = options.output_padding;
    const int output_stride       = (output_head_major ? V : H * V) + output_padding;
    const int output_head_stride  = output_head_major ? sq * output_stride : V;
    const int output_batch_stride = sq * output_stride * (output_head_major ? H : 1);
    const int output_offset       = options.output_offset;
    std::vector<Data> o(B * output_batch_stride + 2 * output_offset,
                        ck_tile::type_convert<Data>(NAN));
    for(std::size_t i = 0; i < q.size(); ++i)
        q[i] = ck_tile::type_convert<Data>((int(i % 13) - 6) / 16.f);
    for(std::size_t i = 0; i < q.size(); i += QDim)
        q[i] = ck_tile::type_convert<Data>(0.5f);
    for(std::size_t i = 0; i < k.size(); ++i)
        k[i] = ck_tile::type_convert<Data>((int(i % 17) - 8) / 16.f);
    for(int b = 0; b < B; ++b)
        for(int row = 0; row < sk; ++row)
            for(int head = 0; head < kv_heads; ++head)
                k[((b * sk + row) * kv_heads + head) * QDim] =
                    ck_tile::type_convert<Data>(row < sk / 2 ? -64.f : 64.f);
    for(std::size_t i = 0; i < v.size(); ++i)
        v[i] = ck_tile::type_convert<Data>((int(i % 23) - 11) / 16.f);
    if constexpr(!Mask)
        for(int b = 0; b < B; ++b)
            for(int row = 0; row < sk / 2; ++row)
                for(int head = 0; head < kv_heads; ++head)
                    for(int d = 0; d < V; ++d)
                        v[((b * sk + row) * kv_heads + head) * V + d] =
                            ck_tile::type_convert<Data>(32.f);
    if(options.input_pattern == InputPattern::Random ||
       options.input_pattern == InputPattern::Outlier)
    {
        // Repeated patterns can hide sparse stale LDS values in the output.
        std::mt19937 engine{42};
        std::normal_distribution<float> normal{0.f, 1.f};
        for(auto* input : {&q, &k, &v})
            for(auto& value : *input)
                value = ck_tile::type_convert<Data>(normal(engine));
        if(options.input_pattern == InputPattern::Outlier)
        {
            for(int row = 0; row < B * sq; row += 31)
                for(int i = 0; i < H * QDim; ++i)
                    q[row * H * QDim + i] = ck_tile::type_convert<Data>(
                        4.f * ck_tile::type_convert<float>(q[row * H * QDim + i]));
            for(int row = 0; row < B * sk; row += 127)
                for(int i = 0; i < kv_heads * QDim; ++i)
                    k[row * kv_heads * QDim + i] = ck_tile::type_convert<Data>(
                        4.f * ck_tile::type_convert<float>(k[row * kv_heads * QDim + i]));
        }
    }
    if(options.input_pattern == InputPattern::ValueTiles)
    {
        std::fill(q.begin(), q.end(), ck_tile::type_convert<Data>(0.f));
        std::fill(k.begin(), k.end(), ck_tile::type_convert<Data>(0.f));
        std::fill(v.begin(), v.end(), ck_tile::type_convert<Data>(0.f));
        for(int b = 0; b < B; ++b)
            for(int row = 0; row < sk; ++row)
                for(int head = 0; head < kv_heads; ++head)
                    v[((b * sk + row) * kv_heads + head) * V + (row / Test::N) % V] =
                        ck_tile::type_convert<Data>(32.f);
    }
    const int input_padding = options.input_padding, input_offset = options.input_offset;
    const int q_stride = H * QDim + input_padding, k_stride = kv_heads * QDim + input_padding,
              v_stride = kv_heads * V + input_padding;
    ck_tile::DeviceMem dq((B * sq * q_stride + 2 * input_offset) * sizeof(Data)),
        dk(std::max(B * sk * k_stride + 2 * input_offset, 1) * sizeof(Data));
    ck_tile::DeviceMem dv(std::max(B * sk * v_stride + 2 * input_offset, 1) * sizeof(Data)),
        dout(o.size() * sizeof(Data));
    auto upload =
        [&](ck_tile::DeviceMem& device, const auto& data, int rows, int width, int padding) {
            if(padding == 0 && input_offset == 0)
                device.ToDevice(data.data());
            else
            {
                std::vector<Data> padded(rows * (width + padding) + 2 * input_offset,
                                         ck_tile::type_convert<Data>(NAN));
                for(int row = 0; row < rows; ++row)
                    std::copy_n(data.begin() + row * width,
                                width,
                                padded.begin() + input_offset + row * (width + padding));
                device.ToDevice(padded.data());
            }
        };
    upload(dq, q, B * sq, H * QDim, input_padding);
    if(sk)
    {
        upload(dk, k, B * sk, kv_heads * QDim, input_padding);
        upload(dv, v, B * sk, kv_heads * V, input_padding);
    }
    // NaN exposes missing writes; compare canaries by bits to catch stray NaN stores.
    const int output_fill  = 0xff;
    const uint16_t o_guard = output_fill * 0x0101u;
    ASSERT_EQ(hipMemset(dout.GetDeviceBuffer(), output_fill, o.size() * sizeof(Data)), hipSuccess);
    fmha_fwd_args a{};
    a.q_ptr        = static_cast<Data*>(dq.GetDeviceBuffer()) + input_offset;
    a.k_ptr        = static_cast<Data*>(dk.GetDeviceBuffer()) + input_offset;
    a.v_ptr        = static_cast<Data*>(dv.GetDeviceBuffer()) + input_offset;
    a.o_ptr        = static_cast<Data*>(dout.GetDeviceBuffer()) + output_offset;
    a.batch        = B;
    a.nhead_q      = H;
    a.nhead_k      = kv_heads;
    a.hdim_q       = QDim;
    a.hdim_v       = V;
    a.seqlen_q     = sq;
    a.max_seqlen_q = sq;
    a.seqlen_k     = sk;
    a.scale_s = options.input_pattern == InputPattern::Random ? 1.f / std::sqrt(float(QDim)) : 0.5f;
    a.stride_q       = q_stride;
    a.stride_k       = k_stride;
    a.stride_v       = v_stride;
    a.stride_o       = output_stride;
    a.nhead_stride_q = a.nhead_stride_k = QDim;
    a.nhead_stride_v                    = V;
    a.nhead_stride_o                    = output_head_stride;
    a.batch_stride_q                    = sq * q_stride;
    a.batch_stride_k                    = sk * k_stride;
    a.batch_stride_v                    = sk * v_stride;
    a.batch_stride_o                    = output_batch_stride;
    a.mask_type                         = Mask ? mask_type : 0;
    a.window_size_left                  = left;
    a.window_size_right                 = Mask ? 0 : -1;

    EXPECT_TRUE(Kernel::IsSupportedInput(a));
    auto validate_native = [&](auto selected) {
        using Selected = decltype(selected);
        auto native    = Selected::MakeKargs(a);
        EXPECT_TRUE(Selected::IsSupportedArgument(native));
        if constexpr(Selected::FmhaPipeline::kCompactGqa)
        {
            auto invalid = native;
            for(int heads : {0, -1, 3, native.heads + 1})
            {
                invalid.kv_heads = heads;
                EXPECT_FALSE(Selected::IsSupportedArgument(invalid));
            }
        }
        if constexpr(!Selected::LaunchPolicy::kUsesCompactArguments)
        {
            native.stride_o += 1;
            EXPECT_FALSE(Selected::IsSupportedArgument(native));
        }
    };
    if constexpr(M == 256)
        if(H != kv_heads)
            EXPECT_FALSE(Test::CompactKernel::IsSupportedInput(a));
    EXPECT_GE(Kernel::VisitKernels(a,
                                   [&](auto selected) {
                                       validate_native(selected);
                                       return 0.f;
                                   }),
              0);
    if(options.default_compact_tuning.has_value())
    {
        const auto selection_status = Kernel::VisitKernels(a, [&](auto selected) {
            using Selected = decltype(selected);
            using Tuning   = typename Selected::FmhaPipeline::Tuning;
            EXPECT_EQ(Selected::FmhaPipeline::kM0, M);
            if(options.default_compact_tuning.has_value())
                EXPECT_EQ((Selected::FmhaPipeline::kUsesCompactArguments &&
                           std::is_same_v<Tuning, ck_tile::FmhaTdmCrTuning<>>),
                          *options.default_compact_tuning);
            EXPECT_TRUE(Selected::IsSupportedInput(a));
            validate_native(selected);
            return 0.f;
        });
        EXPECT_GE(selection_status, 0);
    }
    auto launch = [&]() {
        // A direct typed adapter forces CR even with other pipelines in the build.
        return FmhaFwdLaunch<Kernel, ck_tile::gfx125_t>::Run(ck_tile::stream_config{nullptr, false},
                                                             a);
    };
    ASSERT_GE(launch(), 0);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    dout.FromDevice(o.data());
    // Sparse output races can miss the sampled reference rows below. Compare
    // every output bit across repeated launches of the same attention problem.
    if(options.repeats > 1)
    {
        // Keep the comparisons on device so host copies do not serialize each launch.
        ck_tile::DeviceMem reference(o.size() * sizeof(Data)), mismatch(sizeof(int));
        reference.ToDevice(o.data());
        int first_mismatch = std::numeric_limits<int>::max();
        mismatch.ToDevice(&first_mismatch);
        for(int iteration = 1; iteration < options.repeats; ++iteration)
        {
            ASSERT_EQ(hipMemsetAsync(
                          dout.GetDeviceBuffer(), output_fill, o.size() * sizeof(Data), nullptr),
                      hipSuccess);
            ASSERT_GE(launch(), 0);
            hipLaunchKernelGGL((CompareRepeatedOutput<Data>),
                               dim3((o.size() + 255) / 256),
                               dim3(256),
                               0,
                               nullptr,
                               static_cast<const Data*>(reference.GetDeviceBuffer()),
                               static_cast<const Data*>(dout.GetDeviceBuffer()),
                               o.size(),
                               iteration,
                               static_cast<int*>(mismatch.GetDeviceBuffer()));
            ASSERT_EQ(hipGetLastError(), hipSuccess);
        }
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        mismatch.FromDevice(&first_mismatch);
        ASSERT_EQ(first_mismatch, std::numeric_limits<int>::max())
            << "Output changed on iteration " << first_mismatch;
    }
    // Padding between output rows must not be touched by TDM iteration.
    if(output_padding)
        for(int row = 0; row < B * output_batch_stride / output_stride; ++row)
            for(int col = output_stride - output_padding; col < output_stride; ++col)
                ASSERT_EQ(ck_tile::bit_cast<uint16_t>(o[output_offset + row * output_stride + col]),
                          o_guard);
    for(int i = 0; i < output_offset; ++i)
    {
        EXPECT_EQ(ck_tile::bit_cast<uint16_t>(o[i]), o_guard);
        EXPECT_EQ(ck_tile::bit_cast<uint16_t>(o[o.size() - 1 - i]), o_guard);
    }
    for(int b = 0; b < B; ++b)
    {
        const int q_start = b * sq;
        const int k_start = b * sk;

        // Long regressions execute the full B32/H8 grid; sample its first and
        // last batch/head to bound the independent host reference cost.
        if(sq >= 16384 && b != 0 && b != B - 1)
            continue;
        const int qlen = sq, klen = sk;
        if(qlen == 0)
            continue;

        // Sample both sides of tile boundaries plus first/last rows. Every value
        // dimension is checked; the GPU still computes all rows.
        std::vector<int> checked_rows = {0,
                                         std::min(16, qlen - 1),
                                         std::min(63, qlen - 1),
                                         std::min(128, qlen - 1),
                                         std::max(0, qlen / 2 - 1),
                                         qlen / 2,
                                         qlen - 1};
        if(options.check_all_rows)
        {
            checked_rows.resize(qlen);
            for(int row = 0; row < qlen; ++row)
                checked_rows[row] = row;
        }
        for(int row : checked_rows)
            for(int head = 0; head < H; ++head)
            {
                if(sq >= 16384 && head != 0 && head != H - 1)
                    continue;
                const int kh = head / (H / kv_heads);
                std::vector<double> scores(klen, -std::numeric_limits<double>::infinity());
                double maximum = -std::numeric_limits<double>::infinity();
                for(int col = 0; col < klen; ++col)
                {
                    const int center = row + (mask_type != 1 ? klen - qlen : 0);
                    if(Mask && (col > center || (left >= 0 && col < center - left)))
                        continue;
                    double dot = 0;
                    for(int d = 0; d < QDim; ++d)
                        dot += ck_tile::type_convert<float>(
                                   q[((q_start + row) * H + head) * QDim + d]) *
                               ck_tile::type_convert<float>(
                                   k[((k_start + col) * kv_heads + kh) * QDim + d]);
                    scores[col] = dot * a.scale_s;

                    maximum = std::max(maximum, scores[col]);
                }
                if constexpr(!Mask)
                    if(options.input_pattern == InputPattern::Rescaling && klen > 2 * Test::N)
                    {
                        // Exceed both the first-score +8 initial base and the
                        // subsequent +8 update threshold (scores here use exp).
                        const double first_max =
                            *std::max_element(scores.begin(), scores.begin() + Test::N);
                        EXPECT_GT(maximum - first_max, 16 * std::log(2.0));
                    }
                double sum = 0;
                std::vector<double> expected(V, 0);
                if(std::isfinite(maximum))
                    for(int col = 0; col < klen; ++col)
                    {
                        const double weight = std::exp(scores[col] - maximum);
                        sum += weight;
                        for(int d = 0; d < V; ++d)
                            expected[d] +=
                                weight * ck_tile::type_convert<float>(
                                             v[((k_start + col) * kv_heads + kh) * V + d]);
                    }
                for(int d = 0; d < V; ++d)
                {
                    const double actual = ck_tile::type_convert<float>(
                        o[output_offset + b * output_batch_stride + row * output_stride +
                          head * output_head_stride + d]);
                    // P and O are rounded to the input dtype (7 BF16 fraction bits).
                    // The dominant late V values have magnitude <1, allowing 1/64
                    // error. Dense early V=32 amplifies a missing output rescale;
                    // its correct contribution after the logit jump is negligible.
                    const double expected_value = sum ? expected[d] / sum : 0;
                    const double tolerance =
                        options.fixed_tolerance ? 0.01 * (1 + std::abs(expected_value)) : 1.0 / 64;
                    EXPECT_NEAR(actual, expected_value, tolerance)
                        << "b=" << b << " h=" << head << " q=" << row << " d=" << d;
                }
            }
    }
}

#if defined(CK_TILE_TEST_CR_NUMERICS)
TEST_F(CrForward, RepeatedCausalAndWindow)
{
    ForwardTestOptions options;
    options.input_pattern = InputPattern::Random;
    options.num_heads     = 16;
    options.repeats       = 512;
    for(int left : {-1, 2047})
    {
        CheckForward<true, 128>(4096, 4096, 1, 2, left, options);
        CheckForward<true, 128, false, 8>(1024, 1024, 1, 2, left, options);
    }
}

#elif defined(CK_TILE_TEST_CR_LONG)
TEST_F(CrForward, Wide16384Dense)
{
    ForwardTestOptions options;
    options.input_pattern = InputPattern::ValueTiles;
    CheckForward<false, 256, false, 32, 128>(16384, 16384, 8, 0, -1, options);
}
TEST_F(CrForward, Wide32768Dense)
{
    ForwardTestOptions options;
    options.input_pattern = InputPattern::ValueTiles;
    CheckForward<false, 256, false, 32, 128>(32768, 32768, 8, 0, -1, options);
}
#else
// Exercise the output descriptor independently of attention: incorrect iteration
// units, row counts or LDS pitches must corrupt either the values or the canaries.
template <int Width, int Pitch>
__global__ void StoreRows(uint16_t* output, int rows, int stride)
{
    __shared__ __align__(16) uint16_t lds[64 * Pitch];
    const int wave = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    for(int i = lane; i < 16 * Pitch; i += 32)
    {
        const int row          = wave * 16 + i / Pitch;
        const int col          = i % Pitch;
        lds[row * Pitch + col] = col < Width ? uint16_t(row * Width + col + 1) : 0xbeef;
    }
    if(wave * 16 < rows)
        ck_tile::detail::fmha_cr::store_strided<16, Width, Pitch>(lds + wave * 16 * Pitch,
                                                                  output +
                                                                      int64_t(wave * 16) * stride,
                                                                  rows - wave * 16,
                                                                  uint32_t(stride));
    ck_tile::detail::fmha_cr::wait();
}

template <int Width, int Pitch>
void CheckStoreRows()
{
    constexpr int Guard = 32;
    for(int stride : {Width, Width + 32, 65544})
    {
        std::vector<uint16_t> output(64 * stride + 2 * Guard);
        ck_tile::DeviceMem device(output.size() * sizeof(uint16_t));
        // Include empty fragments and tails at every wave boundary. The wide
        // stride also detects accidental truncation to a 16-bit TDM increment.
        for(int rows : {0, 1, 15, 16, 17, 31, 32, 47, 48, 63, 64})
        {
            SCOPED_TRACE(::testing::Message() << "width=" << Width << " pitch=" << Pitch
                                              << " stride=" << stride << " rows=" << rows);
            std::fill(output.begin(), output.end(), uint16_t{0xcdcd});
            device.ToDevice(output.data());
            hipLaunchKernelGGL((StoreRows<Width, Pitch>),
                               dim3(1),
                               dim3(128),
                               0,
                               nullptr,
                               static_cast<uint16_t*>(device.GetDeviceBuffer()) + Guard,
                               rows,
                               stride);
            ASSERT_EQ(hipGetLastError(), hipSuccess);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            device.FromDevice(output.data());
            for(std::size_t i = 0; i < output.size(); ++i)
            {
                uint16_t expected = 0xcdcd;
                if(i >= Guard && i < output.size() - Guard)
                {
                    const auto row = (i - Guard) / stride;
                    const auto col = (i - Guard) % stride;
                    if(row < std::size_t(rows) && col < Width)
                        expected = uint16_t(row * Width + col + 1);
                }
                ASSERT_EQ(output[i], expected) << "element=" << i;
            }
        }
    }
}

TEST_F(CrForward, TdmOutputPitchAndTail) { CheckStoreRows<128, 136>(); }

TEST_F(CrForward, WideDenseStages)
{
    ForwardTestOptions options;
    options.num_heads              = 1;
    options.repeats                = 4;
    options.fixed_tolerance        = true;
    options.check_all_rows         = true;
    options.default_compact_tuning = true;
    for(auto pattern : {InputPattern::Random, InputPattern::Outlier, InputPattern::Rescaling})
    {
        options.input_pattern = pattern;
        for(int tiles : {1, 2, 3, 4, 5, 19})
            CheckForward<false, 256, false, 1, 128>(512, tiles * 128, 1, 0, -1, options);
        options.num_heads = 4;
        CheckForward<false, 256, false, 2, 128>(512, 640, 4, 0, -1, options);
        options.num_heads = 8;
        CheckForward<false, 256, false, 2, 128>(512, 640, 2, 0, -1, options);
        options.num_heads = 1;
    }
}

TEST_F(CrForward, CompactTraversalAndRescaling)
{
    ForwardTestOptions repeated;
    repeated.repeats = 2;
    CheckForward<false, 128, false, 32>(512, 512, 8, 1, -1, repeated);
    CheckForward<true, 128, false, 32>(512, 512, 8);
    // Exercise causal peeling with different batch and sequence lengths.
    CheckForward<true, 128, false, 64>(512, 512, 8);
    CheckForward<true, 128, false, 4>(1024, 2048, 8);
    CheckForward<false, 128, false>(512, 512, 8);
    CheckForward<false, 128, false>(1024, 2048, 8);
    ForwardTestOptions unrolled;
    unrolled.num_heads              = 1;
    unrolled.repeats                = 2;
    unrolled.fixed_tolerance        = true;
    unrolled.check_all_rows         = true;
    unrolled.default_compact_tuning = true;
    for(auto pattern : {InputPattern::Random, InputPattern::Rescaling})
    {
        unrolled.input_pattern = pattern;
        CheckForward<false, 128, false, 1>(2176, 2432, 1, 0, -1, unrolled);
    }
    CheckForward<false>(640, 640, 8);
    CheckForward<true>(256, 512, 8);
    CheckForward<true>(512, 256, 8, 1);
    // Bottom-right Q > K includes fully masked query tiles.
    CheckForward<true>(512, 256, 8, 2);
    CheckForward<false>(2048, 1024, 8);
}
TEST_F(CrForward, GqaAndSlidingWindow)
{
    CheckForward<true, 128>(256, 128, 1, 2, 15);
    ForwardTestOptions strided;
    strided.input_padding     = 1;
    strided.input_offset      = 1;
    strided.output_padding    = 8;
    strided.output_offset     = 8;
    strided.output_head_major = true;
    CheckForward<true, 128>(256, 128, 1, 2, 15, strided);
}
struct UnsupportedTuningSelection
{
    template <typename Args, typename Visitor>
    static float VisitKernels(const Args&, Visitor&& visitor)
    {
        using Kernel = Model<false, false>::CompactKernel;
        return visitor(typename Kernel::WithTuning<ck_tile::FmhaTdmCrTuning<512>>{});
    }
};

TEST(CrArgumentContract, FixedTuningAndCompactLayout)
{
    using Kernel = Model<false, false>::CompactKernel;
    static_assert(std::is_same_v<Kernel::Kargs, ck_tile::detail::fmha_cr::Arguments>);
    static_assert(sizeof(Kernel::Kargs) == 64);
    using Static = Kernel::WithTuning<ck_tile::FmhaTdmCrTuning<512>>;
    using Tiles  = Kernel::WithTuning<ck_tile::FmhaTdmCrTileTuning<4>>;
    alignas(16) float storage[4]{};
    Kernel::Kargs a{storage, storage, storage, storage, nullptr, 32, 8, 512, 512, 0.5f};
    EXPECT_EQ(Static::IsSupportedArgument(a),
              ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0);
    EXPECT_EQ(Tiles::IsSupportedArgument(a),
              ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0);
    a.batch = 1;
    EXPECT_FALSE(Static::IsSupportedArgument(a));
    EXPECT_EQ(Tiles::IsSupportedArgument(a),
              ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0);
    a.heads = 4;
    EXPECT_FALSE(Tiles::IsSupportedArgument(a));
    a.heads = std::numeric_limits<int>::max();
    EXPECT_FALSE(Kernel::IsSupportedArgument(a));
    a.heads = 8;
    a.sk    = 513;
    EXPECT_FALSE(Kernel::IsSupportedArgument(a));
    // Even if a selector chooses an incompatible tuning, the common launcher
    // must reject it in Release builds before touching these small host buffers.
    fmha_fwd_args input{};
    input.q_ptr = input.k_ptr = input.v_ptr = storage;
    input.o_ptr                             = storage;
    input.batch                             = 1; // The fixed tuning requires B32.
    input.nhead_q                           = 8;
    input.seqlen_q = input.seqlen_k = 512;
    input.scale_s                   = 0.5f;
    EXPECT_EQ((FmhaFwdLaunch<UnsupportedTuningSelection, ck_tile::gfx125_t>::Run(
                  ck_tile::stream_config{nullptr, false}, input)),
              -1.0f);
}

TEST(CrArgumentContract, SharedPreparationPreservesWideStrides)
{
    using Definition = Model<true>;
    using Kernel     = Definition::Kernel;
    static_assert(std::is_same_v<Kernel, Kernel::WithTuning<ck_tile::FmhaTdmCrTuning<>>>);
    using Reference =
        ck_tile::FmhaFwdKernel<ck_tile::BlockFmhaPipelineQRKSVSTdm<typename Definition::Problem>,
                               typename Definition::Epilogue>;
    static_assert(std::is_same_v<decltype(std::declval<typename Reference::Kargs>().nhead_stride_q),
                                 ck_tile::index_t>);

    alignas(16) float storage[4]{};
    // The typed kernel API permits large tensor offsets independently of the
    // example API's index_t fields. No device allocation or launch is needed.
    struct WideInput : ck_tile::detail::FmhaFwdCrInput
    {
        int head_start       = 0;
        int num_head_q_total = 0;
    };
    WideInput input{};
    input.q_ptr = input.k_ptr = input.v_ptr = storage;
    input.o_ptr                             = storage;
    input.batch                             = 2;
    input.nhead_q                           = 4;
    input.nhead_k                           = 2;
    input.hdim_q = input.hdim_v = 128;
    input.seqlen_q = input.max_seqlen_q = 128;
    input.seqlen_k                      = 256;
    input.mask_type                     = 1;
    input.window_size_left              = -1;
    input.window_size_right             = 0;
    input.scale_s                       = 0.25f;
    constexpr int64_t stride            = (int64_t{1} << 33) + 128;
    input.nhead_stride_q = input.nhead_stride_k = input.nhead_stride_v = input.nhead_stride_o =
        stride;
    input.batch_stride_q = input.batch_stride_k = input.batch_stride_v = input.batch_stride_o =
        4 * stride;
    auto args = Kernel::MakeKargs(input);
    EXPECT_EQ(args.nhead_stride_q, stride);
    EXPECT_EQ(args.batch_stride_o, 4 * stride);
    EXPECT_FLOAT_EQ(args.scale_s, input.scale_s);
    EXPECT_EQ(Kernel::IsSupportedArgument(args),
              ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0);
    EXPECT_EQ(Kernel::IsSupportedInput(input),
              ck_tile::get_device_name().compare(0, 7, "gfx1250") == 0);
    for(float scale : {-0.125f, 0.f})
    {
        auto invalid    = input;
        invalid.scale_s = scale;
        EXPECT_FALSE(Kernel::IsSupportedInput(invalid));
        EXPECT_FALSE(Kernel::IsSupportedArgument(Kernel::MakeKargs(invalid)));
    }
    auto invalid  = input;
    invalid.o_ptr = static_cast<char*>(input.o_ptr) + 2;
    EXPECT_FALSE(Kernel::IsSupportedInput(invalid));
    EXPECT_FALSE(Kernel::IsSupportedArgument(Kernel::MakeKargs(invalid)));
    input.max_seqlen_q = input.seqlen_q + 128;
    EXPECT_FALSE(Kernel::IsSupportedInput(input));
    input.max_seqlen_q = input.seqlen_q - 1;
    EXPECT_FALSE(Kernel::IsSupportedInput(input));
    input.max_seqlen_q = input.seqlen_q;
    input.head_start   = 1;
    EXPECT_FALSE(Kernel::IsSupportedInput(input));
    EXPECT_FALSE(Kernel::IsSupportedArgument(Kernel::MakeKargs(input)));
}

#endif

} // namespace
