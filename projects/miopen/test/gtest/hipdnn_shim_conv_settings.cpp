// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Parity tests for convolution attributes (deterministic mode, fp16 alt impl, fp8 rounding mode,
// math type) and fp8/bfp8 convolution.

#include "hipdnn_shim_helpers.hpp"
#include "f8_cast_util.hpp"

#include <miopen/target_properties.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using namespace hipdnn_shim_test;

namespace {

std::string DirectionName(Direction direction)
{
    switch(direction)
    {
    case Direction::Forward: return "fwd";
    case Direction::BackwardData: return "bwd-data";
    case Direction::BackwardWeights: return "bwd-weights";
    }
    return "unknown";
}

std::string CaseName(const std::string& prefix, Direction direction)
{
    return prefix + "-" + DirectionName(direction);
}

template <class T>
std::tuple<tensor<T>, tensor<T>, tensor<T>>
MakeDirectionArgs(Direction direction, const tensor<T>& x, const tensor<T>& w, const tensor<T>& y)
{
    return {direction == Direction::BackwardData ? tensor<T>{x.desc} : x,
            direction == Direction::BackwardWeights ? tensor<T>{w.desc} : w,
            direction == Direction::Forward ? tensor<T>{y.desc} : y};
}

template <class T>
void CheckDirectionMatchesCpu(Direction direction,
                              const tensor<T>& x,
                              const tensor<T>& w,
                              const tensor<T>& y,
                              const ConvGeometry& geometry = {})
{
    switch(direction)
    {
    case Direction::Forward: CheckMatchesCpuReference(x, w, y, geometry); break;
    case Direction::BackwardData: CheckMatchesCpuBackwardData(x, w, y, geometry); break;
    case Direction::BackwardWeights: CheckMatchesCpuBackwardWeights(x, w, y, geometry); break;
    }
}

void RunDeterministicRepeats(Direction direction,
                             const tensor<float>& x,
                             const tensor<float>& w,
                             const tensor<float>& y,
                             miopenConvolutionDescriptor_t conv)
{
    constexpr int kRepeats = 5;
    std::vector<float> first;
    for(int run = 0; run < kRepeats; ++run)
    {
        auto [x_arg, w_arg, y_arg] = MakeDirectionArgs(direction, x, w, y);
        const auto result          = FindAndRun(direction, conv, x_arg, w_arg, y_arg);
        ASSERT_NO_FATAL_FAILURE(AssertServed(result));

        const std::vector<float>& got = direction == Direction::Forward        ? y_arg.data
                                        : direction == Direction::BackwardData ? x_arg.data
                                                                               : w_arg.data;
        if(run == 0)
        {
            CheckDirectionMatchesCpu(direction, x_arg, w_arg, y_arg);
            first = got;
        }
        else
        {
            EXPECT_EQ(got, first) << DirectionName(direction) << " repeat " << run
                                  << " differed from run 0";
        }
    }
}

// Restores the process-wide host FP8 exponent bias so tests after this one are unaffected.
struct HostFp8BiasGuard
{
    bool saved = miopen_f8::get_hip_f8_ieee_exponent_bias();
    ~HostFp8BiasGuard() { miopen_f8::set_hip_f8_ieee_exponent_bias(saved); }
};

template <class T>
tensor<T> MakeFp8Tensor(const std::vector<std::size_t>& lengths, std::size_t phase)
{
    static constexpr std::array<float, 4> kValues = {0.0f, 0.25f, 0.5f, 1.0f};
    tensor<T> t{lengths};
    for(std::size_t i = 0; i < t.data.size(); ++i)
        t.data[i] = static_cast<T>(kValues[(i + phase) % kValues.size()]);
    return t;
}

template <class T>
bool CheckFp8AgainstCpu(Direction direction,
                        const tensor<T>& x,
                        const tensor<T>& w,
                        const tensor<T>& y,
                        const tensor<T>& got,
                        const ConvGeometry& geometry)
{
    using CastFn = std::conditional_t<std::is_same_v<T, float8_fnuz>, Fp8Cast<T, T>, Bf8Cast<T, T>>;
    CastFn cast_fn{0, false};

    tensor<T> ref{got.desc};
    switch(direction)
    {
    case Direction::Forward:
        cpu_convolution_forward<T, T, T, decltype(geometry.pads), float, CastFn, CastFn>(
            geometry.pads.size(),
            x,
            w,
            ref,
            geometry.pads,
            geometry.strides,
            geometry.dilations,
            geometry.groups,
            cast_fn,
            cast_fn);
        break;
    case Direction::BackwardData:
        cpu_convolution_backward_data<T, T, T, decltype(geometry.pads), float, CastFn, CastFn>(
            geometry.pads.size(),
            ref,
            w,
            y,
            geometry.pads,
            geometry.strides,
            geometry.dilations,
            geometry.groups,
            cast_fn,
            cast_fn);
        break;
    case Direction::BackwardWeights:
        cpu_convolution_backward_weight<T, T, T, decltype(geometry.pads), float, CastFn, CastFn>(
            geometry.pads.size(),
            x,
            ref,
            y,
            geometry.pads,
            geometry.strides,
            geometry.dilations,
            geometry.groups,
            cast_fn,
            cast_fn);
        break;
    }

    // 1 ULP in T (0.125 for FP8 E4M3, 0.25 for BFP8 E5M2); Tolerance<T>() multiplies by 80,
    // which would exceed 1000% relative error for 8-bit floats.
    const double threshold = static_cast<double>(std::numeric_limits<T>::epsilon());
    const auto not_finite  = [](const T& value) { return value.is_nan() || value.is_inf(); };
    const bool ok          = !miopen::range_zero(ref) && !miopen::range_zero(got) &&
                    miopen::range_distance(ref) == miopen::range_distance(got) &&
                    std::none_of(ref.data.begin(), ref.data.end(), not_finite) &&
                    std::none_of(got.data.begin(), got.data.end(), not_finite) &&
                    miopen::rms_range(ref, got) < threshold;
    return ok;
}

template <class T>
void RunFp8Parity(const std::string& type_name)
{
    const HostFp8BiasGuard bias_guard;
    miopen_f8::set_hip_f8_ieee_exponent_bias(
        miopen::UsesIeeeExponentBias(get_handle().GetDeviceName()));

    const ConvGeometry geometry;
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));

    tensor<T> x = MakeFp8Tensor<T>({2, 4, 8, 8}, 0);
    tensor<T> w = MakeFp8Tensor<T>({4, 4, 3, 3}, 1);
    std::vector<std::size_t> y_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, y_lengths));
    const tensor<T> y = MakeFp8Tensor<T>(y_lengths, 2);

    for(const auto direction : kAllDirections)
    {
        const std::string case_name = CaseName(type_name, direction);
        SCOPED_TRACE(case_name);

        auto [x_arg, w_arg, y_arg] = MakeDirectionArgs(direction, x, w, y);
        const auto result          = FindAndRun(direction, conv.handle, x_arg, w_arg, y_arg);
        const bool served          = RecordGapOutcome(case_name, result, nullptr, true);
        if(!served)
        {
            if(ForwardingEnabled())
            {
                EXPECT_EQ(result.status, miopenStatusUnsupportedOp) << result.logged;
                for(const char* check_reason :
                    {"has no hipDNN convolution", "not forwarded to hipDNN"})
                {
                    EXPECT_EQ(result.logged.find(check_reason), std::string::npos)
                        << "fp8 was refused up front instead of translated: " << result.logged;
                }
            }
            continue;
        }

        const tensor<T>& got = direction == Direction::Forward        ? y_arg
                               : direction == Direction::BackwardData ? x_arg
                                                                      : w_arg;
        const bool correct   = CheckFp8AgainstCpu(direction, x, w, y, got, geometry);
        RecordCorrect(case_name, correct);
        EXPECT_TRUE(correct) << case_name << ": fp8 output did not match CPU reference";
    }
}

template <class T>
void RunAttributeGapCases(const std::string& case_prefix,
                          miopenConvolutionAttrib_t attribute,
                          int value,
                          const char* decline_reason,
                          const std::vector<Direction>& directions,
                          std::uint64_t max_value)
{
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    ASSERT_EQ(miopenSetConvolutionAttribute(conv.handle, attribute, value), miopenStatusSuccess);

    tensor<T> x = MakeFilled<T>(miopenTensorNCHW, {2, 4, 8, 8}, {}, max_value);
    tensor<T> w = MakeFilled<T>(miopenTensorNCHW, {4, 4, 3, 3}, {}, max_value);
    std::vector<std::size_t> y_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, y_lengths));
    const tensor<T> y = MakeFilled<T>(miopenTensorNCHW, y_lengths, {}, max_value);

    for(const auto direction : directions)
    {
        const std::string case_name = CaseName(case_prefix, direction);
        SCOPED_TRACE(case_name);

        auto [x_arg, w_arg, y_arg] = MakeDirectionArgs(direction, x, w, y);
        const auto result          = FindAndRun(direction, conv.handle, x_arg, w_arg, y_arg);
        if(!RecordGapOutcome(case_name, result, decline_reason))
            continue;
        CheckDirectionMatchesCpu(direction, x_arg, w_arg, y_arg);
    }
}

} // namespace

TEST(GPU_HipdnnShimConvDeterministic_FP32, MatchesCpuReferenceAndRepeatsBitIdentically)
{
    tensor<float> x = MakeInput();
    tensor<float> w = MakeWeights();

    OwnedConvDescriptor default_conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(default_conv));
    std::vector<std::size_t> y_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(default_conv.handle, x, w, y_lengths));
    tensor<float> y = MakeFilled<float>(miopenTensorNCHW, y_lengths, {}, 13);

    OwnedConvDescriptor det_conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(det_conv));
    ASSERT_EQ(
        miopenSetConvolutionAttribute(det_conv.handle, MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 1),
        miopenStatusSuccess);

    for(const auto direction : kAllDirections)
    {
        SCOPED_TRACE(DirectionName(direction));

        // Run default mode first on the same handle and shape so a plan cache that omitted
        // deterministic from its key would reuse the non-deterministic plan below.
        auto [x_def, w_def, y_def] = MakeDirectionArgs(direction, x, w, y);
        const auto def_result = FindAndRun(direction, default_conv.handle, x_def, w_def, y_def);
        ASSERT_NO_FATAL_FAILURE(AssertServed(def_result));
        CheckDirectionMatchesCpu(direction, x_def, w_def, y_def);

        ASSERT_NO_FATAL_FAILURE(RunDeterministicRepeats(direction, x, w, y, det_conv.handle));
    }
}

TEST(GPU_HipdnnShimConvDeterministicFused_FP16, FusedForwardMatchesCpuReference)
{
    using FusedType = half_float::half;

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    const ConvGeometry geometry{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    OwnedConvDescriptor default_conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(default_conv, miopenConvolution, geometry));
    OwnedConvDescriptor det_conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(det_conv, miopenConvolution, geometry));
    ASSERT_EQ(
        miopenSetConvolutionAttribute(det_conv.handle, MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 1),
        miopenStatusSuccess);

    auto gen = [](auto...) { return static_cast<FusedType>(prng::gen_A_to_B(-4, 5)); };
    tensor<FusedType> x{miopenTensorNDHWC, std::vector<std::size_t>{1, 4, 14, 11, 1}};
    x.generate(gen);
    tensor<FusedType> w{miopenTensorNDHWC, std::vector<std::size_t>{4, 4, 3, 3, 3}};
    w.generate(gen);

    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(det_conv.handle, x, w, out_lengths));
    tensor<FusedType> y{miopenTensorNDHWC, out_lengths};
    tensor<FusedType> z{miopenTensorNDHWC, out_lengths};
    tensor<FusedType> bias{miopenTensorNDHWC,
                           std::vector<std::size_t>{1, 4, 1, 1, 1},
                           std::vector<std::size_t>{1, 1, 1, 1, 1}};
    bias.generate(gen);

    OwnedActivationDescriptor activation;
    ASSERT_EQ(miopenCreateActivationDescriptor(&activation.handle), miopenStatusSuccess);
    ASSERT_EQ(miopenSetActivationDescriptor(activation.handle, miopenActivationRELU, 0.0, 0.0, 0.0),
              miopenStatusSuccess);

    auto x_dev    = handle_deref.Write(x.data);
    auto w_dev    = handle_deref.Write(w.data);
    auto bias_dev = handle_deref.Write(bias.data);
    auto y_dev    = handle_deref.Write(y.data);
    auto z_dev    = handle_deref.Write(z.data);

    const auto run_fused = [&](miopenConvolutionDescriptor_t conv) {
        return CaptureCall([&] {
            return miopenConvolutionBiasActivationForward(handle,
                                                          &kOne,
                                                          &x.desc,
                                                          x_dev.get(),
                                                          &w.desc,
                                                          w_dev.get(),
                                                          conv,
                                                          miopenConvolutionFwdAlgoImplicitGEMM,
                                                          nullptr,
                                                          0ull,
                                                          &kZero,
                                                          &z.desc,
                                                          z_dev.get(),
                                                          &bias.desc,
                                                          bias_dev.get(),
                                                          activation.handle,
                                                          &y.desc,
                                                          y_dev.get());
        });
    };

    // Prime the handle's plan cache with default mode on the same shape. On architectures that
    // serve non-deterministic 3D fused conv (such as gfx942 and gfx950), omitting deterministic
    // from MakePlanKey would reuse that cached plan and serve the deterministic call below instead
    // of declining it.
    const auto warmup = run_fused(default_conv.handle);
    EXPECT_TRUE(warmup.status == miopenStatusSuccess || warmup.status == miopenStatusUnsupportedOp)
        << warmup.message << '\n'
        << warmup.logged;
    y_dev = handle_deref.Write(std::vector<FusedType>(y.data.size(), FusedType(0)));

    const auto result = run_fused(det_conv.handle);
    if(!RecordGapOutcome("3d-ndhwc-deterministic", result))
        return;

    y.data = handle_deref.Read<FusedType>(y_dev, y.data.size());
    tensor<FusedType> ref_y{y.desc};
    cpu_convolution_forward(geometry.pads.size(),
                            x,
                            w,
                            ref_y,
                            geometry.pads,
                            geometry.strides,
                            geometry.dilations,
                            geometry.groups);
    ref_y.par_for_each([&](auto n, auto k, auto... spatial) {
        auto& value = ref_y(n, k, spatial...);
        const auto biased =
            static_cast<FusedType>(static_cast<float>(value) + static_cast<float>(bias.data[k]));
        value = std::max(FusedType(0), biased);
    });
    CheckWithinTolerance(ref_y, y, "deterministic fused bias+activation result");

    const auto first = y.data;
    y_dev            = handle_deref.Write(std::vector<FusedType>(y.data.size(), FusedType(0)));
    const auto again = run_fused(det_conv.handle);
    ASSERT_EQ(again.status, miopenStatusSuccess) << again.message << '\n' << again.logged;
    y.data = handle_deref.Read<FusedType>(y_dev, y.data.size());
    EXPECT_EQ(y.data, first) << "deterministic fused repeat differed from first run";
}

TEST(GPU_HipdnnShimConvAttributes_FP32, NonDefaultAttributesMatchOrDecline)
{
    ASSERT_NO_FATAL_FAILURE(
        RunAttributeGapCases<float>("fp16-alt-0",
                                    MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
                                    0,
                                    "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL",
                                    {Direction::Forward},
                                    17));
    ASSERT_NO_FATAL_FAILURE(
        RunAttributeGapCases<float>("fp16-alt-1",
                                    MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
                                    1,
                                    "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL",
                                    {Direction::Forward},
                                    17));
    ASSERT_NO_FATAL_FAILURE(RunAttributeGapCases<float>(
        "fp8-rounding-standard",
        MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE,
        miopenF8RoundingModeStandard,
        "non-default MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE",
        {Direction::Forward, Direction::BackwardData, Direction::BackwardWeights},
        17));

    OwnedConvDescriptor math_conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(math_conv));
    ASSERT_EQ(miopenSetConvolutionAttribute(
                  math_conv.handle, MIOPEN_CONVOLUTION_ATTRIB_MATH_TYPE, miopenMathDefault),
              miopenStatusSuccess);

    tensor<float> x = MakeInput();
    tensor<float> w = MakeWeights();
    std::vector<std::size_t> y_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(math_conv.handle, x, w, y_lengths));
    const tensor<float> y = MakeFilled<float>(miopenTensorNCHW, y_lengths, {}, 13);

    for(const auto direction : kAllDirections)
    {
        const std::string case_name = CaseName("math-default", direction);
        SCOPED_TRACE(case_name);
        auto [x_arg, w_arg, y_arg] = MakeDirectionArgs(direction, x, w, y);
        const auto result          = FindAndRun(direction, math_conv.handle, x_arg, w_arg, y_arg);
        ASSERT_NO_FATAL_FAILURE(AssertServed(result));
        CheckDirectionMatchesCpu(direction, x_arg, w_arg, y_arg);
    }
}

TEST(GPU_HipdnnShimConvAttributes_FP16, Fp16AltImplMatchOrDecline)
{
    // Test the non-default flip for each direction on gfx90a, where -1 defaults to alt off on
    // forward and alt on for backward data and backward weights.
    ASSERT_NO_FATAL_FAILURE(RunAttributeGapCases<half_float::half>(
        "fp16-alt-1",
        MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
        1,
        "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL",
        {Direction::Forward},
        5));
    ASSERT_NO_FATAL_FAILURE(RunAttributeGapCases<half_float::half>(
        "fp16-alt-0",
        MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
        0,
        "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL",
        {Direction::BackwardData, Direction::BackwardWeights},
        5));
}

TEST(GPU_HipdnnShimConvFp8_FP8, MatchesCpuReferenceWhenServed)
{
    ASSERT_NO_FATAL_FAILURE(RunFp8Parity<float8_fnuz>("fp8"));
}

TEST(GPU_HipdnnShimConvFp8_BFP8, MatchesCpuReferenceWhenServed)
{
    ASSERT_NO_FATAL_FAILURE(RunFp8Parity<bfloat8_fnuz>("bf8"));
}
