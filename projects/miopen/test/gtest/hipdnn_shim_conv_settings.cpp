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

template <class T>
void RunSingleDirection(Direction direction,
                        miopenHandle_t handle,
                        miopenConvolutionDescriptor_t conv,
                        tensor<T>& x,
                        tensor<T>& w,
                        tensor<T>& y,
                        miopen::Allocator::ManageDataPtr& x_dev,
                        miopen::Allocator::ManageDataPtr& w_dev,
                        miopen::Allocator::ManageDataPtr& y_dev,
                        const miopenConvAlgoPerf_t& perf,
                        Workspace& wspace)
{
    auto& handle_deref = get_handle();
    CallResult result;
    switch(direction)
    {
    case Direction::Forward:
        y_dev  = handle_deref.Write(std::vector<T>(y.data.size(), T(0)));
        result = CaptureCall([&] {
            return miopenConvolutionForward(handle,
                                            &kOne,
                                            &x.desc,
                                            x_dev.get(),
                                            &w.desc,
                                            w_dev.get(),
                                            conv,
                                            perf.fwd_algo,
                                            &kZero,
                                            &y.desc,
                                            y_dev.get(),
                                            wspace.ptr(),
                                            wspace.size());
        });
        ASSERT_EQ(result.status, miopenStatusSuccess) << result.message << '\n' << result.logged;
        y.data = handle_deref.Read<T>(y_dev, y.data.size());
        break;
    case Direction::BackwardData:
        x_dev  = handle_deref.Write(std::vector<T>(x.data.size(), T(0)));
        result = CaptureCall([&] {
            return miopenConvolutionBackwardData(handle,
                                                 &kOne,
                                                 &y.desc,
                                                 y_dev.get(),
                                                 &w.desc,
                                                 w_dev.get(),
                                                 conv,
                                                 perf.bwd_data_algo,
                                                 &kZero,
                                                 &x.desc,
                                                 x_dev.get(),
                                                 wspace.ptr(),
                                                 wspace.size());
        });
        ASSERT_EQ(result.status, miopenStatusSuccess) << result.message << '\n' << result.logged;
        x.data = handle_deref.Read<T>(x_dev, x.data.size());
        break;
    case Direction::BackwardWeights:
        w_dev  = handle_deref.Write(std::vector<T>(w.data.size(), T(0)));
        result = CaptureCall([&] {
            return miopenConvolutionBackwardWeights(handle,
                                                    &kOne,
                                                    &y.desc,
                                                    y_dev.get(),
                                                    &x.desc,
                                                    x_dev.get(),
                                                    conv,
                                                    perf.bwd_weights_algo,
                                                    &kZero,
                                                    &w.desc,
                                                    w_dev.get(),
                                                    wspace.ptr(),
                                                    wspace.size());
        });
        ASSERT_EQ(result.status, miopenStatusSuccess) << result.message << '\n' << result.logged;
        w.data = handle_deref.Read<T>(w_dev, w.data.size());
        break;
    }
}

void RunDeterministicRepeats(Direction direction,
                             const tensor<float>& x_init,
                             const tensor<float>& w_init,
                             const tensor<float>& y_init,
                             miopenConvolutionDescriptor_t conv)
{
    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    tensor<float> x = x_init;
    tensor<float> w = w_init;
    tensor<float> y = y_init;

    auto x_dev = handle_deref.Write(x.data);
    auto w_dev = handle_deref.Write(w.data);
    auto y_dev = handle_deref.Write(y.data);

    std::size_t workspace_size = 0;
    int algo_count             = 0;
    miopenConvAlgoPerf_t perf{};
    Workspace wspace;

    switch(direction)
    {
    case Direction::Forward:
        ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                      handle, &w.desc, &x.desc, conv, &y.desc, &workspace_size),
                  miopenStatusSuccess);
        wspace.resize(workspace_size);
        ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                        &x.desc,
                                                        x_dev.get(),
                                                        &w.desc,
                                                        w_dev.get(),
                                                        conv,
                                                        &y.desc,
                                                        y_dev.get(),
                                                        1,
                                                        &algo_count,
                                                        &perf,
                                                        wspace.ptr(),
                                                        wspace.size(),
                                                        false),
                  miopenStatusSuccess);
        break;
    case Direction::BackwardData:
        ASSERT_EQ(miopenConvolutionBackwardDataGetWorkSpaceSize(
                      handle, &y.desc, &w.desc, conv, &x.desc, &workspace_size),
                  miopenStatusSuccess);
        wspace.resize(workspace_size);
        ASSERT_EQ(miopenFindConvolutionBackwardDataAlgorithm(handle,
                                                             &y.desc,
                                                             y_dev.get(),
                                                             &w.desc,
                                                             w_dev.get(),
                                                             conv,
                                                             &x.desc,
                                                             x_dev.get(),
                                                             1,
                                                             &algo_count,
                                                             &perf,
                                                             wspace.ptr(),
                                                             wspace.size(),
                                                             false),
                  miopenStatusSuccess);
        break;
    case Direction::BackwardWeights:
        ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                      handle, &y.desc, &x.desc, conv, &w.desc, &workspace_size),
                  miopenStatusSuccess);
        wspace.resize(workspace_size);
        ASSERT_EQ(miopenFindConvolutionBackwardWeightsAlgorithm(handle,
                                                                &y.desc,
                                                                y_dev.get(),
                                                                &x.desc,
                                                                x_dev.get(),
                                                                conv,
                                                                &w.desc,
                                                                w_dev.get(),
                                                                1,
                                                                &algo_count,
                                                                &perf,
                                                                wspace.ptr(),
                                                                wspace.size(),
                                                                false),
                  miopenStatusSuccess);
        break;
    }
    ASSERT_GT(algo_count, 0);
    wspace.resize(std::max(workspace_size, perf.memory));

    constexpr int kRepeats = 5;
    std::vector<float> first;
    for(int run = 0; run < kRepeats; ++run)
    {
        ASSERT_NO_FATAL_FAILURE(RunSingleDirection(
            direction, handle, conv, x, w, y, x_dev, w_dev, y_dev, perf, wspace));
        const std::vector<float>& got = direction == Direction::Forward        ? y.data
                                        : direction == Direction::BackwardData ? x.data
                                                                               : w.data;
        if(run == 0)
        {
            CheckDirectionMatchesCpu(direction, x, w, y);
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

        tensor<T> x_arg = direction == Direction::BackwardData ? tensor<T>{x.desc} : x;
        tensor<T> w_arg = direction == Direction::BackwardWeights ? tensor<T>{w.desc} : w;
        tensor<T> y_arg = direction == Direction::Forward ? tensor<T>{y.desc} : y;

        const auto result = FindAndRun(direction, conv.handle, x_arg, w_arg, y_arg);
        const bool served = RecordGapOutcome(case_name, result, nullptr, true);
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

        tensor<T> x_arg = direction == Direction::BackwardData ? tensor<T>{x.desc} : x;
        tensor<T> w_arg = direction == Direction::BackwardWeights ? tensor<T>{w.desc} : w;
        tensor<T> y_arg = direction == Direction::Forward ? tensor<T>{y.desc} : y;

        const auto result = FindAndRun(direction, conv.handle, x_arg, w_arg, y_arg);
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
        tensor<float> x_def   = direction == Direction::BackwardData ? tensor<float>{x.desc} : x;
        tensor<float> w_def   = direction == Direction::BackwardWeights ? tensor<float>{w.desc} : w;
        tensor<float> y_def   = direction == Direction::Forward ? tensor<float>{y.desc} : y;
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
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
    ASSERT_EQ(
        miopenSetConvolutionAttribute(conv.handle, MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 1),
        miopenStatusSuccess);

    auto gen = [](auto...) { return static_cast<FusedType>(prng::gen_A_to_B(-4, 5)); };
    tensor<FusedType> x{miopenTensorNDHWC, std::vector<std::size_t>{1, 4, 14, 11, 1}};
    x.generate(gen);
    tensor<FusedType> w{miopenTensorNDHWC, std::vector<std::size_t>{4, 4, 3, 3, 3}};
    w.generate(gen);

    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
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

    const auto run_fused = [&] {
        return CaptureCall([&] {
            return miopenConvolutionBiasActivationForward(handle,
                                                          &kOne,
                                                          &x.desc,
                                                          x_dev.get(),
                                                          &w.desc,
                                                          w_dev.get(),
                                                          conv.handle,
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

    const auto result = run_fused();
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
    const auto again = run_fused();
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
        tensor<float> x_arg = direction == Direction::BackwardData ? tensor<float>{x.desc} : x;
        tensor<float> w_arg = direction == Direction::BackwardWeights ? tensor<float>{w.desc} : w;
        tensor<float> y_arg = direction == Direction::Forward ? tensor<float>{y.desc} : y;

        const auto result = FindAndRun(direction, math_conv.handle, x_arg, w_arg, y_arg);
        ASSERT_NO_FATAL_FAILURE(AssertServed(result));
        CheckDirectionMatchesCpu(direction, x_arg, w_arg, y_arg);
    }
}

TEST(GPU_HipdnnShimConvAttributes_FP16, Fp16AltImplMatchOrDecline)
{
    const std::vector<Direction> all_dirs = {
        Direction::Forward, Direction::BackwardData, Direction::BackwardWeights};
    ASSERT_NO_FATAL_FAILURE(RunAttributeGapCases<half_float::half>(
        "fp16-alt-0",
        MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
        0,
        "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL",
        all_dirs,
        5));
    ASSERT_NO_FATAL_FAILURE(RunAttributeGapCases<half_float::half>(
        "fp16-alt-1",
        MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL,
        1,
        "non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL",
        all_dirs,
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
