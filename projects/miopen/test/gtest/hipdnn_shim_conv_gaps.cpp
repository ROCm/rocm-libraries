// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Grouped, depthwise and transposed convolution must be served in both modes, in every direction.
// The alpha/beta test is a gap and records what each mode did, as one known-divergence entry in
// the parity run. The rank test covers calls MIOpen cannot run: a mode may decline them, and a
// served result must match the CPU reference.
//
// Every call runs Find first, because natively grouped, depthwise and transposed calls fail
// without it. Find's status is not asserted: Find is never forwarded, and for some of these
// problems it fails in both modes.

#include "hipdnn_shim_helpers.hpp"

using namespace hipdnn_shim_test;

namespace {

std::string CaseName(const std::string& problem, Direction direction)
{
    switch(direction)
    {
    case Direction::Forward: return problem + "-fwd";
    case Direction::BackwardData: return problem + "-bwd-data";
    case Direction::BackwardWeights: return problem + "-bwd-weights";
    }
    return problem;
}

// Natively, 1-D and 4-D calls fail with UnknownError, so unknown_error_declines counts that as a
// decline in that mode only. Returns whether the case was served.
bool RecordOutcome(const std::string& case_name,
                   const CallResult& result,
                   bool unknown_error_declines = false)
{
    const bool served   = result.status == miopenStatusSuccess;
    const bool declined = result.status == miopenStatusUnsupportedOp ||
                          result.status == miopenStatusNotImplemented ||
                          (unknown_error_declines && !ForwardingEnabled() &&
                           result.status == miopenStatusUnknownError);
    EXPECT_TRUE(served || declined)
        << case_name << ": unexpected status " << result.status << ": " << result.message;
    if(declined)
        ExpectForwardedDecline(result);
    RecordServed(case_name, served);
    return served;
}

// Transposed mode swaps the roles of forward and backward data, as conv_common.hpp does.
void CheckAgainstCpu(Direction direction,
                     miopenConvolutionMode_t mode,
                     const tensor<float>& x,
                     const tensor<float>& w,
                     const tensor<float>& y,
                     const tensor<float>& got,
                     const ConvGeometry& geometry)
{
    const auto spatial    = geometry.pads.size();
    const bool transposed = mode == miopenTranspose;
    tensor<float> ref{got.desc};
    switch(direction)
    {
    case Direction::Forward:
        if(transposed)
            cpu_convolution_backward_data(spatial,
                                          ref,
                                          w,
                                          x,
                                          geometry.pads,
                                          geometry.strides,
                                          geometry.dilations,
                                          geometry.groups);
        else
            cpu_convolution_forward(spatial,
                                    x,
                                    w,
                                    ref,
                                    geometry.pads,
                                    geometry.strides,
                                    geometry.dilations,
                                    geometry.groups);
        break;
    case Direction::BackwardData:
        if(transposed)
            cpu_convolution_forward(spatial,
                                    y,
                                    w,
                                    ref,
                                    geometry.pads,
                                    geometry.strides,
                                    geometry.dilations,
                                    geometry.groups);
        else
            cpu_convolution_backward_data(spatial,
                                          ref,
                                          w,
                                          y,
                                          geometry.pads,
                                          geometry.strides,
                                          geometry.dilations,
                                          geometry.groups);
        break;
    case Direction::BackwardWeights:
        if(transposed)
            cpu_convolution_backward_weight(spatial,
                                            y,
                                            ref,
                                            x,
                                            geometry.pads,
                                            geometry.strides,
                                            geometry.dilations,
                                            geometry.groups);
        else
            cpu_convolution_backward_weight(spatial,
                                            x,
                                            ref,
                                            y,
                                            geometry.pads,
                                            geometry.strides,
                                            geometry.dilations,
                                            geometry.groups);
        break;
    }
    CheckWithinTolerance(ref, got, "result");
}

struct DirectionOptions
{
    // Natively, 1-D and 4-D calls fail with UnknownError, which counts as a decline there.
    bool unknown_error_declines = false;
    // A decline fails the test.
    bool must_serve = false;
    // Without a layout the tensors are packed.
    std::optional<miopenTensorLayout_t> layout = std::nullopt;
};

// y_lengths is passed in rather than queried, because MIOpen's output-size query fails for 1-D.
void RunDirections(const std::string& problem,
                   miopenConvolutionDescriptor_t conv,
                   miopenConvolutionMode_t mode,
                   const std::vector<std::size_t>& x_lengths,
                   const std::vector<std::size_t>& w_lengths,
                   const std::vector<std::size_t>& y_lengths,
                   const ConvGeometry& geometry,
                   const DirectionOptions& options = {})
{
    const auto make = [&](const std::vector<std::size_t>& lengths) {
        return options.layout ? MakeFilled<float>(*options.layout, lengths, {}, 17)
                              : MakeFilled(lengths);
    };
    const tensor<float> x = make(x_lengths);
    const tensor<float> w = make(w_lengths);
    const tensor<float> y = make(y_lengths);

    for(const auto direction : kAllDirections)
    {
        const std::string case_name = CaseName(problem, direction);
        SCOPED_TRACE(case_name);

        // Zeroed, so a kernel that writes nothing cannot pass on what was there before.
        tensor<float> x_arg = direction == Direction::BackwardData ? tensor<float>{x.desc} : x;
        tensor<float> w_arg = direction == Direction::BackwardWeights ? tensor<float>{w.desc} : w;
        tensor<float> y_arg = direction == Direction::Forward ? tensor<float>{y.desc} : y;

        const auto result = FindAndRun(direction, conv, x_arg, w_arg, y_arg);
        if(options.must_serve)
            EXPECT_EQ(result.status, miopenStatusSuccess)
                << case_name << ": " << result.message << '\n'
                << result.logged;
        if(!RecordOutcome(case_name, result, options.unknown_error_declines))
            continue;

        const tensor<float>& got = direction == Direction::Forward        ? y_arg
                                   : direction == Direction::BackwardData ? x_arg
                                                                          : w_arg;
        CheckAgainstCpu(direction, mode, x, w, y, got, geometry);
    }
}

void RunQueriedDirections(const std::string& problem,
                          miopenConvolutionMode_t mode,
                          const std::vector<std::size_t>& x_lengths,
                          const std::vector<std::size_t>& w_lengths,
                          const ConvGeometry& geometry,
                          const std::vector<int>& output_pads        = {},
                          std::optional<miopenTensorLayout_t> layout = std::nullopt)
{
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, mode, geometry));
    if(!output_pads.empty())
    {
        ASSERT_EQ(miopenSetTransposeConvNdOutputPadding(
                      conv.handle, static_cast<int>(output_pads.size()), output_pads.data()),
                  miopenStatusSuccess);
    }

    tensor<float> x{x_lengths};
    tensor<float> w{w_lengths};
    std::vector<std::size_t> y_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, y_lengths));

    RunDirections(problem,
                  conv.handle,
                  mode,
                  x_lengths,
                  w_lengths,
                  y_lengths,
                  geometry,
                  {.must_serve = true, .layout = layout});
}

} // namespace

// The layout cases check that the channel counts are read from dimension 1 whatever the strides.
TEST(GPU_HipdnnShimConvGrouped_FP32, MatchesCpuReference)
{
    ConvGeometry grouped;
    grouped.groups = 2;
    ASSERT_NO_FATAL_FAILURE(
        RunQueriedDirections("grouped", miopenConvolution, {2, 4, 8, 8}, {4, 2, 3, 3}, grouped));

    ConvGeometry depthwise;
    depthwise.groups = 4;
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections(
        "depthwise", miopenConvolution, {2, 4, 8, 8}, {4, 1, 3, 3}, depthwise));

    // Different input and output channel counts, so that a check that reads the wrong tensor's
    // channels cannot pass.
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections(
        "grouped-more-outputs", miopenConvolution, {2, 4, 8, 8}, {6, 2, 3, 3}, grouped));
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections(
        "depthwise-multiplier", miopenConvolution, {2, 4, 8, 8}, {8, 1, 3, 3}, depthwise));

    const ConvGeometry strided_dilated{{2, 2}, {2, 2}, {2, 2}, 2};
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections(
        "grouped-strided-dilated", miopenConvolution, {2, 4, 9, 9}, {4, 2, 3, 3}, strided_dilated));

    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("grouped-nhwc",
                                                 miopenConvolution,
                                                 {2, 4, 8, 8},
                                                 {4, 2, 3, 3},
                                                 grouped,
                                                 {},
                                                 miopenTensorNHWC));
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("depthwise-nhwc",
                                                 miopenConvolution,
                                                 {2, 4, 8, 8},
                                                 {4, 1, 3, 3},
                                                 depthwise,
                                                 {},
                                                 miopenTensorNHWC));

    const ConvGeometry grouped_3d{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 2};
    for(const auto layout : {miopenTensorNCDHW, miopenTensorNDHWC})
    {
        ASSERT_NO_FATAL_FAILURE(
            RunQueriedDirections(layout == miopenTensorNCDHW ? "grouped-ncdhw" : "grouped-ndhwc",
                                 miopenConvolution,
                                 {2, 4, 5, 5, 5},
                                 {4, 2, 3, 3, 3},
                                 grouped_3d,
                                 {},
                                 layout));
    }
}

// Output padding needs a stride above 1. The weight is (input channels, output channels per
// group, ...).
TEST(GPU_HipdnnShimConvTransposed_FP32, MatchesCpuReference)
{
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections(
        "transposed", miopenTranspose, {2, 4, 8, 8}, {4, 4, 3, 3}, ConvGeometry{}));

    const ConvGeometry strided{{1, 1}, {2, 2}, {1, 1}};
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections(
        "transposed-output-padding", miopenTranspose, {2, 4, 8, 8}, {4, 4, 3, 3}, strided, {1, 1}));

    const ConvGeometry strided_grouped{{1, 1}, {2, 2}, {1, 1}, 2};
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("transposed-grouped-output-padding",
                                                 miopenTranspose,
                                                 {2, 4, 8, 8},
                                                 {4, 2, 3, 3},
                                                 strided_grouped,
                                                 {1, 1}));

    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("transposed-grouped-more-outputs",
                                                 miopenTranspose,
                                                 {2, 4, 8, 8},
                                                 {4, 3, 3, 3},
                                                 strided_grouped,
                                                 {1, 1}));

    const ConvGeometry stride_3{{1, 1}, {3, 3}, {1, 1}};
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("transposed-stride-3-output-padding",
                                                 miopenTranspose,
                                                 {2, 4, 6, 6},
                                                 {4, 4, 3, 3},
                                                 stride_3,
                                                 {2, 2}));

    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("transposed-nhwc",
                                                 miopenTranspose,
                                                 {2, 4, 8, 8},
                                                 {4, 4, 3, 3},
                                                 strided,
                                                 {1, 1},
                                                 miopenTensorNHWC));

    const ConvGeometry strided_3d{{1, 1, 1}, {2, 2, 2}, {1, 1, 1}};
    ASSERT_NO_FATAL_FAILURE(RunQueriedDirections("transposed-ncdhw",
                                                 miopenTranspose,
                                                 {2, 4, 4, 4, 4},
                                                 {4, 4, 3, 3, 3},
                                                 strided_3d,
                                                 {1, 1, 1},
                                                 miopenTensorNCDHW));
}

// Not a gap: MIOpen fails every 1-D and 4-D call and the forwarded path declines them. A pad of
// 1 around a 3-wide filter keeps each length.
TEST(GPU_HipdnnShimConvRank_FP32, MatchesCpuReferenceWhenServed)
{
    {
        const ConvGeometry geometry{{1}, {1}, {1}};
        OwnedConvDescriptor conv;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
        RunDirections("1d",
                      conv.handle,
                      miopenConvolution,
                      {2, 4, 8},
                      {4, 4, 3},
                      {2, 4, 8},
                      geometry,
                      {.unknown_error_declines = true});
    }
    {
        const ConvGeometry geometry{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
        OwnedConvDescriptor conv;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
        RunDirections("4d",
                      conv.handle,
                      miopenConvolution,
                      {1, 2, 4, 4, 4, 4},
                      {2, 2, 3, 3, 3, 3},
                      {1, 2, 4, 4, 4, 4},
                      geometry,
                      {.unknown_error_declines = true});
    }
}

// Gap: neither mode serves a non-default alpha or beta, so this records the status. Natively 3-D
// returns UnknownError, where 2-D and the forwarded path return NotImplemented.
TEST(GPU_HipdnnShimConvAlphaBeta_FP32, StatusMatchesMiopen)
{
    struct Problem
    {
        const char* name;
        std::vector<std::size_t> x_lengths;
        std::vector<std::size_t> w_lengths;
        ConvGeometry geometry;
    };
    const std::array<Problem, 2> problems = {{
        {"2d", {2, 4, 8, 8}, {4, 4, 3, 3}, {}},
        {"3d", {1, 4, 6, 6, 6}, {4, 4, 3, 3, 3}, {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}},
    }};
    struct Scale
    {
        const char* name;
        float alpha;
        float beta;
    };
    const std::array<Scale, 2> scales = {{{"alpha", 2.0f, 0.0f}, {"beta", 1.0f, 1.0f}}};

    for(const auto& problem : problems)
    {
        OwnedConvDescriptor conv;
        ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, problem.geometry));
        tensor<float> x = MakeFilled(problem.x_lengths);
        tensor<float> w = MakeFilled(problem.w_lengths);
        std::vector<std::size_t> y_lengths;
        ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, y_lengths));

        for(const auto& scale : scales)
        {
            const std::string case_name = std::string(problem.name) + "-" + scale.name;
            SCOPED_TRACE(case_name);

            // Filled so that beta has something to scale.
            const tensor<float> y_before = MakeFilled(y_lengths);
            tensor<float> y              = y_before;
            const auto result =
                FindAndRun(Direction::Forward, conv.handle, x, w, y, &scale.alpha, &scale.beta);
            RecordStatus(case_name, result.status);
            if(result.status != miopenStatusSuccess)
            {
                ExpectForwardedDecline(result, "supports only alpha=1, beta=0");
                continue;
            }

            tensor<float> ref{y.desc};
            cpu_convolution_forward(problem.geometry.pads.size(),
                                    x,
                                    w,
                                    ref,
                                    problem.geometry.pads,
                                    problem.geometry.strides,
                                    problem.geometry.dilations,
                                    problem.geometry.groups);
            for(std::size_t i = 0; i < ref.data.size(); ++i)
                ref.data[i] = scale.alpha * ref.data[i] + scale.beta * y_before.data[i];
            CheckWithinTolerance(ref, y, "scaled result");
        }
    }
}
