// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GemmFwdRest builds the Im2Col of the whole output, so its workspace grows with the output size
// (e.g. 4.5 GiB for a 1024x1024 bf16 3x3 conv with 256 channels) and callers that allocate the
// reported size run out of memory. Above MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES the
// solver runs Im2Col and GEMM in pieces of the output (depth slices, rows, or columns of one row)
// and reports one piece as its workspace.
//
// The cap is lowered here so that small problems are split along each dimension. Each case checks
// that the reported workspace fits the cap, that the split result matches the naive solver, and
// that with the cap disabled the full Im2Col is reported as before.

#include <gtest/gtest.h>

#include <miopen/config.h>
#include <miopen/convolution.hpp>
#include <miopen/miopen.h>
#include <miopen/solver_id.hpp>

#include "get_handle.hpp"
#include "gtest_common.hpp"
#include "../random.hpp"
#include "../tensor_holder.hpp"
#include "../verify.hpp"
#include "../workspace.hpp"
#include "find_db.hpp"

#include <functional>
#include <numeric>
#include <ostream>
#include <string>
#include <vector>

MIOPEN_LIB_ENV_VAR(MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES)

namespace {

using miopen::ScopedFindDb;

struct ChunkCase
{
    std::string name;
    std::vector<std::size_t> x_lens;
    std::vector<std::size_t> w_lens;
    std::vector<int> pads;
    std::vector<int> strides;
    std::vector<int> dilations;
    std::size_t cap; // MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES for the split run

    friend std::ostream& operator<<(std::ostream& os, const ChunkCase& c) { return os << c.name; }
};

struct ConvProblem
{
    tensor<float> x;
    tensor<float> w;
    miopen::ConvolutionDescriptor conv;
    tensor<float> y;

    explicit ConvProblem(const ChunkCase& c)
        : x{c.x_lens},
          w{c.w_lens},
          conv{static_cast<std::size_t>(c.pads.size()),
               miopenConvolution,
               miopenPaddingDefault,
               c.pads,
               c.strides,
               c.dilations,
               std::vector<int>(c.pads.size(), 0)},
          y{conv.GetForwardOutputTensor(x.desc, w.desc)}
    {
    }

    // Bytes of the Im2Col of the whole output.
    std::size_t FullIm2Col() const
    {
        const auto w_lens = w.desc.GetLengths();
        const auto y_lens = y.desc.GetLengths();
        const auto per_column =
            std::accumulate(w_lens.begin() + 1, w_lens.end(), std::size_t(1), std::multiplies<>());
        const auto columns =
            std::accumulate(y_lens.begin() + 2, y_lens.end(), std::size_t(1), std::multiplies<>());
        return per_column * columns * sizeof(float);
    }

    std::size_t GemmFwdRestWorkspace(miopenHandle_t handle)
    {
        std::size_t size = 0;
        EXPECT_EQ(miopenConvolutionForwardGetSolutionWorkspaceSize(
                      handle,
                      &w.desc,
                      &x.desc,
                      &conv,
                      &y.desc,
                      miopen::solver::Id{"GemmFwdRest"}.Value(),
                      &size),
                  miopenStatusSuccess);
        return size;
    }

    // Find + forward with `solver` as the only candidate.
    std::vector<float> RunOnly(const std::string& solver)
    {
        auto& handle_ref      = get_handle();
        miopenHandle_t handle = &handle_ref;
        ScopedEnvironment<std::string> only(MIOPEN_DEBUG_FIND_ONLY_SOLVER, solver);

        auto x_dev = handle_ref.Write(x.data);
        auto w_dev = handle_ref.Write(w.data);
        auto y_dev = handle_ref.Write(y.data);

        std::size_t queried = 0;
        EXPECT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                      handle, &w.desc, &x.desc, &conv, &y.desc, &queried),
                  miopenStatusSuccess);
        Workspace workspace{queried};

        int returned_algo_count = 0;
        miopenConvAlgoPerf_t perf{};
        EXPECT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                        &x.desc,
                                                        x_dev.get(),
                                                        &w.desc,
                                                        w_dev.get(),
                                                        &conv,
                                                        &y.desc,
                                                        y_dev.get(),
                                                        1,
                                                        &returned_algo_count,
                                                        &perf,
                                                        workspace.ptr(),
                                                        workspace.size(),
                                                        false),
                  miopenStatusSuccess);
        EXPECT_EQ(returned_algo_count, 1);

        const float alpha = 1.0f;
        const float beta  = 0.0f;
        EXPECT_EQ(miopenConvolutionForward(handle,
                                           &alpha,
                                           &x.desc,
                                           x_dev.get(),
                                           &w.desc,
                                           w_dev.get(),
                                           &conv,
                                           perf.fwd_algo,
                                           &beta,
                                           &y.desc,
                                           y_dev.get(),
                                           workspace.ptr(),
                                           workspace.size()),
                  miopenStatusSuccess);
        return handle_ref.Read<float>(y_dev, y.data.size());
    }
};

} // namespace

class GPU_ConvGemmFwdRestChunk_FP32 : public ::testing::TestWithParam<ChunkCase>
{
};

TEST_P(GPU_ConvGemmFwdRestChunk_FP32, SplitFitsCapAndMatchesNaive)
{
#if !MIOPEN_USE_GEMM
    GTEST_SKIP() << "Built without GEMM support";
#else
    const auto& c         = GetParam();
    auto& handle_ref      = get_handle();
    miopenHandle_t handle = &handle_ref;
    ScopedFindDb no_find_db;

    ConvProblem problem{c};
    prng::reset_seed();
    problem.x.generate([](auto...) { return prng::gen_A_to_B(-1.0f, 1.0f); });
    problem.w.generate([](auto...) { return prng::gen_A_to_B(-1.0f, 1.0f); });
    const auto full = problem.FullIm2Col();
    ASSERT_GT(full, c.cap);

    {
        ScopedEnvironment<std::size_t> no_split(MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES,
                                                std::size_t{0});
        EXPECT_EQ(problem.GemmFwdRestWorkspace(handle), full);
    }

    ScopedEnvironment<std::size_t> cap(MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES, c.cap);
    const auto piece = problem.GemmFwdRestWorkspace(handle);
    EXPECT_GT(piece, 0);
    EXPECT_LE(piece, c.cap);

    const auto ref = problem.RunOnly("ConvDirectNaiveConvFwd");
    const auto obs = problem.RunOnly("GemmFwdRest");
    EXPECT_LT(miopen::rms_range(ref, obs), 1e-5);
#endif
}

// col = bytes of one output column of Im2Col (C * kernel volume * 4). Shapes must differ between
// cases: the invoker cached for a problem keeps the piece size of the cap it was built with.
INSTANTIATE_TEST_SUITE_P(
    Quick,
    GPU_ConvGemmFwdRestChunk_FP32,
    ::testing::Values(
        // col 864, slice 345600: 2 depth slices per piece.
        ChunkCase{
            "Depth3d", {1, 8, 6, 10, 40}, {4, 8, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 700000},
        // row 34560: 2 rows of one slice per piece.
        ChunkCase{
            "Rows3d", {1, 8, 7, 10, 40}, {4, 8, 3, 3, 3}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, 100000},
        // col 432, row 86400: 69 columns of one row per piece.
        ChunkCase{"Columns3d",
                  {1, 4, 3, 3, 200},
                  {4, 4, 3, 3, 3},
                  {1, 1, 1},
                  {1, 1, 1},
                  {1, 1, 1},
                  30000},
        // Strided and dilated along the split depth: pads of later slices shift by stride * start.
        ChunkCase{"StridedDilated3d",
                  {1, 4, 9, 12, 70},
                  {4, 4, 3, 3, 3},
                  {2, 2, 2},
                  {2, 1, 2},
                  {2, 2, 1},
                  400000},
        // col 576, row 36864: 2 rows per piece.
        ChunkCase{"Rows2d", {1, 16, 20, 64}, {8, 16, 3, 3}, {1, 1}, {1, 1}, {1, 1}, 100000},
        ChunkCase{"StridedRows2d", {1, 8, 33, 70}, {8, 8, 3, 3}, {1, 1}, {2, 2}, {1, 1}, 30000},
        // Strided, dilated Conv1d (H = 1), col 160, 500 output columns: 125 columns per piece.
        ChunkCase{
            "StridedDilatedConv1d", {1, 8, 1, 1000}, {8, 8, 1, 5}, {0, 4}, {1, 2}, {1, 2}, 20000}));
