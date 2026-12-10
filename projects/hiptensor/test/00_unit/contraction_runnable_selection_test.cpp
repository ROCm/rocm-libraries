/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// Contraction kernel selection only picks kernels that can run the problem:
//  - RunnableSolutionsTest (host only, mock kernels): the candidates that can run every problem
//    within the workspace limit are kept, in order, and the status tells why none is.
//  - ActorCriticSelectionTest: a problem the actor-critic table names no kernel for is planned
//    among the kernels that can run it.
//  - TrinarySelectionTest: the selected kernel runs both steps of a trinary contraction whose
//    first step (T = A * B, with T contiguous along a mode of A) only some of the kernels that
//    can run the second step can run.
//  - ModeGroupSelectionTest: no kernel can run a contraction (or trinary step) whose output has
//    no mode of A or no mode of B alone, or that contracts more than six modes, so plan creation
//    returns NOT_SUPPORTED.
//  - TrinaryTypeSelectionTest: no kernel can run both steps of a trinary contraction whose C
//    has another data type than B, so plan creation returns NOT_SUPPORTED.
//  - ActorCriticRowMajorTablesTest: the tables for row-major strides name a kernel that reads A
//    in vectors along the contracted mode, which cannot run the column-major problems below; a
//    kernel that can is selected instead. These cases need HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=OFF
//    when the process starts (the ctest entry contraction_runnable_selection_test_row_major_tables
//    sets it) and are skipped otherwise.
// The device cases pin the Composable Kernel backend, whose kernels they describe. Their data are
// small integers whose partial sums are integers below 2^24, so the results are exact and are
// compared bit for bit with a plain host loop.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "api_test_helpers.hpp"
#include "contraction/contraction_solution.hpp"
#include "hiptensor_options.hpp"

// ---- Host-only checks of keepRunnableSolutions with mock kernels ----

namespace
{
    using hiptensor::ContractionArgs;
    using hiptensor::ContractionProblem;
    using hiptensor::ContractionSolution;
    using hiptensor::ContractionUnaryOps;

    struct MockParams : public hiptensor::ContractionSolutionParams
    {
        int32_t dimsM() const override
        {
            return 1;
        }
        int32_t dimsN() const override
        {
            return 1;
        }
        int32_t dimsK() const override
        {
            return 1;
        }
        hiptensorDataType_t typeA() const override
        {
            return HIPTENSOR_R_32F;
        }
        hiptensorDataType_t typeB() const override
        {
            return HIPTENSOR_R_32F;
        }
        hiptensorDataType_t typeC() const override
        {
            return hiptensor::NONE_TYPE;
        }
        hiptensorDataType_t typeD() const override
        {
            return HIPTENSOR_R_32F;
        }
        hiptensorComputeDescriptor_t typeCompute() const override
        {
            return HIPTENSOR_COMPUTE_DESC_32F;
        }
        hiptensorOperator_t opA() const override
        {
            return HIPTENSOR_OP_IDENTITY;
        }
        hiptensorOperator_t opB() const override
        {
            return HIPTENSOR_OP_IDENTITY;
        }
        hiptensor::ContractionOpId_t opCDE() const override
        {
            return hiptensor::ContractionOpId_t::SCALE;
        }
    };

    // A kernel that cannot run the problems whose output carries refusedMode (0: runs every
    // problem) and needs workspaceBytes of workspace for the others. Records the calls of
    // makeArgs and the f32 alpha and beta (std::nullopt for a null pointer) of the last one.
    class MockSolution : public ContractionSolution
    {
    public:
        MockSolution(int32_t refusedMode, std::size_t workspaceBytes)
            : ContractionSolution(std::make_unique<ck::tensor_operation::device::BaseOperator>(),
                                  std::make_unique<MockParams>())
            , mRefusedMode(refusedMode)
            , mWorkspaceBytes(workspaceBytes)
        {
        }

        ContractionArgs makeArgs(void const* alpha,
                                 void const*,
                                 void const*,
                                 void const* beta,
                                 void const*,
                                 void*,
                                 std::vector<std::size_t>,
                                 std::vector<std::size_t>,
                                 std::vector<int32_t>,
                                 std::vector<std::size_t>,
                                 std::vector<std::size_t>,
                                 std::vector<int32_t>,
                                 std::vector<std::size_t>,
                                 std::vector<std::size_t>,
                                 std::vector<int32_t>,
                                 std::vector<std::size_t>,
                                 std::vector<std::size_t>,
                                 std::vector<int32_t> e_ms_ns_modes,
                                 ContractionUnaryOps const&,
                                 void*) const override
        {
            calls++;
            lastAlpha = readScalar(alpha);
            lastBeta  = readScalar(beta);

            ContractionArgs args;
            for(auto mode : e_ms_ns_modes)
            {
                if(mode == mRefusedMode)
                {
                    return args;
                }
            }
            args.mValid                  = true;
            args.mMetrics.mWorkspaceSize = mWorkspaceBytes;
            return args;
        }

        mutable int                  calls = 0;
        mutable std::optional<float> lastAlpha;
        mutable std::optional<float> lastBeta;

    private:
        // MockParams gives the f32 compute type.
        static std::optional<float> readScalar(void const* scalar)
        {
            if(scalar == nullptr)
            {
                return std::nullopt;
            }
            float value;
            std::memcpy(&value, scalar, sizeof(value));
            return value;
        }

        int32_t     mRefusedMode;
        std::size_t mWorkspaceBytes;
    };

    constexpr uint64_t workspaceLimit = 256;

    // E[eModes] = A[m,k] * B[eModes[1],k] with every extent 4.
    ContractionProblem problemWithOutput(std::vector<int32_t> const& eModes)
    {
        std::vector<std::size_t> const lengths = {4, 4};
        std::vector<std::size_t> const strides = {1, 4};
        return {lengths,
                strides,
                {'m', 'k'},
                lengths,
                strides,
                {eModes[1], 'k'},
                {},
                {},
                {},
                lengths,
                strides,
                eModes,
                {}};
    }

    ContractionProblem const problemMN = problemWithOutput({'m', 'n'});
    ContractionProblem const problemMJ = problemWithOutput({'m', 'j'});

    // E[n] = A[k] * B[n,k]: no mode of A in the output.
    ContractionProblem const problemWithoutM
        = {{4}, {1}, {'k'}, {4, 4}, {1, 4}, {'n', 'k'}, {}, {}, {}, {4}, {1}, {'n'}, {}};
    // E[m,n,x] = A[m,k] * B[n,k]: the output mode x, of extent 2, is carried by neither input.
    ContractionProblem const problemWithOutputModeOfNoInput = {{4, 4},
                                                               {1, 4},
                                                               {'m', 'k'},
                                                               {4, 4},
                                                               {1, 4},
                                                               {'n', 'k'},
                                                               {},
                                                               {},
                                                               {},
                                                               {4, 4, 2},
                                                               {1, 4, 16},
                                                               {'m', 'n', 'x'},
                                                               {}};
    // E[m] = A[m,k] * B[k]: no mode of B alone in the output.
    ContractionProblem const problemWithoutN
        = {{4, 4}, {1, 4}, {'m', 'k'}, {4}, {1}, {'k'}, {}, {}, {}, {4}, {1}, {'m'}, {}};

    // E[m...,n...] = A[m...,k...] * B[n...,k...] with numM, numN and numK modes of extent 2.
    ContractionProblem problemWithGroups(int numM, int numN, int numK)
    {
        std::vector<int32_t> mModes, nModes, kModes;
        for(int i = 0; i < numM; i++)
        {
            mModes.push_back(100 + i);
        }
        for(int i = 0; i < numN; i++)
        {
            nModes.push_back(200 + i);
        }
        for(int i = 0; i < numK; i++)
        {
            kModes.push_back(300 + i);
        }
        auto concat = [](std::vector<int32_t> x, std::vector<int32_t> const& y) {
            x.insert(x.end(), y.begin(), y.end());
            return x;
        };
        auto aModes = concat(mModes, kModes);
        auto bModes = concat(nModes, kModes);
        auto eModes = concat(mModes, nModes);
        auto packed = [](std::size_t rank) {
            std::vector<std::size_t> strides(rank, 1);
            for(std::size_t i = 1; i < rank; i++)
            {
                strides[i] = strides[i - 1] * 2;
            }
            return strides;
        };
        return {std::vector<std::size_t>(aModes.size(), 2),
                packed(aModes.size()),
                aModes,
                std::vector<std::size_t>(bModes.size(), 2),
                packed(bModes.size()),
                bModes,
                {},
                {},
                {},
                std::vector<std::size_t>(eModes.size(), 2),
                packed(eModes.size()),
                eModes,
                {}};
    }
} // namespace

TEST(RunnableSolutionsTest, KeepsTheCandidatesThatCanRunTheProblemInOrder)
{
    MockSolution first(0, 0);
    MockSolution refusing('n', 0);
    MockSolution second(0, workspaceLimit);

    std::vector<ContractionSolution*> candidates = {&first, &refusing, &second};
    EXPECT_EQ(hiptensor::keepRunnableSolutions(candidates, {problemMN}, workspaceLimit),
              HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(candidates, (std::vector<ContractionSolution*>{&first, &second}));

    auto workspaceSize = hiptensor::runnableWorkspaceSize(second, problemMN);
    ASSERT_TRUE(workspaceSize.has_value());
    EXPECT_EQ(*workspaceSize, workspaceLimit);
    EXPECT_FALSE(hiptensor::runnableWorkspaceSize(refusing, problemMN).has_value());
}

// A trinary contraction runs the selected kernel for both of its steps.
TEST(RunnableSolutionsTest, KeepsTheCandidatesThatCanRunEveryProblem)
{
    MockSolution both(0, 0);
    MockSolution secondOnly('j', 0);

    std::vector<ContractionSolution*> candidates = {&secondOnly, &both};
    EXPECT_EQ(hiptensor::keepRunnableSolutions(candidates, {problemMJ, problemMN}, workspaceLimit),
              HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(candidates, (std::vector<ContractionSolution*>{&both}));
}

TEST(RunnableSolutionsTest, DropsTheCandidatesNeedingMoreWorkspaceThanTheLimit)
{
    MockSolution fits(0, workspaceLimit);
    MockSolution tooLarge(0, workspaceLimit + 1);

    std::vector<ContractionSolution*> candidates = {&tooLarge, &fits};
    EXPECT_EQ(hiptensor::keepRunnableSolutions(candidates, {problemMN}, workspaceLimit),
              HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(candidates, (std::vector<ContractionSolution*>{&fits}));

    candidates = {&tooLarge};
    EXPECT_EQ(hiptensor::keepRunnableSolutions(candidates, {problemMN}, workspaceLimit),
              HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE);
    EXPECT_TRUE(candidates.empty());
}

TEST(RunnableSolutionsTest, NotSupportedWhenNoCandidateCanRunTheProblems)
{
    MockSolution refusing('n', 0);
    MockSolution refusingJ('j', workspaceLimit + 1);

    std::vector<ContractionSolution*> candidates = {&refusing, &refusingJ};
    EXPECT_EQ(hiptensor::keepRunnableSolutions(candidates, {problemMN, problemMJ}, workspaceLimit),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_TRUE(candidates.empty());
}

// The kernels read alpha and beta when their arguments are built, so they are given in the
// kernel's compute type.
TEST(RunnableSolutionsTest, ChecksTheKernelWithScalarsInItsComputeType)
{
    MockSolution solution(0, 0);
    ASSERT_TRUE(hiptensor::runnableWorkspaceSize(solution, problemMN).has_value());
    EXPECT_EQ(solution.calls, 1);
    EXPECT_EQ(solution.lastAlpha, std::optional<float>(1.0f));
    EXPECT_EQ(solution.lastBeta, std::optional<float>(1.0f));
}

// The kernels need a mode of A and a mode of B alone in the output; their arguments are not
// built for a problem without one, for a contraction or either step of a trinary contraction.
TEST(RunnableSolutionsTest, NoKernelCanRunAProblemWithoutModeMOrN)
{
    MockSolution solution(0, 0);
    EXPECT_FALSE(hiptensor::runnableWorkspaceSize(solution, problemWithoutM).has_value());
    EXPECT_FALSE(hiptensor::runnableWorkspaceSize(solution, problemWithoutN).has_value());

    std::vector<ContractionSolution*> candidates = {&solution};
    EXPECT_EQ(hiptensor::keepRunnableSolutions(candidates, {problemWithoutM}, workspaceLimit),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_TRUE(candidates.empty());

    candidates = {&solution};
    EXPECT_EQ(
        hiptensor::keepRunnableSolutions(candidates, {problemWithoutM, problemMN}, workspaceLimit),
        HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_TRUE(candidates.empty());

    candidates = {&solution};
    EXPECT_EQ(
        hiptensor::keepRunnableSolutions(candidates, {problemMN, problemWithoutN}, workspaceLimit),
        HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_TRUE(candidates.empty());

    // Only the check of problemMN in the last call built arguments.
    EXPECT_EQ(solution.calls, 1);
}

// The kernels address at most six modes in each of the M, N and K groups; their arguments are
// not built for a problem with more.
// An output mode that neither input carries, of extent above 1, is in no group of the kernels;
// their arguments are not built for such a problem.
TEST(RunnableSolutionsTest, NoKernelCanRunAProblemWithAnOutputModeOfNoInput)
{
    MockSolution solution(0, 0);
    EXPECT_FALSE(
        hiptensor::runnableWorkspaceSize(solution, problemWithOutputModeOfNoInput).has_value());
    EXPECT_EQ(solution.calls, 0);
}

// An output mode that neither input carries but of extent 1 moves no element: the normalization
// leaves it out, so the kernels' arguments are built.
TEST(RunnableSolutionsTest, AnOutputModeOfNoInputOfExtentOneIsChecked)
{
    auto problem     = problemWithOutputModeOfNoInput;
    problem.eLengths = {4, 4, 1};
    problem.eStrides = {1, 4, 16};
    MockSolution solution(0, 0);
    EXPECT_TRUE(hiptensor::runnableWorkspaceSize(solution, problem).has_value());
    EXPECT_EQ(solution.calls, 1);
}

TEST(RunnableSolutionsTest, NoKernelCanRunAProblemWithMoreThanSixModesInAGroup)
{
    MockSolution solution(0, 0);
    EXPECT_TRUE(hiptensor::runnableWorkspaceSize(solution, problemWithGroups(6, 6, 6)).has_value());
    EXPECT_EQ(solution.calls, 1);

    EXPECT_FALSE(
        hiptensor::runnableWorkspaceSize(solution, problemWithGroups(7, 1, 1)).has_value());
    EXPECT_FALSE(
        hiptensor::runnableWorkspaceSize(solution, problemWithGroups(1, 7, 1)).has_value());
    EXPECT_FALSE(
        hiptensor::runnableWorkspaceSize(solution, problemWithGroups(1, 1, 7)).has_value());
    EXPECT_EQ(solution.calls, 1);
}

// ---- Plans and runs through the public API ----

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;

    constexpr float alphaValue = 2.0f;
    constexpr float sentinel   = -1000.0f;

    char const* const rowMajorTablesOnly = "Needs the row-major actor-critic tables "
                                           "(HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=OFF)";

    bool usesRowMajorTables()
    {
        return !hiptensor::HiptensorOptions::instance()->isColMajorStrides();
    }

    // An f32 tensor with explicit strides (packed column-major when none are given), holding
    // small integers; the elements no index addresses hold the sentinel.
    struct Tensor
    {
        std::vector<int32_t> modes;
        std::vector<int64_t> lengths;
        std::vector<int64_t> strides;
        std::vector<float>   data;

        float& at(std::vector<int64_t> const& idx)
        {
            int64_t offset = 0;
            for(std::size_t i = 0; i < idx.size(); i++)
            {
                offset += idx[i] * strides[i];
            }
            return data[static_cast<std::size_t>(offset)];
        }
    };

    Tensor makeTensor(std::vector<int32_t> modes,
                      std::vector<int64_t> lengths,
                      int                  seed,
                      std::vector<int64_t> strides = {})
    {
        Tensor t;
        t.modes   = std::move(modes);
        t.lengths = std::move(lengths);
        t.strides = strides.empty() ? hiptensor_test::packedStrides(t.lengths) : std::move(strides);

        int64_t space = 1;
        for(std::size_t i = 0; i < t.lengths.size(); i++)
        {
            space += (t.lengths[i] - 1) * t.strides[i];
        }
        t.data.assign(static_cast<std::size_t>(space), sentinel);

        // Values in [-3, 3] at every addressed element.
        std::vector<int64_t> idx(t.lengths.size(), 0);
        for(int64_t n = 0; n < hiptensor_test::elementCount(t.lengths); n++)
        {
            t.at(idx) = static_cast<float>(static_cast<int>((n * 5 + seed) % 7) - 3);
            for(std::size_t i = 0; i < idx.size() && ++idx[i] == t.lengths[i]; i++)
            {
                idx[i] = 0;
            }
        }
        return t;
    }

    hiptensorTensorDescriptor_t descriptor(ApiObjects& api, Tensor const& t)
    {
        return api.tensor(t.lengths, t.strides, HIPTENSOR_R_32F);
    }

    void expectMatches(std::vector<float> const& result, std::vector<float> const& expected)
    {
        ASSERT_EQ(result.size(), expected.size());
        std::size_t        mismatches = 0;
        std::ostringstream first;
        for(std::size_t i = 0; i < result.size(); i++)
        {
            if(!(result[i] == expected[i]))
            {
                if(mismatches < 4)
                {
                    first << " [offset " << i << ": got " << result[i] << ", expected "
                          << expected[i] << "]";
                }
                mismatches++;
            }
        }
        EXPECT_EQ(mismatches, 0u) << first.str();
    }

    struct PlanPreference
    {
        hiptensorPlanPreference_t pref = nullptr;
        ~PlanPreference()
        {
            if(pref)
            {
                static_cast<void>(hiptensorDestroyPlanPreference(pref));
            }
        }
    };

    // Plans the operation with algo and the estimated workspace as limit. The plan is owned by
    // api.
    void createPlan(ApiObjects&                    api,
                    hiptensorOperationDescriptor_t op,
                    hiptensorAlgo_t                algo,
                    hiptensorPlan_t&               plan,
                    uint64_t&                      workspaceSize)
    {
        PlanPreference pref;
        ASSERT_EQ(
            hiptensorCreatePlanPreference(api.handle, &pref.pref, algo, HIPTENSOR_JIT_MODE_NONE),
            HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorEstimateWorkspaceSize(
                      api.handle, op, pref.pref, HIPTENSOR_WORKSPACE_DEFAULT, &workspaceSize),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorCreatePlan(api.handle, &plan, op, pref.pref, workspaceSize),
                  HIPTENSOR_STATUS_SUCCESS);
        api.plans.push_back(plan);
    }

    std::unique_ptr<DeviceBuffer<unsigned char>> allocateWorkspace(uint64_t workspaceSize)
    {
        if(workspaceSize == 0)
        {
            return nullptr;
        }
        return std::make_unique<DeviceBuffer<unsigned char>>(
            std::vector<unsigned char>(workspaceSize));
    }

    // Plans D = alpha * A * B with algo, runs it, and compares D with expected.
    void planRunAndCheck(Tensor const&             a,
                         Tensor const&             b,
                         Tensor const&             d,
                         std::vector<float> const& expected,
                         hiptensorAlgo_t           algo)
    {
        hiptensor_test::ScopedBackend backend("ck");
        ApiObjects                    api;

        hiptensorOperationDescriptor_t op     = nullptr;
        auto                           status = hiptensorCreateContraction(api.handle,
                                                 &op,
                                                 descriptor(api, a),
                                                 a.modes.data(),
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descriptor(api, b),
                                                 b.modes.data(),
                                                 HIPTENSOR_OP_IDENTITY,
                                                 nullptr,
                                                 nullptr,
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descriptor(api, d),
                                                 d.modes.data(),
                                                 HIPTENSOR_COMPUTE_DESC_32F);
        api.keep(op);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "This contraction is not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        hiptensorPlan_t plan          = nullptr;
        uint64_t        workspaceSize = 0;
        ASSERT_NO_FATAL_FAILURE(createPlan(api, op, algo, plan, workspaceSize));

        DeviceBuffer<float> devA(a.data), devB(b.data), devD(d.data);
        auto                workspace = allocateWorkspace(workspaceSize);
        ASSERT_EQ(hiptensorContract(api.handle,
                                    plan,
                                    &alphaValue,
                                    devA.ptr,
                                    devB.ptr,
                                    nullptr,
                                    nullptr,
                                    devD.ptr,
                                    workspace ? workspace->ptr : nullptr,
                                    workspaceSize,
                                    nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        expectMatches(devD.read(), expected);
    }

    // D[m,n] = alpha * sum_k A[m,k] * B[n,k], all packed column-major. |partial sums| <= 72.
    void planRunAndCheckMatrixProduct(hiptensorAlgo_t algo)
    {
        int64_t const M = 32, N = 32, K = 8;
        auto          a = makeTensor({'m', 'k'}, {M, K}, 1);
        auto          b = makeTensor({'n', 'k'}, {N, K}, 2);
        auto          d = makeTensor({'m', 'n'}, {M, N}, 0);

        auto expected = d;
        for(int64_t m = 0; m < M; m++)
        {
            for(int64_t n = 0; n < N; n++)
            {
                float acc = 0.0f;
                for(int64_t k = 0; k < K; k++)
                {
                    acc += a.at({m, k}) * b.at({n, k});
                }
                expected.at({m, n}) = alphaValue * acc;
            }
        }
        planRunAndCheck(a, b, d, expected.data, algo);
    }

    // E[n,m] = alpha * sum_j,k A[m,k] * B[j,k] * C[n,j]. E is contiguous along n and padded
    // along m. The intermediate T = A * B is T[m,j], packed column-major, so it is contiguous
    // along m, which step 1 keeps from A: the kernels that write their output in vectors along
    // the mode kept from B cannot run step 1, while many of them can run step 2, whose output E
    // is contiguous along the mode kept from C. |T| <= 72, |partial sums of E| <= 27648.
    void planRunAndCheckTrinary(hiptensorAlgo_t algo)
    {
        int64_t const M = 128, N = 128, J = 128, K = 8;
        auto          a = makeTensor({'m', 'k'}, {M, K}, 1);
        auto          b = makeTensor({'j', 'k'}, {J, K}, 2);
        auto          c = makeTensor({'n', 'j'}, {N, J}, 3);
        auto          e = makeTensor({'n', 'm'}, {N, M}, 0, {1, N + 4});

        std::vector<float> t(static_cast<std::size_t>(M * J));
        for(int64_t m = 0; m < M; m++)
        {
            for(int64_t j = 0; j < J; j++)
            {
                float acc = 0.0f;
                for(int64_t k = 0; k < K; k++)
                {
                    acc += a.at({m, k}) * b.at({j, k});
                }
                t[static_cast<std::size_t>(m + j * M)] = acc;
            }
        }
        auto expected = e;
        for(int64_t n = 0; n < N; n++)
        {
            for(int64_t m = 0; m < M; m++)
            {
                float acc = 0.0f;
                for(int64_t j = 0; j < J; j++)
                {
                    acc += t[static_cast<std::size_t>(m + j * M)] * c.at({n, j});
                }
                expected.at({n, m}) = alphaValue * acc;
            }
        }

        hiptensor_test::ScopedBackend backend("ck");
        ApiObjects                    api;

        hiptensorOperationDescriptor_t op     = nullptr;
        auto                           status = hiptensorCreateContractionTrinary(api.handle,
                                                        &op,
                                                        descriptor(api, a),
                                                        a.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, b),
                                                        b.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, c),
                                                        c.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        nullptr,
                                                        nullptr,
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, e),
                                                        e.modes.data(),
                                                        HIPTENSOR_COMPUTE_DESC_32F);
        api.keep(op);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "This contraction is not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        hiptensorPlan_t plan          = nullptr;
        uint64_t        workspaceSize = 0;
        ASSERT_NO_FATAL_FAILURE(createPlan(api, op, algo, plan, workspaceSize));

        DeviceBuffer<float> devA(a.data), devB(b.data), devC(c.data), devE(e.data);
        auto                workspace = allocateWorkspace(workspaceSize);
        ASSERT_TRUE(workspace != nullptr); // holds T
        ASSERT_EQ(hiptensorContractTrinary(api.handle,
                                           plan,
                                           &alphaValue,
                                           devA.ptr,
                                           devB.ptr,
                                           devC.ptr,
                                           nullptr,
                                           nullptr,
                                           devE.ptr,
                                           workspace->ptr,
                                           workspaceSize,
                                           nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        expectMatches(devE.read(), expected.data);
    }

    // Expects hiptensorCreatePlan to return NOT_SUPPORTED for the operation with algo and to
    // leave the plan handle unchanged. The workspace is not estimated: the limit is fixed.
    void expectPlanNotSupported(ApiObjects&                    api,
                                hiptensorOperationDescriptor_t op,
                                hiptensorAlgo_t                algo)
    {
        PlanPreference pref;
        ASSERT_EQ(
            hiptensorCreatePlanPreference(api.handle, &pref.pref, algo, HIPTENSOR_JIT_MODE_NONE),
            HIPTENSOR_STATUS_SUCCESS);

        char                  sentinelStorage = 0;
        hiptensorPlan_t const sentinelPlan    = reinterpret_cast<hiptensorPlan_t>(&sentinelStorage);
        hiptensorPlan_t       plan            = sentinelPlan;
        auto status = hiptensorCreatePlan(api.handle, &plan, op, pref.pref, uint64_t{1} << 20);
        if(status == HIPTENSOR_STATUS_SUCCESS)
        {
            api.plans.push_back(plan);
        }
        EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
        EXPECT_EQ(plan, sentinelPlan);
    }

    // Plans D = A * B with algo and expects NOT_SUPPORTED.
    void expectContractionNotSupported(Tensor const&   a,
                                       Tensor const&   b,
                                       Tensor const&   d,
                                       hiptensorAlgo_t algo)
    {
        hiptensor_test::ScopedBackend backend("ck");
        ApiObjects                    api;

        hiptensorOperationDescriptor_t op     = nullptr;
        auto                           status = hiptensorCreateContraction(api.handle,
                                                 &op,
                                                 descriptor(api, a),
                                                 a.modes.data(),
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descriptor(api, b),
                                                 b.modes.data(),
                                                 HIPTENSOR_OP_IDENTITY,
                                                 nullptr,
                                                 nullptr,
                                                 HIPTENSOR_OP_IDENTITY,
                                                 descriptor(api, d),
                                                 d.modes.data(),
                                                 HIPTENSOR_COMPUTE_DESC_32F);
        api.keep(op);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "This contraction is not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        expectPlanNotSupported(api, op, algo);
    }

    // D[n] = sum_k A[k] * B[n,k]: no mode of A in the output.
    void expectWithoutModeOfANotSupported(hiptensorAlgo_t algo)
    {
        expectContractionNotSupported(makeTensor({'k'}, {8}, 1),
                                      makeTensor({'n', 'k'}, {32, 8}, 2),
                                      makeTensor({'n'}, {32}, 0),
                                      algo);
    }

    // D[m] = sum_k A[m,k] * B[k]: no mode of B alone in the output.
    void expectWithoutModeOfBNotSupported(hiptensorAlgo_t algo)
    {
        expectContractionNotSupported(makeTensor({'m', 'k'}, {32, 8}, 1),
                                      makeTensor({'k'}, {8}, 2),
                                      makeTensor({'m'}, {32}, 0),
                                      algo);
    }

    // D[m,n] = sum_k0..k6 A[m,k0..k6] * B[n,k0..k6]: seven contracted modes.
    void expectSevenContractedModesNotSupported(hiptensorAlgo_t algo)
    {
        std::vector<int32_t> aModes = {'m'}, bModes = {'n'};
        std::vector<int64_t> aLengths = {4}, bLengths = {4};
        for(int32_t k = 0; k < 7; k++)
        {
            aModes.push_back('a' + k);
            bModes.push_back('a' + k);
            aLengths.push_back(2);
            bLengths.push_back(2);
        }
        expectContractionNotSupported(makeTensor(aModes, aLengths, 1),
                                      makeTensor(bModes, bLengths, 2),
                                      makeTensor({'m', 'n'}, {4, 4}, 0),
                                      algo);
    }

    // Plans E = A * B * C with algo, C of type typeC and the others f32, and expects
    // NOT_SUPPORTED.
    void expectTrinaryNotSupported(Tensor const&       a,
                                   Tensor const&       b,
                                   Tensor const&       c,
                                   Tensor const&       e,
                                   hiptensorAlgo_t     algo,
                                   hiptensorDataType_t typeC = HIPTENSOR_R_32F)
    {
        hiptensor_test::ScopedBackend backend("ck");
        ApiObjects                    api;

        hiptensorOperationDescriptor_t op     = nullptr;
        auto                           status = hiptensorCreateContractionTrinary(api.handle,
                                                        &op,
                                                        descriptor(api, a),
                                                        a.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, b),
                                                        b.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        api.tensor(c.lengths, c.strides, typeC),
                                                        c.modes.data(),
                                                        HIPTENSOR_OP_IDENTITY,
                                                        nullptr,
                                                        nullptr,
                                                        HIPTENSOR_OP_IDENTITY,
                                                        descriptor(api, e),
                                                        e.modes.data(),
                                                        HIPTENSOR_COMPUTE_DESC_32F);
        api.keep(op);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "This contraction is not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        expectPlanNotSupported(api, op, algo);
    }

    // E[m,n] = sum_k A[k] * B[k,m] * C[n]. Step 2, T[m] * C[n] -> E[m,n], has modes M and N,
    // but step 1, A[k] * B[k,m] -> T[m], has no mode of A in its output.
    void expectTrinaryStep1WithoutModeOfANotSupported(hiptensorAlgo_t algo)
    {
        expectTrinaryNotSupported(makeTensor({'k'}, {8}, 1),
                                  makeTensor({'k', 'm'}, {8, 32}, 2),
                                  makeTensor({'n'}, {32}, 3),
                                  makeTensor({'m', 'n'}, {32, 32}, 0),
                                  algo);
    }

    // E[m,n] = sum_j,k A[m,k] * B[j,k] * C[n,j] with an f16 C: the kernels that run step 1 read
    // their second operand as f32, so none can read C in step 2.
    void expectTrinaryF16CNotSupported(hiptensorAlgo_t algo)
    {
        expectTrinaryNotSupported(makeTensor({'m', 'k'}, {32, 8}, 1),
                                  makeTensor({'j', 'k'}, {32, 8}, 2),
                                  makeTensor({'n', 'j'}, {32, 32}, 3),
                                  makeTensor({'m', 'n'}, {32, 32}, 0),
                                  algo,
                                  HIPTENSOR_R_16F);
    }
} // namespace

// D[m,n] = A[m] * B[n] contracts no mode. The actor-critic table has no kernel for an A with a
// single mode.
TEST(ActorCriticSelectionTest, ProblemWithoutTableKernelIsPlannedAndRun)
{
    int64_t const M = 32, N = 32;
    auto          a = makeTensor({'m'}, {M}, 1);
    auto          b = makeTensor({'n'}, {N}, 2);
    auto          d = makeTensor({'m', 'n'}, {M, N}, 0);

    auto expected = d;
    for(int64_t m = 0; m < M; m++)
    {
        for(int64_t n = 0; n < N; n++)
        {
            expected.at({m, n}) = alphaValue * a.at({m}) * b.at({n});
        }
    }
    planRunAndCheck(a, b, d, expected.data, HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(TrinarySelectionTest, SelectedKernelRunsBothStepsDefault)
{
    planRunAndCheckTrinary(HIPTENSOR_ALGO_DEFAULT);
}

TEST(TrinarySelectionTest, SelectedKernelRunsBothStepsActorCritic)
{
    planRunAndCheckTrinary(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(ModeGroupSelectionTest, WithoutModeOfANotSupportedDefault)
{
    expectWithoutModeOfANotSupported(HIPTENSOR_ALGO_DEFAULT);
}

TEST(ModeGroupSelectionTest, WithoutModeOfANotSupportedActorCritic)
{
    expectWithoutModeOfANotSupported(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(ModeGroupSelectionTest, WithoutModeOfBNotSupportedDefault)
{
    expectWithoutModeOfBNotSupported(HIPTENSOR_ALGO_DEFAULT);
}

TEST(ModeGroupSelectionTest, WithoutModeOfBNotSupportedActorCritic)
{
    expectWithoutModeOfBNotSupported(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(ModeGroupSelectionTest, TrinaryStep1WithoutModeOfANotSupportedDefault)
{
    expectTrinaryStep1WithoutModeOfANotSupported(HIPTENSOR_ALGO_DEFAULT);
}

TEST(ModeGroupSelectionTest, TrinaryStep1WithoutModeOfANotSupportedActorCritic)
{
    expectTrinaryStep1WithoutModeOfANotSupported(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(ModeGroupSelectionTest, SevenContractedModesNotSupportedDefault)
{
    expectSevenContractedModesNotSupported(HIPTENSOR_ALGO_DEFAULT);
}

TEST(ModeGroupSelectionTest, SevenContractedModesNotSupportedActorCritic)
{
    expectSevenContractedModesNotSupported(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(TrinaryTypeSelectionTest, CWithAnotherTypeThanBNotSupportedDefault)
{
    expectTrinaryF16CNotSupported(HIPTENSOR_ALGO_DEFAULT);
}

TEST(TrinaryTypeSelectionTest, CWithAnotherTypeThanBNotSupportedActorCritic)
{
    expectTrinaryF16CNotSupported(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

TEST(ActorCriticRowMajorTablesTest, TableKernelThatCannotRunTheProblemIsReplaced)
{
    if(!usesRowMajorTables())
    {
        GTEST_SKIP() << rowMajorTablesOnly;
    }
    planRunAndCheckMatrixProduct(HIPTENSOR_ALGO_ACTOR_CRITIC);
}

// The table is consulted for step 2, whose first input is T, contiguous along m.
TEST(ActorCriticRowMajorTablesTest, TrinaryTableKernelThatCannotRunTheStepsIsReplaced)
{
    if(!usesRowMajorTables())
    {
        GTEST_SKIP() << rowMajorTablesOnly;
    }
    planRunAndCheckTrinary(HIPTENSOR_ALGO_ACTOR_CRITIC);
}
