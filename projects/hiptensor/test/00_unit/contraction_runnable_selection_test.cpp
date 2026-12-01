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
    // problem) and needs workspaceBytes of workspace for the others.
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

        ContractionArgs makeArgs(void const*,
                                 void const*,
                                 void const*,
                                 void const*,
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

    private:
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
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH || status == HIPTENSOR_STATUS_NOT_SUPPORTED)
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
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH || status == HIPTENSOR_STATUS_NOT_SUPPORTED)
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
