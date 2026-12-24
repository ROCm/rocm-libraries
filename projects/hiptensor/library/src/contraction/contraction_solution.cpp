/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include <algorithm>
#include <new>
#include <optional>

#include "contraction_solution.hpp"
#include "hash.hpp"
#include "hiptensor_options.hpp"

namespace hiptensor
{
    bool ContractionModeGroups::fitKernels() const
    {
        return numM >= 1 && numM <= std::size_t(MaxNumDimsM) && numN >= 1
               && numN <= std::size_t(MaxNumDimsN) && numK <= std::size_t(MaxNumDimsK);
    }

    ContractionModeGroups contractionModeGroups(std::vector<int32_t> const& modesA,
                                                std::vector<int32_t> const& modesB,
                                                std::vector<int32_t> const& modesD)
    {
        auto contains = [](std::vector<int32_t> const& modes, int32_t mode) {
            return std::find(modes.cbegin(), modes.cend(), mode) != modes.cend();
        };
        ContractionModeGroups groups;
        for(auto mode : modesD)
        {
            if(contains(modesA, mode))
            {
                groups.numM++;
            }
            else if(contains(modesB, mode))
            {
                groups.numN++;
            }
        }
        for(auto mode : modesA)
        {
            groups.numK += contains(modesB, mode) ? 1 : 0;
        }
        return groups;
    }

    std::optional<std::array<std::vector<std::size_t>, 8>>
        normalizeTensorModes(std::vector<std::size_t> const& a_ms_ks_lengths,
                             std::vector<std::size_t> const& a_ms_ks_strides,
                             std::vector<int32_t> const&     a_ms_ks_modes,
                             std::vector<std::size_t> const& b_ns_ks_lengths,
                             std::vector<std::size_t> const& b_ns_ks_strides,
                             std::vector<int32_t> const&     b_ns_ks_modes,
                             std::vector<std::size_t> const& ds_ms_ns_lengths,
                             std::vector<std::size_t> const& ds_ms_ns_strides,
                             std::vector<int32_t> const&     ds_ms_ns_modes,
                             std::vector<std::size_t> const& e_ms_ns_lengths,
                             std::vector<std::size_t> const& e_ms_ns_strides,
                             std::vector<int32_t> const&     e_ms_ns_modes)
    {
        // The tables below hold at most MaxNumDimsM M, MaxNumDimsN N and MaxNumDimsK K modes,
        // and the padding of the M and N groups copies the stride of the mode before it, so each
        // of these groups needs a mode. Other problems have no normalized form. A mode that only
        // one tensor carries is left out if its extent is 1 (it moves no element); otherwise the
        // problem has no normalized form either.
        if(a_ms_ks_lengths.size() != a_ms_ks_modes.size()
           || a_ms_ks_strides.size() != a_ms_ks_modes.size()
           || b_ns_ks_lengths.size() != b_ns_ks_modes.size()
           || b_ns_ks_strides.size() != b_ns_ks_modes.size()
           || e_ms_ns_lengths.size() != e_ms_ns_modes.size()
           || e_ms_ns_strides.size() != e_ms_ns_modes.size())
        {
            return std::nullopt;
        }
        auto contains = [](std::vector<int32_t> const& modes, int32_t mode) {
            return std::find(modes.cbegin(), modes.cend(), mode) != modes.cend();
        };
        for(std::size_t i = 0; i < e_ms_ns_modes.size(); i++)
        {
            auto mode = e_ms_ns_modes[i];
            if(!contains(a_ms_ks_modes, mode) && !contains(b_ns_ks_modes, mode)
               && e_ms_ns_lengths[i] != 1)
            {
                return std::nullopt;
            }
        }
        if(!contractionModeGroups(a_ms_ks_modes, b_ns_ks_modes, e_ms_ns_modes).fitKernels())
        {
            return std::nullopt;
        }

        std::vector<std::size_t> normal_a_ms_ks_lengths(MaxNumDimsM + MaxNumDimsK, 1);
        std::vector<std::size_t> normal_a_ms_ks_strides(MaxNumDimsM + MaxNumDimsK, 1);
        std::vector<int32_t>     normal_a_ms_ks_modes(MaxNumDimsM + MaxNumDimsK, -1);
        std::vector<std::size_t> normal_b_ns_ks_lengths(MaxNumDimsK + MaxNumDimsN, 1);
        std::vector<std::size_t> normal_b_ns_ks_strides(MaxNumDimsK + MaxNumDimsN, 1);
        std::vector<int32_t>     normal_b_ns_ks_modes(MaxNumDimsK + MaxNumDimsN, -1);
        std::vector<std::size_t> normal_ds_ms_ns_lengths(MaxNumDimsM + MaxNumDimsN, 1);
        std::vector<std::size_t> normal_ds_ms_ns_strides(MaxNumDimsM + MaxNumDimsN, 1);
        std::vector<std::size_t> normal_e_ms_ns_lengths(MaxNumDimsM + MaxNumDimsN, 1);
        std::vector<std::size_t> normal_e_ms_ns_strides(MaxNumDimsM + MaxNumDimsN, 1);
        std::vector<int32_t>     normal_e_ms_ns_modes(MaxNumDimsM + MaxNumDimsN, -1);
        int                      mOffset = 0;
        int                      nOffset = 0;

        // reorder m, n in A, B
        for(int i = 0; i < e_ms_ns_modes.size(); i++)
        {
            if(auto aIt = std::find(a_ms_ks_modes.cbegin(), a_ms_ks_modes.cend(), e_ms_ns_modes[i]);
               aIt != a_ms_ks_modes.cend())
            {
                auto offset                     = std::distance(a_ms_ks_modes.cbegin(), aIt);
                normal_a_ms_ks_modes[mOffset]   = a_ms_ks_modes[offset];
                normal_a_ms_ks_lengths[mOffset] = a_ms_ks_lengths[offset];
                normal_a_ms_ks_strides[mOffset] = a_ms_ks_strides[offset];
                mOffset++;
            }
            else if(auto bIt
                    = std::find(b_ns_ks_modes.cbegin(), b_ns_ks_modes.cend(), e_ms_ns_modes[i]);
                    bIt != b_ns_ks_modes.cend())
            {
                auto offset                     = std::distance(b_ns_ks_modes.cbegin(), bIt);
                normal_b_ns_ks_modes[nOffset]   = b_ns_ks_modes[offset];
                normal_b_ns_ks_lengths[nOffset] = b_ns_ks_lengths[offset];
                normal_b_ns_ks_strides[nOffset] = b_ns_ks_strides[offset];
                nOffset++;
            }
        }

        assert(mOffset > 0 && nOffset > 0);
        for(; mOffset < MaxNumDimsM; mOffset++)
        {
            normal_a_ms_ks_lengths[mOffset] = 1;
            normal_a_ms_ks_strides[mOffset] = normal_a_ms_ks_strides[mOffset - 1];
        }
        for(; nOffset < MaxNumDimsN; nOffset++)
        {
            normal_b_ns_ks_lengths[nOffset] = 1;
            normal_b_ns_ks_strides[nOffset] = normal_b_ns_ks_strides[nOffset - 1];
        }

        // reorder k in A, B - Do not check if A and B have same k here.
        for(int i = 0; i < a_ms_ks_modes.size(); i++)
        {
            if(auto it = std::find(b_ns_ks_modes.cbegin(), b_ns_ks_modes.cend(), a_ms_ks_modes[i]);
               it != b_ns_ks_modes.cend())
            {
                normal_a_ms_ks_modes[mOffset]   = a_ms_ks_modes[i];
                normal_a_ms_ks_lengths[mOffset] = a_ms_ks_lengths[i];
                normal_a_ms_ks_strides[mOffset] = a_ms_ks_strides[i];
                mOffset++;

                auto bOffset                    = std::distance(b_ns_ks_modes.cbegin(), it);
                normal_b_ns_ks_modes[nOffset]   = b_ns_ks_modes[bOffset];
                normal_b_ns_ks_lengths[nOffset] = b_ns_ks_lengths[bOffset];
                normal_b_ns_ks_strides[nOffset] = b_ns_ks_strides[bOffset];
                nOffset++;
            }
        }

        assert(mOffset > 0 && nOffset > 0);
        for(; mOffset < MaxNumDimsM + MaxNumDimsK; mOffset++)
        {
            normal_a_ms_ks_lengths[mOffset] = 1;
            normal_a_ms_ks_strides[mOffset] = normal_a_ms_ks_strides[mOffset - 1];
        }
        for(; nOffset < MaxNumDimsN + MaxNumDimsK; nOffset++)
        {
            normal_b_ns_ks_lengths[nOffset] = 1;
            normal_b_ns_ks_strides[nOffset] = normal_b_ns_ks_strides[nOffset - 1];
        }

        // reorder m, n in D, E
        std::vector<int32_t> contraction_result_modes(MaxNumDimsM + MaxNumDimsN, -1);
        std::copy(normal_a_ms_ks_modes.cbegin(),
                  normal_a_ms_ks_modes.cbegin() + MaxNumDimsM,
                  contraction_result_modes.begin());
        std::copy(normal_b_ns_ks_modes.cbegin(),
                  normal_b_ns_ks_modes.cbegin() + MaxNumDimsN,
                  contraction_result_modes.begin() + MaxNumDimsM);

        for(int i = 0; i < contraction_result_modes.size(); i++)
        {
            auto it = std::find(
                e_ms_ns_modes.cbegin(), e_ms_ns_modes.cend(), contraction_result_modes[i]);
            if(it != e_ms_ns_modes.cend())
            {
                auto offset               = std::distance(e_ms_ns_modes.cbegin(), it);
                normal_e_ms_ns_lengths[i] = e_ms_ns_lengths[offset];
                normal_e_ms_ns_strides[i] = e_ms_ns_strides[offset];
            }
            else
            {
                normal_e_ms_ns_lengths[i] = 1;
                normal_e_ms_ns_strides[i] = (i > 0) ? normal_e_ms_ns_strides[i - 1] : 1;
            }
        }

        // reorder m, n in D by D's own modes: D may be laid out differently from E.
        // A D given without modes carries E's modes. Without D (scale contractions),
        // D mirrors E.
        auto const& ds_modes = ds_ms_ns_modes.empty() ? e_ms_ns_modes : ds_ms_ns_modes;
        if(ds_ms_ns_lengths.size() != ds_modes.size() || ds_ms_ns_strides.size() != ds_modes.size())
        {
            normal_ds_ms_ns_lengths = normal_e_ms_ns_lengths;
            normal_ds_ms_ns_strides = normal_e_ms_ns_strides;
        }
        else
        {
            for(int i = 0; i < contraction_result_modes.size(); i++)
            {
                auto it
                    = std::find(ds_modes.cbegin(), ds_modes.cend(), contraction_result_modes[i]);
                if(it != ds_modes.cend())
                {
                    auto offset                = std::distance(ds_modes.cbegin(), it);
                    normal_ds_ms_ns_lengths[i] = ds_ms_ns_lengths[offset];
                    normal_ds_ms_ns_strides[i] = ds_ms_ns_strides[offset];
                }
                else
                {
                    normal_ds_ms_ns_lengths[i] = 1;
                    normal_ds_ms_ns_strides[i] = (i > 0) ? normal_ds_ms_ns_strides[i - 1] : 1;
                }
            }
        }

        return std::array<std::vector<std::size_t>, 8>{
            normal_a_ms_ks_lengths,
            normal_a_ms_ks_strides,
            normal_b_ns_ks_lengths,
            normal_b_ns_ks_strides,
            normal_ds_ms_ns_lengths,
            normal_ds_ms_ns_strides,
            normal_e_ms_ns_lengths,
            normal_e_ms_ns_strides,
        };
    }

    bool isPackedColMajorLayout(std::vector<std::size_t> const& strides,
                                std::vector<std::size_t> const& lengths)
    {
        if(strides.size() != lengths.size())
        {
            return false;
        }

        // Unit-length modes never contribute to an offset, so their strides are free.
        std::size_t packedStride = 1;
        for(std::size_t i = 0; i < lengths.size(); i++)
        {
            if(lengths[i] == 1)
            {
                continue;
            }
            if(strides[i] != packedStride)
            {
                return false;
            }
            packedStride *= lengths[i];
        }
        return true;
    }

    std::vector<std::size_t>
        applyCKColMajorStridesOptimizationForContraction(std::vector<std::size_t> const& lengths)
    {
        std::vector<std::size_t> strides(lengths.size(), 1);
        // Assign second half of strides
        int stride = 1;
        for(int s = strides.size() / 2 - 1; s >= 0; s--)
        {
            strides[s] = stride;
            stride *= lengths[s];
        }

        // Assign first half of strides
        for(int s = strides.size() - 1; s > static_cast<int>(strides.size()) / 2 - 1; s--)
        {
            strides[s] = stride;
            stride *= lengths[s];
        }
        return strides;
    }

    ContractionSolution::ContractionSolution(
        std::unique_ptr<ck::tensor_operation::device::BaseOperator>&& deviceOp,
        std::unique_ptr<ContractionSolutionParams>&&                  params)
        : mParams(std::move(params))
        , mDeviceOp(std::move(deviceOp))
    {
    }

    std::tuple<hiptensorStatus_t, float>
        ContractionSolution::operator()(void const*                alpha,
                                        void const*                A,
                                        void const*                B,
                                        void const*                beta,
                                        void const*                D,
                                        void*                      E,
                                        std::vector<std::size_t>   a_ms_ns_lengths,
                                        std::vector<std::size_t>   a_ms_ks_strides,
                                        std::vector<int32_t>       a_ms_ks_modes,
                                        std::vector<std::size_t>   b_ns_ks_lengths,
                                        std::vector<std::size_t>   b_ns_ks_strides,
                                        std::vector<int32_t>       b_ns_ks_modes,
                                        std::vector<std::size_t>   ds_ms_ns_lengths,
                                        std::vector<std::size_t>   ds_ms_ns_strides,
                                        std::vector<int32_t>       ds_ms_ns_modes,
                                        std::vector<std::size_t>   e_ms_ns_lengths,
                                        std::vector<std::size_t>   e_ms_ns_strides,
                                        std::vector<int32_t>       e_ms_ns_modes,
                                        ContractionUnaryOps const& unaryOps,
                                        void*                      workspacePtr,
                                        unsigned long              workspaceSize,
                                        StreamConfig const& streamConfig /*= StreamConfig{}*/,
                                        ContractionMetrics* metrics /*= nullptr*/) const
    {
        ContractionArgs args;
        try
        {
            args = makeArgs(alpha,
                            A,
                            B,
                            beta,
                            D,
                            E,
                            a_ms_ns_lengths,
                            a_ms_ks_strides,
                            a_ms_ks_modes,
                            b_ns_ks_lengths,
                            b_ns_ks_strides,
                            b_ns_ks_modes,
                            ds_ms_ns_lengths,
                            ds_ms_ns_strides,
                            ds_ms_ns_modes,
                            e_ms_ns_lengths,
                            e_ms_ns_strides,
                            e_ms_ns_modes,
                            unaryOps,
                            workspacePtr);
        }
        catch(std::bad_alloc const&)
        {
            // Some device ops allocate device scratch buffers while building their arguments.
            return {HIPTENSOR_STATUS_ALLOC_FAILED, -1.0f};
        }

        if(metrics != nullptr)
        {
            *metrics = args.mMetrics;
        }

        if(!args.mValid)
        {
            return {HIPTENSOR_STATUS_INTERNAL_ERROR, -1.0f};
        }

        if(args.mMetrics.mWorkspaceSize > workspaceSize)
        {
            return {HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE, -1.0f};
        }

        auto time = args.mInvokerPtr->Run(args.mInvokerArgPtr.get(), streamConfig);

        return {HIPTENSOR_STATUS_SUCCESS, time};
    }

    std::unique_ptr<ContractionSolutionParams> const& ContractionSolution::params() const
    {
        return mParams;
    }

    size_t ContractionSolution::uid() const
    {
        // Platform-stable uid: hash the kernel type string (via FNV-1a in Hash{})
        // together with the data-type / op parameters so that distinct CK template
        // instantiations that share the same geometry (GetTypeString) but differ in
        // data types still produce distinct uids.
        auto const& params = mParams;
        return Hash{}(mDeviceOp->GetTypeString(),
                      params->typeA(),
                      params->typeB(),
                      params->typeC(),
                      params->typeD(),
                      params->typeCompute(),
                      params->opA(),
                      params->opB(),
                      params->opCDE());
    }

    std::string ContractionSolution::kernelName() const
    {
        return mDeviceOp->GetTypeString();
    }

    namespace
    {
        // Whether the kernels can address the problem's modes, as normalizeTensorModes checks:
        // an output mode that neither input carries must have extent 1 (it moves no element and
        // is left out), and the M, N and K groups must fit the kernels (see contractionModeGroups).
        bool fitsModeGroups(ContractionProblem const& problem)
        {
            auto isModeOf = [](std::vector<int32_t> const& modes, int32_t mode) {
                return std::find(modes.begin(), modes.end(), mode) != modes.end();
            };
            if(problem.eLengths.size() != problem.eModes.size())
            {
                return false;
            }
            for(std::size_t i = 0; i < problem.eModes.size(); i++)
            {
                auto mode = problem.eModes[i];
                if(!isModeOf(problem.aModes, mode) && !isModeOf(problem.bModes, mode)
                   && problem.eLengths[i] != 1)
                {
                    return false;
                }
            }
            return contractionModeGroups(problem.aModes, problem.bModes, problem.eModes)
                .fitKernels();
        }
    } // namespace

    std::optional<std::size_t> runnableWorkspaceSize(ContractionSolution const& solution,
                                                     ContractionProblem const&  problem)
    {
        if(!fitsModeGroups(problem))
        {
            return std::nullopt;
        }

        // The kernel reads the scalars in its compute type. Their values don't affect whether
        // it can run the problem.
        auto const computeType = solution.params()->typeCompute();
        ScalarData alpha;
        ScalarData beta;
        writeVal(&alpha, computeType, ScalarData(computeType, 1.0));
        writeVal(&beta, computeType, ScalarData(computeType, 1.0));

        // Without data pointers the arguments only describe the problem: nothing is allocated
        // or launched.
        auto args = solution.makeArgs(&alpha,
                                      nullptr,
                                      nullptr,
                                      &beta,
                                      nullptr,
                                      nullptr,
                                      problem.aLengths,
                                      problem.aStrides,
                                      problem.aModes,
                                      problem.bLengths,
                                      problem.bStrides,
                                      problem.bModes,
                                      problem.dLengths,
                                      problem.dStrides,
                                      problem.dModes,
                                      problem.eLengths,
                                      problem.eStrides,
                                      problem.eModes,
                                      problem.unaryOps,
                                      nullptr);
        if(!args.mValid)
        {
            return std::nullopt;
        }
        return args.mMetrics.mWorkspaceSize;
    }

    hiptensorStatus_t keepRunnableSolutions(std::vector<ContractionSolution*>&     candidates,
                                            std::vector<ContractionProblem> const& problems,
                                            uint64_t workspaceSizeLimit)
    {
        bool needsMoreWorkspace = false;
        auto cannotRun          = [&](ContractionSolution const* solution) {
            bool fits = true;
            for(auto const& problem : problems)
            {
                auto workspaceSize = runnableWorkspaceSize(*solution, problem);
                if(!workspaceSize)
                {
                    return true;
                }
                fits = fits && *workspaceSize <= workspaceSizeLimit;
            }
            needsMoreWorkspace = needsMoreWorkspace || !fits;
            return !fits;
        };
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(), cannotRun),
                         candidates.end());

        if(!candidates.empty())
        {
            return HIPTENSOR_STATUS_SUCCESS;
        }
        return needsMoreWorkspace ? HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE
                                  : HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    std::optional<std::size_t>
        candidatesWorkspaceSize(std::vector<ContractionSolution*> const& candidates,
                                std::vector<ContractionProblem> const&   problems,
                                bool                                     least)
    {
        std::optional<std::size_t> result;
        for(auto const* solution : candidates)
        {
            std::optional<std::size_t> needed = 0u;
            for(auto const& problem : problems)
            {
                auto workspaceSize = runnableWorkspaceSize(*solution, problem);
                if(!workspaceSize)
                {
                    needed.reset();
                    break;
                }
                needed = std::max(*needed, *workspaceSize);
            }
            if(needed)
            {
                result = !result ? *needed
                         : least ? std::min(*result, *needed)
                                 : std::max(*result, *needed);
            }
        }
        return result;
    }
} // namespace hiptensor
