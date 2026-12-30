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

// The reduction planner of the KE backend (see ke_reduce.hpp).

#include <algorithm>
#include <string>
#include <vector>

#include "../kpack/magic.hpp"
#include "data_types.hpp"
#include "ke_common.hpp"
#include "ke_reduce.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace
        {
            using backend::Buffers;
            using backend::IPrepared;
            using backend::ISolution;
            using backend::KernelId;
            using backend::LaunchConfig;
            using backend::OpKind;
            using backend::PlanContext;
            using backend::Problem;
            using backend::Scalars;
            using backend::Verdict;

            constexpr int64_t kIndex32Limit = int64_t(1) << 31;
            // Reduced elements a thread takes at least, when the reduction is split.
            constexpr int64_t kMinPerThread = 64;
            // Most slices of a split reduction (the workgroups' y index).
            constexpr int64_t kMaxSplit = 4096;
            // Workspace alignment.
            constexpr uint64_t kWorkAlign = 256;

            // The data types of the API's reductions: A, C and D of one type; f32 accumulation
            // for 16-bit data (with a 16-bit or f32 compute type) and f32, f64 for f64.
            bool reductionRow(Problem const& p)
            {
                auto const ta = p.t[0].type;
                if(p.t[2].type != ta || p.t[3].type != ta)
                {
                    return false;
                }
                switch(ta)
                {
                case HIPTENSOR_R_16F:
                    return p.compute == HIPTENSOR_COMPUTE_DESC_16F
                           || p.compute == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_R_16BF:
                    return p.compute == HIPTENSOR_COMPUTE_DESC_16BF
                           || p.compute == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_R_32F:
                    return p.compute == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_R_64F:
                    return p.compute == HIPTENSOR_COMPUTE_DESC_64F;
                default:
                    return false;
                }
            }

            struct KeptDim
            {
                int64_t extent = 1, strideA = 0, strideC = 0, strideD = 0;
            };
            struct RedDim
            {
                int64_t extent = 1, strideA = 0;
            };

            struct ReducePlan
            {
                ReduceArgs    args;
                ReduceVariant variant;
                uint64_t      workspace = 0;
            };

            // Plans a reduction; `split`: the split solution (workspace, slices over the
            // workgroups) or the direct one. False with `reason` set when KE declines it (the
            // split solution also when splitting does not pay).
            bool planReduce(Problem const& p, bool split, ReducePlan& plan, std::string& reason)
            {
                if(p.kind != OpKind::Reduction)
                {
                    reason = "not a reduction";
                    return false;
                }
                auto const &A = p.t[0], &C = p.t[2], &D = p.t[3];
                if(!isRealType(A.type) || !reductionRow(p))
                {
                    reason = "data type combination not supported";
                    return false;
                }
                if(!isBinaryOperator(p.opReduce) || !isUnaryOperator(A.unaryOp)
                   || (C.present && !isUnaryOperator(C.unaryOp)))
                {
                    reason = "operator not supported";
                    return false;
                }
                if(D.unaryOp != HIPTENSOR_OP_IDENTITY && D.unaryOp != HIPTENSOR_OP_UNKNOWN)
                {
                    reason = "an operator on the output tensor is not supported";
                    return false;
                }

                // kept dimensions: D's modes, with A's and C's strides; reduced: A's other modes
                auto findMode = [](backend::TensorArg const& t, int32_t mode, int64_t& stride) {
                    for(int i = 0; i < t.numModes(); i++)
                    {
                        if(t.modes[i] == mode)
                        {
                            stride = t.strides[i];
                            return t.extents[i];
                        }
                    }
                    return int64_t(-1);
                };
                std::vector<KeptDim> kept;
                for(int d = 0; d < D.numModes(); d++)
                {
                    KeptDim k;
                    k.extent   = D.extents[d];
                    k.strideD  = D.strides[d];
                    int64_t sa = 0, sc = 0;
                    auto    ea = findMode(A, D.modes[d], sa);
                    if(ea != k.extent)
                    {
                        reason = "a mode of D is not a mode of A of the same extent";
                        return false;
                    }
                    k.strideA = sa;
                    if(C.present)
                    {
                        if(findMode(C, D.modes[d], sc) != k.extent)
                        {
                            reason = "C is not laid out over D's modes";
                            return false;
                        }
                        k.strideC = sc;
                    }
                    else
                    {
                        k.strideC = k.strideD;
                    }
                    kept.push_back(k);
                }
                std::vector<RedDim> red;
                for(int m = 0; m < A.numModes(); m++)
                {
                    int64_t s = 0;
                    if(findMode(D, A.modes[m], s) < 0)
                    {
                        red.push_back({A.extents[m], A.strides[m]});
                    }
                }

                // drop unit dimensions, order (D's fastest first, A's fastest first) and merge the
                // contiguous ones
                kept.erase(std::remove_if(kept.begin(),
                                          kept.end(),
                                          [](KeptDim const& k) { return k.extent == 1; }),
                           kept.end());
                red.erase(std::remove_if(red.begin(),
                                         red.end(),
                                         [](RedDim const& r) { return r.extent == 1; }),
                          red.end());
                std::stable_sort(kept.begin(), kept.end(), [](auto const& a, auto const& b) {
                    return a.strideD < b.strideD;
                });
                std::stable_sort(red.begin(), red.end(), [](auto const& a, auto const& b) {
                    return a.strideA < b.strideA;
                });
                std::vector<KeptDim> keptMerged;
                for(auto const& k : kept)
                {
                    if(!keptMerged.empty())
                    {
                        auto& l = keptMerged.back();
                        if(k.strideA == l.strideA * l.extent && k.strideC == l.strideC * l.extent
                           && k.strideD == l.strideD * l.extent)
                        {
                            l.extent *= k.extent;
                            continue;
                        }
                    }
                    keptMerged.push_back(k);
                }
                std::vector<RedDim> redMerged;
                for(auto const& r : red)
                {
                    if(!redMerged.empty()
                       && r.strideA == redMerged.back().strideA * redMerged.back().extent)
                    {
                        redMerged.back().extent *= r.extent;
                        continue;
                    }
                    redMerged.push_back(r);
                }
                if(keptMerged.size() > static_cast<size_t>(kRedMaxDims)
                   || redMerged.size() > static_cast<size_t>(kRedMaxDims))
                {
                    reason = "more than " + std::to_string(kRedMaxDims)
                             + " kept or reduced dimensions after merging contiguous modes";
                    return false;
                }

                int64_t nOut = 1, nRed = 1;
                for(auto const& k : keptMerged)
                {
                    nOut *= k.extent;
                }
                for(auto const& r : redMerged)
                {
                    nRed *= r.extent;
                }
                bool const idx64 = nOut >= kIndex32Limit || nRed >= kIndex32Limit;
                bool const f64   = A.type == HIPTENSOR_R_64F;

                plan       = ReducePlan{};
                auto& a    = plan.args;
                a.nOut     = nOut;
                a.nRed     = nRed;
                a.keptRank = static_cast<int32_t>(keptMerged.size());
                a.redRank  = static_cast<int32_t>(redMerged.size());
                a.typeA    = A.type;
                a.typeC    = C.present ? C.type : D.type;
                a.typeD    = D.type;
                a.opA      = A.unaryOp;
                a.opC      = C.present ? C.unaryOp : HIPTENSOR_OP_IDENTITY;
                a.opReduce = p.opReduce;
                for(size_t d = 0; d < keptMerged.size(); d++)
                {
                    a.keptExtent[d]  = keptMerged[d].extent;
                    a.keptStrideA[d] = keptMerged[d].strideA;
                    a.keptStrideC[d] = keptMerged[d].strideC;
                    a.keptStrideD[d] = keptMerged[d].strideD;
                    if(!idx64)
                    {
                        auto const m = kpack::magicU31(static_cast<uint32_t>(keptMerged[d].extent));
                        a.keptMagic[d] = m.first;
                        a.keptShift[d] = m.second;
                    }
                }
                for(size_t d = 0; d < redMerged.size(); d++)
                {
                    a.redExtent[d]  = redMerged[d].extent;
                    a.redStrideA[d] = redMerged[d].strideA;
                    if(!idx64)
                    {
                        auto const m  = kpack::magicU31(static_cast<uint32_t>(redMerged[d].extent));
                        a.redMagic[d] = m.first;
                        a.redShift[d] = m.second;
                    }
                }

                // a group of threads per output when A's fastest mode is reduced (its loads
                // coalesce along that mode), one thread per output otherwise
                bool const rowForm = !redMerged.empty() && redMerged.front().strideA == 1;
                int        group   = 1;
                if(rowForm)
                {
                    while(group < 32 && group < nRed)
                    {
                        group *= 2;
                    }
                }
                a.group          = group;
                a.groupsPerBlock = kRedBlock / group;

                // slices of the reduced elements when the outputs leave the device idle
                int64_t const cus    = std::max<int64_t>(p.device.cuCount, 1);
                int64_t const target = cus * 2048; // threads that keep the device busy
                int64_t       slices = 1;
                if(nOut * group < target)
                {
                    slices = std::min<int64_t>((target + nOut * group - 1) / (nOut * group),
                                               nRed / (group * kMinPerThread));
                    slices = std::clamp<int64_t>(slices, 1, kMaxSplit);
                }
                if(split && slices == 1)
                {
                    reason = "splitting the reduction does not pay";
                    return false;
                }
                if(!split)
                {
                    slices = 1;
                }
                a.sliceLen = (std::max<int64_t>(nRed, 1) + slices - 1) / slices;
                a.split    = static_cast<int32_t>((std::max<int64_t>(nRed, 1) + a.sliceLen - 1)
                                               / a.sliceLen);
                if((nOut + a.groupsPerBlock - 1) / a.groupsPerBlock >= kIndex32Limit)
                {
                    reason = "too many outputs for one launch";
                    return false;
                }
                plan.variant.f64   = f64;
                plan.variant.idx64 = idx64;
                if(a.split > 1)
                {
                    uint64_t const bytes = uint64_t(a.split) * uint64_t(nOut) * (f64 ? 8 : 4);
                    plan.workspace       = (bytes + kWorkAlign - 1) / kWorkAlign * kWorkAlign;
                }
                return true;
            }

            std::string specKey(ReducePlan const& plan)
            {
                auto const& a = plan.args;
                return std::string("ke-reduce|") + (plan.variant.f64 ? "f64" : "f32") + "|"
                       + (plan.variant.idx64 ? "idx64" : "idx32") + "|g" + std::to_string(a.group)
                       + "|s" + std::to_string(a.split);
            }

            class ReducePrepared final : public IPrepared
            {
            public:
                ReducePrepared(ReducePlan plan, hiptensorDataType_t scalarType)
                    : mPlan(std::move(plan))
                    , mScalarType(scalarType)
                    , mId(makeKernelId(specKey(mPlan)))
                {
                }

                KernelId const& kernelId() const override
                {
                    return mId;
                }

                uint64_t workspaceSize() const override
                {
                    return mPlan.workspace;
                }

                hiptensorStatus_t run(PlanContext const&  context,
                                      Scalars const&      scalars,
                                      Buffers const&      buffers,
                                      void*               workspace,
                                      uint64_t            workspaceSize,
                                      LaunchConfig const& cfg) const override
                {
                    if(scalars.alpha == nullptr || scalars.beta == nullptr)
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    ReduceArgs args = mPlan.args;
                    args.alpha      = readVal<double>(scalars.alpha, mScalarType);
                    args.beta       = readVal<double>(scalars.beta, mScalarType);
                    args.A          = buffers.A;
                    args.C          = buffers.C;
                    args.D          = buffers.out;
                    // a tensor whose scale is zero is not read and may be null
                    if(args.D == nullptr || (args.alpha != 0.0 && args.A == nullptr)
                       || (args.beta != 0.0 && args.C == nullptr))
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    if(mPlan.workspace > 0)
                    {
                        if(workspace == nullptr || workspaceSize < mPlan.workspace)
                        {
                            return HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE;
                        }
                        args.work = workspace;
                    }
                    if(args.nOut == 0)
                    {
                        return HIPTENSOR_STATUS_SUCCESS;
                    }
                    return launchReduce(args, mPlan.variant, cfg.stream) == hipSuccess
                               ? HIPTENSOR_STATUS_SUCCESS
                               : HIPTENSOR_STATUS_HIP_ERROR;
                }

            private:
                ReducePlan          mPlan;
                hiptensorDataType_t mScalarType;
                KernelId            mId;
            };

            class ReduceSolution final : public ISolution
            {
            public:
                explicit ReduceSolution(bool split)
                    : mSplit(split)
                    , mId(makeKernelId(split ? "ke-reduce-split" : "ke-reduce"))
                {
                }

                KernelId const& id() const override
                {
                    return mId;
                }

                Verdict admits(Problem const& problem) const override
                {
                    ReducePlan plan;
                    Verdict    verdict;
                    verdict.admits = planReduce(problem, mSplit, plan, verdict.reason);
                    return verdict;
                }

                uint64_t workspaceSize(Problem const& problem) const override
                {
                    ReducePlan  plan;
                    std::string reason;
                    return planReduce(problem, mSplit, plan, reason) ? plan.workspace : 0;
                }

                hiptensorStatus_t prepare(Problem const&              problem,
                                          PlanContext const&          context,
                                          std::unique_ptr<IPrepared>& out) const override
                {
                    ReducePlan  plan;
                    std::string reason;
                    if(!planReduce(problem, mSplit, plan, reason))
                    {
                        return HIPTENSOR_STATUS_NOT_SUPPORTED;
                    }
                    out = std::make_unique<ReducePrepared>(std::move(plan), problem.scalarType);
                    return HIPTENSOR_STATUS_SUCCESS;
                }

            private:
                bool     mSplit;
                KernelId mId;
            };
        } // namespace

        std::unique_ptr<ISolution> makeReduceSolution(bool split)
        {
            return std::make_unique<ReduceSolution>(split);
        }
    } // namespace ke
} // namespace hiptensor
