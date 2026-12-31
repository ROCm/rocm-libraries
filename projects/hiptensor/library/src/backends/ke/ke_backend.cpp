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

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "../common/autotune.hpp"
#include "../kpack/magic.hpp"
#include "data_types.hpp"
#include "ke_backend.hpp"
#include "ke_common.hpp"
#include "ke_ew.hpp"
#include "ke_ew_plan.hpp"
#include "ke_gemm.hpp"
#ifdef HIPTENSOR_ENABLE_KE_JIT
#include "ke_jit.hpp"
#endif
#include "ke_gett.hpp"
#include "ke_reduce.hpp"
#include "logger.hpp"
#include "plan_cache.hpp"
#include "platform.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace
        {
            using backend::Buffers;
            using backend::DeviceKey;
            using backend::IBackend;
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
            // The tiled kernel serves tiles of at least this extent along A and B.
            constexpr int64_t kTiledMinExtent = 16;

            bool isElementwise(OpKind kind)
            {
                return kind == OpKind::Permute || kind == OpKind::ElementwiseBinary
                       || kind == OpKind::ElementwiseTrinary;
            }

            // The data type rows of the API's elementwise operations that KE serves: those of
            // cuTENSOR 2.x that the rocKE backend served (ta, tb, tc: the inputs in the slots the
            // operation has; td: the output; sc: the scalars).
            //  - permutation: f16 data with f16 or f32 scalars, f32 with f32, f64 with f64; bf16
            //    into bf16 with bf16 or f32 scalars; f32 into f64 with f64 scalars;
            //  - binary (D of C's type): f16 or bf16 data with scalars of the data type or f32,
            //    f32 with f32, f64 with f64; an f32 A with an f16 C and f32 scalars; an f64 A with
            //    an f32 C and f64 scalars;
            //  - trinary (A, B and C of one type): f16, f32 or f64 data with scalars of the data
            //    type; f16 data with f32 scalars and bf16 data with bf16 or f32 scalars (D of C's
            //    type).
            bool elementwiseRow(OpKind              kind,
                                hiptensorDataType_t ta,
                                hiptensorDataType_t tb,
                                hiptensorDataType_t tc,
                                hiptensorDataType_t td,
                                hiptensorDataType_t sc)
            {
                auto const f16 = HIPTENSOR_R_16F, bf16 = HIPTENSOR_R_16BF, f32 = HIPTENSOR_R_32F,
                           f64 = HIPTENSOR_R_64F;
                switch(kind)
                {
                case OpKind::Permute:
                    return (ta == f16 && (sc == f16 || sc == f32)) || (ta == f32 && sc == f32)
                           || (ta == f64 && sc == f64)
                           || (ta == bf16 && td == bf16 && (sc == bf16 || sc == f32))
                           || (ta == f32 && td == f64 && sc == f64);
                case OpKind::ElementwiseBinary:
                    if(tc != td)
                    {
                        return false;
                    }
                    if(ta != tc)
                    {
                        return (ta == f32 && tc == f16 && sc == f32)
                               || (ta == f64 && tc == f32 && sc == f64);
                    }
                    return ((ta == f16 || ta == bf16) && (sc == ta || sc == f32))
                           || (ta == f32 && sc == f32) || (ta == f64 && sc == f64);
                case OpKind::ElementwiseTrinary:
                    if(ta != tb || ta != tc)
                    {
                        return false;
                    }
                    if(sc == ta && (ta == f16 || ta == f32 || ta == f64))
                    {
                        return true;
                    }
                    return td == tc
                           && ((ta == f16 && sc == f32)
                               || (ta == bf16 && (sc == bf16 || sc == f32)));
                default:
                    return false;
                }
            }

            // The problem slots of an elementwise operation's inputs, in kernel order, and the
            // scalar (0 alpha, 1 beta, 2 gamma) that scales each.
            std::vector<int> inputSlots(OpKind kind)
            {
                switch(kind)
                {
                case OpKind::Permute:
                    return {0};
                case OpKind::ElementwiseBinary:
                    return {0, 2};
                case OpKind::ElementwiseTrinary:
                    return {0, 1, 2};
                default:
                    return {};
                }
            }

            // One dimension of the output with every tensor's stride along it (inputs, then the
            // output); a stride of 0 broadcasts an input.
            struct Dim
            {
                int64_t extent = 1;
                int64_t stride[kEwMaxInputs + 1]{};
            };

            // Sets up the tiled kernel for the canonical dimensions of `plan` when an input is
            // contiguous along another dimension than the output and the tile's dimensions are
            // long enough; false otherwise (the generic kernel serves the problem).
            bool planTiled(EwPlan& plan)
            {
                auto&     a    = plan.args;
                int const rank = a.rank;
                if(rank < 2 || a.stride[kEwMaxInputs][0] != 1)
                {
                    return false;
                }
                // B: the dimension other than A along which the most inputs are contiguous
                int votes[kEwMaxDims] = {};
                for(int i = 0; i < a.nin; i++)
                {
                    for(int d = 1; d < rank; d++)
                    {
                        if(a.stride[i][d] == 1 && a.stride[i][0] != 1)
                        {
                            votes[d]++;
                        }
                    }
                }
                int const dimB
                    = static_cast<int>(std::max_element(votes + 1, votes + rank) - votes);
                if(votes[dimB] == 0 || a.extent[0] < kTiledMinExtent
                   || a.extent[dimB] < kTiledMinExtent)
                {
                    return false;
                }
                int64_t const tile   = plan.variant.f64 ? kEwTileF64 : kEwTileF32;
                int64_t const tilesA = (a.extent[0] + tile - 1) / tile;
                int64_t const tilesB = (a.extent[dimB] + tile - 1) / tile;
                int64_t const batch  = a.n / (a.extent[0] * a.extent[dimB]);
                if(tilesA * tilesB > (kIndex32Limit - 1) / batch)
                {
                    return false;
                }
                a.dimA       = 0;
                a.dimB       = dimB;
                a.stagedMask = 0;
                for(int i = 0; i < a.nin; i++)
                {
                    if(a.stride[i][dimB] == 1 && a.stride[i][0] != 1)
                    {
                        a.stagedMask |= 1 << i;
                    }
                }
                a.nbatch = 0;
                for(int d = 1; d < rank; d++)
                {
                    if(d != dimB)
                    {
                        a.batchDim[a.nbatch++] = d;
                    }
                }
                a.tilesA   = tilesA;
                a.tilesB   = tilesB;
                plan.tiled = true;
                plan.grid  = static_cast<uint32_t>(tilesA * tilesB * batch);
                return true;
            }

            // Plans `problem` (an elementwise operation). False with `reason` set when KE declines
            // it.
            bool planElementwise(Problem const& problem, EwPlan& plan, std::string& reason)
            {
                auto const& out   = problem.output();
                auto const  slots = inputSlots(problem.kind);
                int const   nin   = static_cast<int>(slots.size());
                if(nin == 0)
                {
                    reason = "not an elementwise operation";
                    return false;
                }
                if(out.unaryOp != HIPTENSOR_OP_IDENTITY && out.unaryOp != HIPTENSOR_OP_UNKNOWN)
                {
                    reason = "an operator on the output tensor is not supported";
                    return false;
                }
                if(problem.kind != OpKind::Permute
                   && (!isBinaryOperator(problem.opAB)
                       || (problem.kind == OpKind::ElementwiseTrinary
                           && !isBinaryOperator(problem.opABC))))
                {
                    reason = "binary operator not supported";
                    return false;
                }
                if(!isRealType(out.type) || !isRealType(problem.scalarType))
                {
                    reason = "complex data or scalars are not supported";
                    return false;
                }
                for(int slot : slots)
                {
                    auto const& in = problem.t[slot];
                    if(!isRealType(in.type))
                    {
                        reason = "complex data is not supported";
                        return false;
                    }
                    if(!isUnaryOperator(in.unaryOp))
                    {
                        reason = "unary operator not supported";
                        return false;
                    }
                }
                if(!elementwiseRow(problem.kind,
                                   problem.t[0].type,
                                   problem.t[1].type,
                                   problem.t[2].type,
                                   out.type,
                                   problem.scalarType))
                {
                    reason = "data type combination not supported";
                    return false;
                }

                // The output's modes, with each input's stride along them.
                auto extentOf = [](backend::TensorArg const& t, int32_t mode, int64_t& stride) {
                    for(int i = 0; i < t.numModes(); i++)
                    {
                        if(t.modes[i] == mode)
                        {
                            stride = t.strides[i];
                            return t.extents[i];
                        }
                    }
                    return int64_t(0);
                };
                std::vector<Dim> dims;
                int64_t          n = 1;
                for(int d = 0; d < out.numModes(); d++)
                {
                    Dim dim;
                    dim.extent               = out.extents[d];
                    dim.stride[kEwMaxInputs] = out.strides[d];
                    for(int i = 0; i < nin; i++)
                    {
                        int64_t stride = 0;
                        auto    extent = extentOf(problem.t[slots[i]], out.modes[d], stride);
                        if(extent != 0 && extent != dim.extent)
                        {
                            reason = "input and output extents differ";
                            return false;
                        }
                        dim.stride[i] = extent == 0 ? 0 : stride;
                    }
                    n *= dim.extent;
                    dims.push_back(dim);
                }
                for(int i = 0; i < nin; i++)
                {
                    auto const& in = problem.t[slots[i]];
                    for(int m = 0; m < in.numModes(); m++)
                    {
                        int64_t stride = 0;
                        if(extentOf(out, in.modes[m], stride) == 0 && in.extents[m] != 1)
                        {
                            reason = "an input mode is not an output mode";
                            return false;
                        }
                    }
                }

                // Drop unit dimensions, put the output's fastest first and merge the dimensions
                // every tensor walks contiguously.
                dims.erase(std::remove_if(dims.begin(),
                                          dims.end(),
                                          [](Dim const& d) { return d.extent == 1; }),
                           dims.end());
                std::stable_sort(dims.begin(), dims.end(), [](Dim const& a, Dim const& b) {
                    return a.stride[kEwMaxInputs] < b.stride[kEwMaxInputs];
                });
                std::vector<Dim> merged;
                for(auto const& d : dims)
                {
                    if(!merged.empty())
                    {
                        auto& last       = merged.back();
                        bool  contiguous = true;
                        for(int i = 0; i <= kEwMaxInputs; i++)
                        {
                            contiguous = contiguous && d.stride[i] == last.stride[i] * last.extent;
                        }
                        if(contiguous)
                        {
                            last.extent *= d.extent;
                            continue;
                        }
                    }
                    merged.push_back(d);
                }
                if(merged.size() > static_cast<size_t>(kEwMaxDims))
                {
                    reason = "more than " + std::to_string(kEwMaxDims)
                             + " dimensions after merging contiguous modes";
                    return false;
                }

                // 64-bit indexing when an element count or a tensor span needs it.
                bool idx64 = n >= kIndex32Limit;
                for(int i = 0; i <= kEwMaxInputs; i++)
                {
                    int64_t span = 0;
                    for(auto const& d : merged)
                    {
                        span += (d.extent - 1) * (d.stride[i] < 0 ? -d.stride[i] : d.stride[i]);
                    }
                    idx64 = idx64 || span >= kIndex32Limit;
                }

                bool f64 = problem.scalarType == HIPTENSOR_R_64F || out.type == HIPTENSOR_R_64F;
                for(int slot : slots)
                {
                    f64 = f64 || problem.t[slot].type == HIPTENSOR_R_64F;
                }

                plan       = EwPlan{};
                plan.slots = slots;
                auto& a    = plan.args;
                a.n        = n;
                a.rank     = static_cast<int32_t>(merged.size());
                a.nin      = nin;
                a.outType  = out.type;
                a.opAB     = problem.opAB;
                a.opABC    = problem.opABC;
                for(int i = 0; i < nin; i++)
                {
                    a.inType[i]  = problem.t[slots[i]].type;
                    a.unaryOp[i] = problem.t[slots[i]].unaryOp;
                }
                for(size_t d = 0; d < merged.size(); d++)
                {
                    a.extent[d] = merged[d].extent;
                    for(int i = 0; i <= kEwMaxInputs; i++)
                    {
                        a.stride[i][d] = merged[d].stride[i];
                    }
                    if(!idx64)
                    {
                        auto const magic = kpack::magicU31(static_cast<uint32_t>(merged[d].extent));
                        a.magic[d]       = magic.first;
                        a.shift[d]       = magic.second;
                    }
                }
                plan.variant.f64   = f64;
                plan.variant.idx64 = idx64;

                if(n > 0 && planTiled(plan))
                {
                    return true;
                }

                // One thread per element, a grid-stride loop past 64 workgroups per CU.
                int64_t const cus    = std::max<int64_t>(problem.device.cuCount, 1);
                int64_t const blocks = (n + kEwBlock - 1) / kEwBlock;
                plan.grid = static_cast<uint32_t>(std::clamp<int64_t>(blocks, 1, cus * 64));
                return true;
            }

            std::string specKey(EwPlan const& plan)
            {
                if(plan.tiled)
                {
                    return std::string("ke-ewt|") + (plan.variant.f64 ? "f64" : "f32");
                }
                return std::string("ke-ew|") + (plan.variant.f64 ? "f64" : "f32") + "|"
                       + (plan.variant.idx64 ? "idx64" : "idx32");
            }

            // The kernel name of a specialized elementwise launch.
            std::string jitKey(EwPlan const& plan)
            {
                return std::string("ke-ewj|") + (plan.variant.f64 ? "f64" : "f32") + "|"
                       + (plan.variant.idx64 ? "idx64" : "idx32");
            }

            class EwPrepared final : public IPrepared
            {
            public:
                EwPrepared(EwPlan plan, hiptensorDataType_t scalarType, hipFunction_t jit = nullptr)
                    : mPlan(std::move(plan))
                    , mScalarType(scalarType)
                    , mJit(jit)
                    , mId(makeKernelId(jit != nullptr ? jitKey(mPlan) : specKey(mPlan)))
                {
                }

                KernelId const& kernelId() const override
                {
                    return mId;
                }

                uint64_t workspaceSize() const override
                {
                    return 0;
                }

                hiptensorStatus_t run(PlanContext const&  context,
                                      Scalars const&      scalars,
                                      Buffers const&      buffers,
                                      void*               workspace,
                                      uint64_t            workspaceSize,
                                      LaunchConfig const& cfg) const override
                {
                    void const* const scalarOf[] = {scalars.alpha, scalars.beta, scalars.gamma};
                    void const* const bufferOf[] = {buffers.A, buffers.B, buffers.C};
                    EwArgs            args       = mPlan.args;
                    for(int i = 0; i < args.nin; i++)
                    {
                        int const slot = mPlan.slots[i];
                        if(scalarOf[slot] == nullptr)
                        {
                            return HIPTENSOR_STATUS_NOT_INITIALIZED;
                        }
                        args.scale[i] = readVal<double>(scalarOf[slot], mScalarType);
                        args.in[i]    = bufferOf[slot];
                        // a tensor whose scale is zero is not read and may be null
                        if(args.scale[i] != 0.0 && args.in[i] == nullptr)
                        {
                            return HIPTENSOR_STATUS_NOT_INITIALIZED;
                        }
                    }
                    args.out = buffers.out;
                    if(args.out == nullptr)
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    if(args.n == 0)
                    {
                        return HIPTENSOR_STATUS_SUCCESS;
                    }
                    hipError_t const status
                        = mJit != nullptr
#ifdef HIPTENSOR_ENABLE_KE_JIT
                              ? launchJitElementwise(mJit, args, mPlan.grid, cfg.stream)
#else
                              ? hipErrorInvalidValue
#endif
                              : launchEwPlan(mPlan, args, cfg.stream);
                    return status == hipSuccess ? HIPTENSOR_STATUS_SUCCESS
                                                : HIPTENSOR_STATUS_HIP_ERROR;
                }

            private:
                EwPlan              mPlan;
                hiptensorDataType_t mScalarType;
                hipFunction_t       mJit; // the specialized kernel, else the AOT one
                KernelId            mId;
            };

            // The generic elementwise kernel: every permutation and elementwise binary or
            // trinary operation of the supported rows with at most kEwMaxDims dimensions after
            // merging.
            class EwSolution final : public ISolution
            {
            public:
                EwSolution()
                    : mId(makeKernelId("ke-ew"))
                {
                }

                KernelId const& id() const override
                {
                    return mId;
                }

                Verdict admits(Problem const& problem) const override
                {
                    EwPlan  plan;
                    Verdict verdict;
                    verdict.admits = planElementwise(problem, plan, verdict.reason);
                    return verdict;
                }

                uint64_t workspaceSize(Problem const& problem) const override
                {
                    return 0;
                }

                hiptensorStatus_t prepare(Problem const&              problem,
                                          PlanContext const&          context,
                                          std::unique_ptr<IPrepared>& out) const override
                {
                    EwPlan      plan;
                    std::string reason;
                    if(!planElementwise(problem, plan, reason))
                    {
                        return HIPTENSOR_STATUS_NOT_SUPPORTED;
                    }
                    hipFunction_t jit = nullptr;
#ifdef HIPTENSOR_ENABLE_KE_JIT
                    if(context.plan != nullptr && jitRequested(context.plan->mPref))
                    {
                        JitKernel   kernel;
                        std::string why;
                        std::string msg;
                        if(jitElementwise(plan, problem.device, kernel, why))
                        {
                            jit = kernel.function;
                            msg = "KE JIT: " + kernel.how
                                  + (kernel.how == "compiled"
                                         ? " (" + std::to_string(int(kernel.compileMs)) + " ms)"
                                         : std::string())
                                  + ": " + kernel.specKey;
                        }
                        else
                        {
                            msg = "KE JIT: declined: " + why;
                        }
                        Logger::instance()->logHeuristics("hiptensorCreatePlan", msg.c_str());
                    }
#endif
                    out = std::make_unique<EwPrepared>(std::move(plan), problem.scalarType, jit);
                    return HIPTENSOR_STATUS_SUCCESS;
                }

            private:
                KernelId mId;
            };

            int envInt(char const* name, int fallback)
            {
                auto v = getEnvironmentVariable(name);
                return v && !v->empty() ? std::atoi(v->c_str()) : fallback;
            }

            // The plan cache name of KE plans: JIT plans run other kernels, so their lines are
            // kept apart.
            std::string cacheName(hiptensorPlanPreference const* pref)
            {
#ifdef HIPTENSOR_ENABLE_KE_JIT
                if(jitRequested(pref))
                {
                    return std::string(backend::kKeBackendName) + "-jit";
                }
#endif
                return backend::kKeBackendName;
            }

            // The candidate of `list` the plan cache names for `desc`.
            bool pickCached(PlanCache&                           cache,
                            hiptensorOperationDescriptor_t       desc,
                            std::string const&                   name,
                            std::vector<ISolution const*> const& list,
                            int&                                 chosen)
            {
                auto const uid = cache.querySolutionUid(desc, name);
                if(uid == 0)
                {
                    return false;
                }
                for(size_t i = 0; i < list.size(); i++)
                {
                    if(list[i]->id().uid == uid)
                    {
                        chosen = int(i);
                        return true;
                    }
                }
                return false;
            }

            class KeBackend final : public IBackend
            {
            public:
                std::string_view name() const override
                {
                    return backend::kKeBackendName;
                }

                uint32_t kernelAbi() const override
                {
                    return kKernelAbi;
                }

                Verdict supportsArch(DeviceKey const& device) const override
                {
                    Verdict verdict;
                    verdict.admits = ewAvailable();
                    if(!verdict.admits)
                    {
                        verdict.reason = "the KE kernels are not built for " + device.baseArch
                                         + " (GPU_TARGETS)";
                    }
                    return verdict;
                }

                // Selection: the backend's ranked candidates that admit the problem within the
                // workspace limit; KERNEL_RANK k takes the k-th; else the plan cache's winner
                // (CACHE_MODE_PEDANTIC); else, with HIPTENSOR_ALGO_DEFAULT_PATIENT, the fastest
                // of the first HIPTENSOR_KE_AUTOTUNE_TOPK (default 8), timed
                // HIPTENSOR_KE_AUTOTUNE_REPS times (default 5), which the plan cache keeps;
                // else the first.
                hiptensorStatus_t prepare(Problem const&              problem,
                                          PlanContext const&          context,
                                          std::unique_ptr<IPrepared>& out,
                                          std::string&                reason) const override
                {
                    auto const* pref = context.plan != nullptr ? context.plan->mPref : nullptr;
                    std::vector<ISolution const*> all, list;
                    enumerate(problem, all);
                    for(auto const* s : all)
                    {
                        auto const verdict = s->admits(problem);
                        if(!verdict.admits)
                        {
                            if(reason.empty())
                            {
                                reason = verdict.reason;
                            }
                            continue;
                        }
                        if(s->workspaceSize(problem) > context.workspaceSizeLimit)
                        {
                            if(reason.empty())
                            {
                                reason = "every admitting kernel needs more workspace than the "
                                         "limit";
                            }
                            continue;
                        }
                        list.push_back(s);
                    }
                    if(list.empty())
                    {
                        return HIPTENSOR_STATUS_NOT_SUPPORTED;
                    }
                    int const rank = pref != nullptr ? pref->mKernelRank : 0;
                    if(rank < 0 || size_t(rank) >= list.size())
                    {
                        reason = "KERNEL_RANK " + std::to_string(rank) + " is past the "
                                 + std::to_string(list.size()) + " KE candidates";
                        // an invalid request, not a decline: the fallback backend would run its
                        // own kernel instead of the requested rank
                        return HIPTENSOR_STATUS_INVALID_VALUE;
                    }

                    auto* const       plan  = context.plan;
                    auto* const       cache = context.handle != nullptr && pref != nullptr
                                                && pref->mCacheMode == HIPTENSOR_CACHE_MODE_PEDANTIC
                                                && plan != nullptr && plan->mOpDesc != nullptr
                                                  ? context.handle->getPlanCache()
                                                  : nullptr;
                    std::string const name  = cacheName(pref);

                    int                                     chosen = 0;
                    std::string                             source = "DEFAULT";
                    std::string                             note;
                    std::vector<std::unique_ptr<IPrepared>> prepared(list.size());
                    if(rank > 0)
                    {
                        chosen = rank;
                        source = "KERNEL_RANK";
                    }
                    else if(cache != nullptr
                            && pickCached(*cache, plan->mOpDesc, name, list, chosen))
                    {
                        source = "PLAN_CACHE";
                    }
                    else if(pref != nullptr
                            && pref->mSelectionAlgorithm == HIPTENSOR_ALGO_DEFAULT_PATIENT
                            && list.size() > 1)
                    {
                        size_t const topK
                            = size_t(std::max(envInt("HIPTENSOR_KE_AUTOTUNE_TOPK", 8), 1));
                        std::vector<IPrepared const*> timed;
                        std::vector<int>              index;
                        for(size_t i = 0; i < list.size() && timed.size() < topK; i++)
                        {
                            if(list[i]->prepare(problem, context, prepared[i])
                                   == HIPTENSOR_STATUS_SUCCESS
                               && prepared[i] != nullptr)
                            {
                                timed.push_back(prepared[i].get());
                                index.push_back(int(i));
                            }
                        }
                        backend::TimingResult result;
                        auto const            status
                            = backend::timeCandidates(problem,
                                                      timed,
                                                      context,
                                                      envInt("HIPTENSOR_KE_AUTOTUNE_REPS", 5),
                                                      result);
                        note = result.note;
                        if(status == HIPTENSOR_STATUS_SUCCESS && result.winner >= 0)
                        {
                            chosen = index[result.winner];
                            source = "AUTOTUNE";
                            for(size_t j = 0; j < timed.size(); j++)
                            {
                                note += (note.empty() ? "" : ", ") + list[index[j]]->id().specKey
                                        + " " + std::to_string(int(result.medianUs[j])) + " us";
                            }
                            if(cache != nullptr)
                            {
                                cache->addCacheLine(cache->getHashID(plan->mOpDesc, name),
                                                    list[chosen]->id().uid);
                            }
                        }
                        else if(status != HIPTENSOR_STATUS_SUCCESS)
                        {
                            note = std::string("the measured selection failed (")
                                   + hiptensorGetErrorString(status)
                                   + "); the first candidate is used";
                        }
                    }

                    // the chosen candidate, else (it declines) the next
                    for(size_t k = 0; k < list.size(); k++)
                    {
                        size_t const i = (size_t(chosen) + k) % list.size();
                        if(prepared[i] == nullptr)
                        {
                            auto const status = list[i]->prepare(problem, context, prepared[i]);
                            if(status != HIPTENSOR_STATUS_SUCCESS)
                            {
                                if(status != HIPTENSOR_STATUS_NOT_SUPPORTED
                                   && status != HIPTENSOR_STATUS_ARCH_MISMATCH)
                                {
                                    return status;
                                }
                                continue;
                            }
                        }
                        if(prepared[i] == nullptr)
                        {
                            continue;
                        }
                        std::string const msg
                            = "KE selection: " + std::string(k == 0 ? source : "DEFAULT") + ", "
                              + list[i]->id().specKey + " (" + std::to_string(i + 1) + " of "
                              + std::to_string(list.size()) + ")"
                              + (note.empty() ? std::string() : "; " + note);
                        Logger::instance()->logHeuristics("hiptensorCreatePlan", msg.c_str());
                        out = std::move(prepared[i]);
                        return HIPTENSOR_STATUS_SUCCESS;
                    }
                    reason = "no KE candidate could be prepared";
                    return HIPTENSOR_STATUS_NOT_SUPPORTED;
                }

                // The workspace a plan of the preference may need: as the default (the first
                // candidate's, MIN or MAX over all), and with the default preference also that of
                // every candidate a measured selection or KERNEL_RANK may take, and of the plan
                // cache's winner.
                hiptensorStatus_t estimateWorkspace(Problem const&                  problem,
                                                    backend::EstimateContext const& context,
                                                    uint64_t&                       estimate,
                                                    std::string& reason) const override
                {
                    auto const status
                        = IBackend::estimateWorkspace(problem, context, estimate, reason);
                    if(status != HIPTENSOR_STATUS_SUCCESS
                       || context.workspacePref != HIPTENSOR_WORKSPACE_DEFAULT)
                    {
                        return status;
                    }
                    auto const*                   pref = context.planPref;
                    std::vector<ISolution const*> all, list;
                    enumerate(problem, all);
                    for(auto const* s : all)
                    {
                        if(s->admits(problem).admits)
                        {
                            list.push_back(s);
                        }
                    }
                    bool const every
                        = pref != nullptr
                          && (pref->mKernelRank > 0
                              || pref->mSelectionAlgorithm == HIPTENSOR_ALGO_DEFAULT_PATIENT);
                    if(every)
                    {
                        for(auto const* s : list)
                        {
                            estimate = std::max(estimate, s->workspaceSize(problem));
                        }
                    }
                    auto* cache  = context.handle != nullptr && pref != nullptr
                                          && pref->mCacheMode == HIPTENSOR_CACHE_MODE_PEDANTIC
                                          && context.desc != nullptr
                                       ? context.handle->getPlanCache()
                                       : nullptr;
                    int   cached = 0;
                    if(cache != nullptr
                       && pickCached(*cache,
                                     const_cast<hiptensorOperationDescriptor*>(context.desc),
                                     cacheName(pref),
                                     list,
                                     cached))
                    {
                        estimate = std::max(estimate, list[cached]->workspaceSize(problem));
                    }
                    return HIPTENSOR_STATUS_SUCCESS;
                }

#ifdef HIPTENSOR_ENABLE_KE_JIT
                bool hasKernelCache() const override
                {
                    return true;
                }

                hiptensorStatus_t writeKernelCache(DeviceKey const& device,
                                                   char const*      fileName) const override
                {
                    return writeJitCache(device, fileName);
                }

                hiptensorStatus_t readKernelCache(DeviceKey const& device,
                                                  char const*      fileName) override
                {
                    return readJitCache(device, fileName);
                }
#endif

                void enumerate(Problem const&                 problem,
                               std::vector<ISolution const*>& out) const override
                {
                    if(isElementwise(problem.kind))
                    {
                        out.push_back(&mEw);
                    }
                    else if(problem.kind == OpKind::Contraction)
                    {
                        // the GEMM route first (split-K first, the other for smaller workspace
                        // limits); the direct kernel serves what it declines
                        out.push_back(mGemmSplit.get());
                        out.push_back(mGemm.get());
                        // the configurations, for measured selection and KERNEL_RANK
                        for(auto const& c : mGemmConfigs)
                        {
                            out.push_back(c.get());
                        }
                        out.push_back(mGett.get());
                    }
                    else if(problem.kind == OpKind::ContractionTrinary)
                    {
                        out.push_back(mTrinary.get());
                    }
                    else if(problem.kind == OpKind::Reduction)
                    {
                        // split first; the direct solution serves smaller workspace limits
                        out.push_back(mReduceSplit.get());
                        out.push_back(mReduce.get());
                    }
                }

            private:
                EwSolution                       mEw;
                std::unique_ptr<ISolution> const mReduceSplit = makeReduceSolution(true);
                std::unique_ptr<ISolution> const mReduce      = makeReduceSolution(false);
                std::unique_ptr<ISolution> const mGemmSplit   = makeGemmSolution(true);
                std::unique_ptr<ISolution> const mGemm        = makeGemmSolution(false);
                std::vector<std::unique_ptr<ISolution>> const mGemmConfigs = [] {
                    std::vector<std::unique_ptr<ISolution>> c;
                    for(int i = 0; i < kGemmConfigs; i++)
                    {
                        c.push_back(makeGemmSolution(false, i));
                    }
                    return c;
                }();
                std::unique_ptr<ISolution> const mGett    = makeGettSolution();
                std::unique_ptr<ISolution> const mTrinary = makeTrinarySolution();
            };
        } // namespace

        bool planEwTiled(EwPlan& plan)
        {
            return planTiled(plan);
        }

        hipError_t launchEwPlan(EwPlan const& plan, EwArgs const& args, hipStream_t stream)
        {
            return plan.tiled ? launchEwTiled(args, plan.variant.f64, plan.grid, stream)
                              : launchEw(args, plan.variant, plan.grid, stream);
        }

        std::unique_ptr<IBackend> makeKeBackend()
        {
            return std::make_unique<KeBackend>();
        }
    } // namespace ke
} // namespace hiptensor
