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

// The direct contraction planner of the KE backend (see ke_gett.hpp).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../kpack/magic.hpp"
#include "data_types.hpp"
#include "ke_common.hpp"
#include "ke_gett.hpp"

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
            using backend::TensorArg;
            using backend::Verdict;

            constexpr int64_t kIndex32Limit = int64_t(1) << 31;
            constexpr int64_t kMaxGridY     = 65535;

            bool isComplex(hiptensorDataType_t t)
            {
                return t == HIPTENSOR_C_32F || t == HIPTENSOR_C_64F;
            }

            // The data types of contractions KE serves: A, B, C and D of one type T with the
            // compute types f16: 16F, 32F; bf16: 16BF, 32F; f32: 16F, 16BF, 32F; f64: 64F, 32F;
            // complex f32: C32F; complex f64: C64F.
            bool contractionRow(hiptensorDataType_t t, hiptensorComputeDescriptor_t c)
            {
                switch(t)
                {
                case HIPTENSOR_R_16F:
                    return c == HIPTENSOR_COMPUTE_DESC_16F || c == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_R_16BF:
                    return c == HIPTENSOR_COMPUTE_DESC_16BF || c == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_R_32F:
                    return c == HIPTENSOR_COMPUTE_DESC_16F || c == HIPTENSOR_COMPUTE_DESC_16BF
                           || c == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_R_64F:
                    return c == HIPTENSOR_COMPUTE_DESC_64F || c == HIPTENSOR_COMPUTE_DESC_32F;
                case HIPTENSOR_C_32F:
                    return c == HIPTENSOR_COMPUTE_DESC_C32F;
                case HIPTENSOR_C_64F:
                    return c == HIPTENSOR_COMPUTE_DESC_C64F;
                default:
                    return false;
                }
            }

            // One mode of a group with the strides of the tensors that carry it (A, B, C, D;
            // 0 for those that don't).
            struct ModeDim
            {
                int64_t extent    = 1;
                int64_t stride[4] = {};
            };

            // Drops unit modes, orders the group by the stride of tensor `key` and merges the
            // modes that every tensor of `tensors` walks contiguously.
            std::vector<ModeDim>
                canonical(std::vector<ModeDim> dims, int key, std::vector<int> tensors)
            {
                dims.erase(std::remove_if(dims.begin(),
                                          dims.end(),
                                          [](ModeDim const& d) { return d.extent == 1; }),
                           dims.end());
                std::stable_sort(dims.begin(), dims.end(), [key](auto const& a, auto const& b) {
                    return a.stride[key] < b.stride[key];
                });
                std::vector<ModeDim> merged;
                for(auto const& d : dims)
                {
                    if(!merged.empty())
                    {
                        auto& l          = merged.back();
                        bool  contiguous = true;
                        for(int t : tensors)
                        {
                            contiguous = contiguous && d.stride[t] == l.stride[t] * l.extent;
                        }
                        if(contiguous)
                        {
                            l.extent *= d.extent;
                            continue;
                        }
                    }
                    merged.push_back(d);
                }
                return merged;
            }

            void setGroup(GettGroup& g, std::vector<ModeDim> const& dims, bool idx64)
            {
                g.rank = static_cast<int32_t>(dims.size());
                for(size_t d = 0; d < dims.size(); d++)
                {
                    g.extent[d] = dims[d].extent;
                    if(!idx64)
                    {
                        auto const m = kpack::magicU31(static_cast<uint32_t>(dims[d].extent));
                        g.magic[d]   = m.first;
                        g.shift[d]   = m.second;
                    }
                }
            }

            int64_t product(std::vector<ModeDim> const& dims)
            {
                int64_t p = 1;
                for(auto const& d : dims)
                {
                    p *= d.extent;
                }
                return p;
            }

            bool planDirect(Problem const& p, GettPlan& plan, std::string& reason)
            {
                if(p.kind != OpKind::Contraction)
                {
                    reason = "not a contraction";
                    return false;
                }
                auto const &A = p.t[0], &B = p.t[1], &C = p.t[2], &D = p.t[3];
                auto const  type = D.type;
                if(A.type != type || B.type != type || (C.present && C.type != type)
                   || !contractionRow(type, p.compute))
                {
                    reason = "data type combination not supported";
                    return false;
                }
                bool const complex = isComplex(type);
                for(auto const* t : {&A, &B, &C})
                {
                    if(!t->present)
                    {
                        continue;
                    }
                    bool const ok = complex ? (t->unaryOp == HIPTENSOR_OP_IDENTITY
                                               || t->unaryOp == HIPTENSOR_OP_CONJ)
                                            : isUnaryOperator(t->unaryOp);
                    if(!ok)
                    {
                        reason = "operator not supported";
                        return false;
                    }
                }
                if(D.unaryOp != HIPTENSOR_OP_IDENTITY && D.unaryOp != HIPTENSOR_OP_UNKNOWN)
                {
                    reason = "an operator on the output tensor is not supported";
                    return false;
                }

                auto find = [](TensorArg const& t, int32_t mode, int64_t& extent, int64_t& stride) {
                    for(int i = 0; i < t.numModes(); i++)
                    {
                        if(t.modes[i] == mode)
                        {
                            extent = t.extents[i];
                            stride = t.strides[i];
                            return true;
                        }
                    }
                    return false;
                };

                // the mode groups
                std::vector<ModeDim> gm, gn, gk, gl;
                for(int d = 0; d < D.numModes(); d++)
                {
                    int32_t const mode = D.modes[d];
                    ModeDim       dim;
                    dim.extent    = D.extents[d];
                    dim.stride[3] = D.strides[d];
                    int64_t    ea = 0, eb = 0, ec = 0;
                    bool const inA = find(A, mode, ea, dim.stride[0]);
                    bool const inB = find(B, mode, eb, dim.stride[1]);
                    if(C.present)
                    {
                        if(!find(C, mode, ec, dim.stride[2]) || ec != dim.extent)
                        {
                            reason = "C does not carry D's modes";
                            return false;
                        }
                    }
                    else
                    {
                        dim.stride[2] = dim.stride[3];
                    }
                    if((inA && ea != dim.extent) || (inB && eb != dim.extent))
                    {
                        reason = "mode extents differ";
                        return false;
                    }
                    if(inA && inB)
                    {
                        gl.push_back(dim);
                    }
                    else if(inA)
                    {
                        gm.push_back(dim);
                    }
                    else if(inB)
                    {
                        gn.push_back(dim);
                    }
                    else if(dim.extent != 1)
                    {
                        reason = "a mode of D is in neither A nor B";
                        return false;
                    }
                }
                for(int a = 0; a < A.numModes(); a++)
                {
                    int64_t e = 0, s = 0;
                    if(find(D, A.modes[a], e, s))
                    {
                        continue;
                    }
                    ModeDim dim;
                    dim.extent    = A.extents[a];
                    dim.stride[0] = A.strides[a];
                    int64_t eb    = 0;
                    if(!find(B, A.modes[a], eb, dim.stride[1]))
                    {
                        if(dim.extent == 1)
                        {
                            continue; // a unit mode of A alone
                        }
                        reason = "a mode of A is in neither B nor D";
                        return false;
                    }
                    if(eb != dim.extent)
                    {
                        reason = "mode extents differ";
                        return false;
                    }
                    gk.push_back(dim);
                }
                for(int b = 0; b < B.numModes(); b++)
                {
                    int64_t e = 0, s = 0;
                    if(!find(D, B.modes[b], e, s) && !find(A, B.modes[b], e, s)
                       && B.extents[b] != 1)
                    {
                        reason = "a mode of B is in neither A nor D";
                        return false;
                    }
                }

                auto const m = canonical(gm, 0, {0, 2, 3});
                auto const n = canonical(gn, 1, {1, 2, 3});
                auto const k = canonical(gk, 0, {0, 1});
                auto const l = canonical(gl, 3, {0, 1, 2, 3});
                if(m.size() > size_t(kGettMaxDims) || n.size() > size_t(kGettMaxDims)
                   || k.size() > size_t(kGettMaxDims) || l.size() > size_t(kGettMaxBatch))
                {
                    reason = "too many modes in a group after merging contiguous modes";
                    return false;
                }
                int64_t const nM = product(m), nN = product(n), nK = product(k), nL = product(l);
                int64_t const tilesM = (nM + kGettBM - 1) / kGettBM;
                int64_t const tilesN = (nN + kGettBN - 1) / kGettBN;
                if(tilesM * tilesN >= kIndex32Limit || nL > kMaxGridY)
                {
                    reason = "too many tiles for one launch";
                    return false;
                }
                bool const idx64
                    = nM >= kIndex32Limit || nN >= kIndex32Limit || nK >= kIndex32Limit;

                plan    = GettPlan{};
                auto& a = plan.args;
                a.type  = type;
                a.round = static_cast<int32_t>(
                    p.compute == HIPTENSOR_COMPUTE_DESC_16F    ? GettRound::F16
                    : p.compute == HIPTENSOR_COMPUTE_DESC_16BF ? GettRound::BF16
                                                               : GettRound::None);
                a.opA   = A.unaryOp;
                a.opB   = B.unaryOp;
                a.opC   = C.present ? C.unaryOp : HIPTENSOR_OP_IDENTITY;
                a.conjA = complex && A.unaryOp == HIPTENSOR_OP_CONJ;
                a.conjB = complex && B.unaryOp == HIPTENSOR_OP_CONJ;
                a.conjC = complex && C.present && C.unaryOp == HIPTENSOR_OP_CONJ;
                setGroup(a.m, m, idx64);
                setGroup(a.n, n, idx64);
                setGroup(a.k, k, idx64);
                for(size_t d = 0; d < m.size(); d++)
                {
                    a.mStrideA[d] = m[d].stride[0];
                    a.mStrideC[d] = m[d].stride[2];
                    a.mStrideD[d] = m[d].stride[3];
                }
                for(size_t d = 0; d < n.size(); d++)
                {
                    a.nStrideB[d] = n[d].stride[1];
                    a.nStrideC[d] = n[d].stride[2];
                    a.nStrideD[d] = n[d].stride[3];
                }
                for(size_t d = 0; d < k.size(); d++)
                {
                    a.kStrideA[d] = k[d].stride[0];
                    a.kStrideB[d] = k[d].stride[1];
                }
                a.lRank = static_cast<int32_t>(l.size());
                for(size_t d = 0; d < l.size(); d++)
                {
                    a.lExtent[d] = l[d].extent;
                    for(int t = 0; t < 4; t++)
                    {
                        a.lStride[t][d] = l[d].stride[t];
                    }
                }
                a.nM      = nM;
                a.nN      = nN;
                a.nK      = nK;
                a.tilesN  = tilesN;
                a.aAlongM = !m.empty() && m.front().stride[0] == 1;
                a.bAlongN = !n.empty() && n.front().stride[1] == 1;

                plan.variant.f64 = type == HIPTENSOR_R_64F || type == HIPTENSOR_C_64F
                                   || p.compute == HIPTENSOR_COMPUTE_DESC_64F
                                   || p.compute == HIPTENSOR_COMPUTE_DESC_C64F;
                plan.variant.complex = complex;
                plan.variant.idx64   = idx64;
                // the operands the products take: rounded to a 16-bit compute type, else the
                // data's own; 16-bit data with an operator on A or B and a 32F compute type keep
                // the operators' results in f32
                bool const opsAB
                    = !(A.unaryOp == HIPTENSOR_OP_IDENTITY || A.unaryOp == HIPTENSOR_OP_UNKNOWN)
                      || !(B.unaryOp == HIPTENSOR_OP_IDENTITY || B.unaryOp == HIPTENSOR_OP_UNKNOWN);
                plan.variant.kind = p.compute == HIPTENSOR_COMPUTE_DESC_16F    ? GettKind::F16
                                    : p.compute == HIPTENSOR_COMPUTE_DESC_16BF ? GettKind::BF16
                                    : type == HIPTENSOR_R_64F                  ? GettKind::F64
                                    : opsAB                                    ? GettKind::F32
                                    : type == HIPTENSOR_R_16F                  ? GettKind::F16
                                    : type == HIPTENSOR_R_16BF                 ? GettKind::BF16
                                                                               : GettKind::F32;
                plan.arch         = p.device.baseArch;
                plan.tiles        = static_cast<uint32_t>(tilesM * tilesN);
                plan.batches      = static_cast<uint32_t>(nL);
                plan.hasC         = C.present;
                plan.scalarType   = p.scalarType;
                return true;
            }

            char const* kindName(GettKind kind)
            {
                switch(kind)
                {
                case GettKind::F16:
                    return "f16";
                case GettKind::BF16:
                    return "bf16";
                case GettKind::F32:
                    return "f32";
                default:
                    return "f64";
                }
            }

            // ke-gett|<atom family>-<operands>|<accumulation>|<r|c>|<indexing>
            std::string specKey(GettPlan const& plan)
            {
                std::string const atom
                    = plan.variant.complex
                          ? std::string("fma-c")
                          : std::string(gettAtomFamily(plan.arch, plan.variant.kind)) + "-"
                                + kindName(plan.variant.kind);
                return std::string("ke-gett|") + atom + "|" + (plan.variant.f64 ? "f64" : "f32")
                       + "|" + (plan.variant.complex ? "c" : "r") + "|"
                       + (plan.variant.idx64 ? "idx64" : "idx32");
            }

            // Launches a planned contraction with the arguments `args` (the plan's, with the
            // buffers and scales of the run).
            hiptensorStatus_t
                launchPlanned(GettPlan const& plan, GettArgs const& args, hipStream_t stream)
            {
                if(plan.tiles == 0 || plan.batches == 0)
                {
                    return HIPTENSOR_STATUS_SUCCESS;
                }
                return launchGett(args, plan.variant, plan.tiles, plan.batches, stream)
                               == hipSuccess
                           ? HIPTENSOR_STATUS_SUCCESS
                           : HIPTENSOR_STATUS_HIP_ERROR;
            }

            class GettPrepared final : public IPrepared
            {
            public:
                explicit GettPrepared(GettPlan plan)
                    : mPlan(std::move(plan))
                    , mId(makeKernelId(specKey(mPlan)))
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
                    if(scalars.alpha == nullptr || (mPlan.hasC && scalars.beta == nullptr))
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    GettArgs args = mPlan.args;
                    readGettScalar(scalars.alpha, mPlan.scalarType, args.alpha);
                    if(mPlan.hasC)
                    {
                        readGettScalar(scalars.beta, mPlan.scalarType, args.beta);
                    }
                    args.A               = buffers.A;
                    args.B               = buffers.B;
                    args.C               = buffers.C;
                    args.D               = buffers.out;
                    bool const alphaLive = args.alpha[0] != 0.0 || args.alpha[1] != 0.0;
                    bool const betaLive  = args.beta[0] != 0.0 || args.beta[1] != 0.0;
                    // a tensor whose scale is zero is not read and may be null
                    if(args.D == nullptr || (alphaLive && (args.A == nullptr || args.B == nullptr))
                       || (betaLive && args.C == nullptr))
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    return launchPlanned(mPlan, args, cfg.stream);
                }

            private:
                GettPlan mPlan;
                KernelId mId;
            };

            class GettSolution final : public ISolution
            {
            public:
                GettSolution()
                    : mId(makeKernelId("ke-gett"))
                {
                }

                KernelId const& id() const override
                {
                    return mId;
                }

                Verdict admits(Problem const& problem) const override
                {
                    GettPlan plan;
                    Verdict  verdict;
                    verdict.admits = planDirect(problem, plan, verdict.reason);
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
                    GettPlan    plan;
                    std::string reason;
                    if(!planDirect(problem, plan, reason))
                    {
                        return HIPTENSOR_STATUS_NOT_SUPPORTED;
                    }
                    out = std::make_unique<GettPrepared>(std::move(plan));
                    return HIPTENSOR_STATUS_SUCCESS;
                }

            private:
                KernelId mId;
            };

            // ------------------------------------------------------------ trinary contraction

            constexpr uint64_t kWorkAlign = 256;

            // The intermediate T = opA(A) * opB(B) of a trinary contraction as hipTensor defines
            // it (hiptensor_contraction.cpp: computeTrinaryContractionIntermediateModes): the
            // modes of A that the first step does not contract, in A's order, then the modes of B
            // that A does not have; E's data type; packed strides. A mode of A and B that neither
            // C nor E has is contracted by the first step.
            TensorArg intermediateOf(Problem const& p)
            {
                auto const& A   = p.t[0];
                auto const& B   = p.t[1];
                auto const& C   = p.t[2];
                auto const& E   = p.t[4];
                auto        has = [](TensorArg const& t, int32_t m) {
                    return std::find(t.modes.begin(), t.modes.end(), m) != t.modes.end();
                };
                auto contracted
                    = [&](int32_t m) { return has(A, m) && has(B, m) && !has(C, m) && !has(E, m); };
                TensorArg T;
                T.present        = true;
                T.type           = E.type;
                T.alignmentBytes = static_cast<uint32_t>(kWorkAlign);
                int64_t stride   = 1;
                auto    add      = [&](int32_t mode, int64_t extent) {
                    T.modes.push_back(mode);
                    T.extents.push_back(extent);
                    T.strides.push_back(stride);
                    stride
                        = extent > 0 && stride > INT64_MAX / extent ? INT64_MAX : stride * extent;
                };
                for(int i = 0; i < A.numModes(); i++)
                {
                    if(!contracted(A.modes[i]))
                    {
                        add(A.modes[i], A.extents[i]);
                    }
                }
                for(int i = 0; i < B.numModes(); i++)
                {
                    if(!has(A, B.modes[i]) && !contracted(B.modes[i]))
                    {
                        add(B.modes[i], B.extents[i]);
                    }
                }
                return T;
            }

            // A trinary contraction E = alpha * opA(A) * opB(B) * opC(C) + beta * opD(D) as two
            // direct contractions: T = opA(A) * opB(B) at the start of the workspace, then
            // E = alpha * T * opC(C) + beta * opD(D).
            struct TrinaryPlan
            {
                GettPlan first;
                GettPlan second;
                uint64_t workspace = 0; // T's bytes, aligned
            };

            bool planTrinary(Problem const& p, TrinaryPlan& plan, std::string& reason)
            {
                if(p.kind != OpKind::ContractionTrinary)
                {
                    reason = "not a trinary contraction";
                    return false;
                }
                auto const &A = p.t[0], &B = p.t[1], &C = p.t[2], &E = p.t[4];
                if(!A.present || !B.present || !C.present || !E.present)
                {
                    reason = "trinary contraction tensors missing";
                    return false;
                }
                auto const     T  = intermediateOf(p);
                uint64_t const es = hiptensorDataTypeSize(E.type);
                uint64_t       n  = 1;
                for(auto e : T.extents)
                {
                    if(e > 1 && n > UINT64_MAX / 2 / es / uint64_t(e))
                    {
                        reason = "the intermediate T = A * B of the trinary contraction is too "
                                 "large";
                        return false;
                    }
                    n *= uint64_t(std::max<int64_t>(e, 0));
                }

                Problem first  = p;
                first.kind     = OpKind::Contraction;
                first.t        = {A, B, TensorArg{}, T, TensorArg{}};
                Problem second = p;
                second.kind    = OpKind::Contraction;
                second.t       = {T, C, p.t[3], E, TensorArg{}};
                std::string why;
                if(!planDirect(first, plan.first, why))
                {
                    reason = "step 1 (T = A * B) of the trinary contraction: " + why;
                    return false;
                }
                if(!planDirect(second, plan.second, why))
                {
                    reason = "step 2 (E = alpha * T * C + beta * D) of the trinary contraction: "
                             + why;
                    return false;
                }
                plan.workspace = (n * es + kWorkAlign - 1) / kWorkAlign * kWorkAlign;
                return true;
            }

            class TrinaryPrepared final : public IPrepared
            {
            public:
                explicit TrinaryPrepared(TrinaryPlan plan)
                    : mPlan(std::move(plan))
                    , mId(makeKernelId("ke-trinary[" + specKey(mPlan.first) + "]["
                                       + specKey(mPlan.second) + "]"))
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
                    bool const hasD = mPlan.second.hasC;
                    if(scalars.alpha == nullptr || (hasD && scalars.beta == nullptr))
                    {
                        return HIPTENSOR_STATUS_INVALID_VALUE;
                    }
                    GettArgs second = mPlan.second.args;
                    readGettScalar(scalars.alpha, mPlan.second.scalarType, second.alpha);
                    if(hasD)
                    {
                        readGettScalar(scalars.beta, mPlan.second.scalarType, second.beta);
                    }
                    bool const alphaLive = second.alpha[0] != 0.0 || second.alpha[1] != 0.0;
                    bool const betaLive  = second.beta[0] != 0.0 || second.beta[1] != 0.0;
                    // the API's checks (as for the other backends): A, B, C and E; D when read
                    if(buffers.A == nullptr || buffers.B == nullptr || buffers.C == nullptr
                       || buffers.out == nullptr || (betaLive && buffers.D == nullptr))
                    {
                        return HIPTENSOR_STATUS_INVALID_VALUE;
                    }
                    if(workspaceSize < mPlan.workspace)
                    {
                        return HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE;
                    }
                    if(mPlan.workspace > 0 && workspace == nullptr)
                    {
                        return HIPTENSOR_STATUS_INVALID_VALUE;
                    }
                    // T is not read when alpha is zero
                    if(alphaLive)
                    {
                        GettArgs first = mPlan.first.args;
                        first.alpha[0] = 1.0;
                        first.A        = buffers.A;
                        first.B        = buffers.B;
                        first.D        = workspace;
                        if(auto status = launchPlanned(mPlan.first, first, cfg.stream);
                           status != HIPTENSOR_STATUS_SUCCESS)
                        {
                            return status;
                        }
                    }
                    second.A = workspace;
                    second.B = buffers.C;
                    second.C = buffers.D;
                    second.D = buffers.out;
                    return launchPlanned(mPlan.second, second, cfg.stream);
                }

            private:
                TrinaryPlan mPlan;
                KernelId    mId;
            };

            class TrinarySolution final : public ISolution
            {
            public:
                TrinarySolution()
                    : mId(makeKernelId("ke-trinary"))
                {
                }

                KernelId const& id() const override
                {
                    return mId;
                }

                Verdict admits(Problem const& problem) const override
                {
                    TrinaryPlan plan;
                    Verdict     verdict;
                    verdict.admits = planTrinary(problem, plan, verdict.reason);
                    return verdict;
                }

                uint64_t workspaceSize(Problem const& problem) const override
                {
                    TrinaryPlan plan;
                    std::string reason;
                    return planTrinary(problem, plan, reason) ? plan.workspace : 0;
                }

                hiptensorStatus_t prepare(Problem const&              problem,
                                          PlanContext const&          context,
                                          std::unique_ptr<IPrepared>& out) const override
                {
                    TrinaryPlan plan;
                    std::string reason;
                    if(!planTrinary(problem, plan, reason))
                    {
                        return HIPTENSOR_STATUS_NOT_SUPPORTED;
                    }
                    out = std::make_unique<TrinaryPrepared>(std::move(plan));
                    return HIPTENSOR_STATUS_SUCCESS;
                }

            private:
                KernelId mId;
            };
        } // namespace

        bool planGett(Problem const& p, GettPlan& plan, std::string& reason)
        {
            return planDirect(p, plan, reason);
        }

        void readGettScalar(void const* value, hiptensorDataType_t type, double (&out)[2])
        {
            out[0] = out[1] = 0;
            if(type == HIPTENSOR_C_64F)
            {
                std::memcpy(out, value, sizeof(double) * 2);
            }
            else if(type == HIPTENSOR_C_32F)
            {
                float v[2];
                std::memcpy(v, value, sizeof(v));
                out[0] = v[0];
                out[1] = v[1];
            }
            else
            {
                out[0] = readVal<double>(value, type);
            }
        }

        char const* gettAtomFamily(std::string const& arch, GettKind kind)
        {
            auto const is = [&arch](char const* prefix) { return arch.rfind(prefix, 0) == 0; };
            if(arch == "gfx90a" || arch == "gfx942" || arch == "gfx950")
            {
                return "mfma";
            }
            if(arch == "gfx908")
            {
                return kind == GettKind::F16 || kind == GettKind::F32 ? "mfma" : "fma";
            }
            bool const wmma = is("gfx11") || arch == "gfx1200" || arch == "gfx1201";
            if(wmma && (kind == GettKind::F16 || kind == GettKind::BF16))
            {
                return "wmma";
            }
            return "fma";
        }

        std::unique_ptr<ISolution> makeGettSolution()
        {
            return std::make_unique<GettSolution>();
        }

        std::unique_ptr<ISolution> makeTrinarySolution()
        {
            return std::make_unique<TrinarySolution>();
        }
    } // namespace ke
} // namespace hiptensor
