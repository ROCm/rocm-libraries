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

// The GEMM route planner of the KE backend (see ke_gemm.hpp).

#include <algorithm>
#include <cstdlib>
#include <string>

#include "../kpack/magic.hpp"
#include "data_types.hpp"
#include "ke_common.hpp"
#include "ke_ew_plan.hpp"
#include "ke_gemm.hpp"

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
            using backend::PlanContext;
            using backend::Problem;
            using backend::Scalars;
            using backend::Verdict;

            constexpr int64_t  kIndex32Limit = int64_t(1) << 31;
            constexpr uint64_t kWorkAlign    = 256;
            // The route serves contractions of at least this many products (smaller ones run
            // on the direct kernel, which wastes less of its smaller tile).
            constexpr int64_t kMinProducts = int64_t(1) << 20;
            // Split-K: at most this many splits, each at least kMinChunkSteps K steps.
            constexpr int64_t kMaxSplit      = 32;
            constexpr int64_t kMinChunkSteps = 4;

            uint64_t alignUp(uint64_t x)
            {
                return (x + kWorkAlign - 1) / kWorkAlign * kWorkAlign;
            }

            // The data type of an operand kind's elements.
            hiptensorDataType_t kindType(GettKind kind)
            {
                switch(kind)
                {
                case GettKind::F16:
                    return HIPTENSOR_R_16F;
                case GettKind::BF16:
                    return HIPTENSOR_R_16BF;
                case GettKind::F32:
                    return HIPTENSOR_R_32F;
                default:
                    return HIPTENSOR_R_64F;
                }
            }

            // An operand of the GEMM (A: rows M; B: rows N), read in place or packed.
            struct Operand
            {
                bool     packed = false;
                EwPlan   pack; // the pack's launch (its input and output set at execution)
                uint64_t offset = 0; // the pack's place in the workspace
                uint64_t bytes  = 0;
                bool     vector = false; // 16-byte loads allowed by the strides
            };

            struct GemmPlan
            {
                GettPlan    gett;
                GemmArgs    args;
                GemmVariant variant;
                uint32_t    tiles   = 0;
                uint32_t    batches = 0;
                Operand     a, b;
                uint64_t    partialOffset = 0;
                uint32_t    finalGrid     = 0;
                uint64_t    workspace     = 0;
            };

            // Sets up operand `which` (0: A, rows M; 1: B, rows N): in place when it is a matrix
            // of the kind's type with no operator, else a pack into the workspace at `offset`.
            bool planOperand(
                Problem const& p, GemmPlan& plan, int which, uint64_t& offset, std::string& reason)
            {
                auto const&      g      = plan.gett.args;
                auto const&      t      = p.t[which];
                GettGroup const& rows   = which == 0 ? g.m : g.n;
                int64_t const*   sRows  = which == 0 ? g.mStrideA : g.nStrideB;
                int64_t const*   sK     = which == 0 ? g.kStrideA : g.kStrideB;
                int64_t const    nRows  = which == 0 ? g.nM : g.nN;
                auto const       kind   = plan.variant.kind;
                auto const       type   = kindType(kind);
                int64_t const    vec    = 16 / hiptensorDataTypeSize(type);
                auto&            op     = which == 0 ? plan.a : plan.b;
                int64_t&         aRow   = which == 0 ? plan.args.aStrideM : plan.args.bStrideN;
                int64_t&         aK     = which == 0 ? plan.args.aStrideK : plan.args.bStrideK;
                int64_t&         aBatch = which == 0 ? plan.args.aBatch : plan.args.bBatch;
                bool const       identity
                    = t.unaryOp == HIPTENSOR_OP_IDENTITY || t.unaryOp == HIPTENSOR_OP_UNKNOWN;
                if(rows.rank <= 1 && g.k.rank <= 1 && t.type == type && identity)
                {
                    aRow              = rows.rank == 1 ? sRows[0] : 0;
                    aK                = g.k.rank == 1 ? sK[0] : 0;
                    bool const alongK = aK == 1 || aRow != 1;
                    bool ok = alongK ? aK == 1 && aRow % vec == 0 : aRow == 1 && aK % vec == 0;
                    for(int d = 0; d < g.lRank; d++)
                    {
                        ok = ok && g.lStride[which][d] % vec == 0;
                    }
                    // in place when one of its strides is 1 (else a pack reads it once, in
                    // place of the K steps' strided loads)
                    if(aK == 1 || aRow == 1 || rows.rank == 0 || g.k.rank == 0)
                    {
                        aBatch    = -1;
                        op.vector = ok;
                        return true;
                    }
                }

                // pack into [L][rows][K], K fastest, each row padded to whole 16-byte vectors
                int64_t const rowPitch = (g.nK + vec - 1) / vec * vec;
                EwPlan        pack;
                auto&         e    = pack.args;
                int           rank = 0;
                int64_t       out  = 1;
                auto          add  = [&](int64_t extent, int64_t in) {
                    if(extent == 1)
                    {
                        return true;
                    }
                    if(rank == kEwMaxDims)
                    {
                        return false;
                    }
                    e.extent[rank]               = extent;
                    e.stride[0][rank]            = in;
                    e.stride[kEwMaxInputs][rank] = out;
                    rank++;
                    return true;
                };
                bool fits = true;
                for(int d = 0; d < g.k.rank; d++)
                {
                    fits = fits && add(g.k.extent[d], sK[d]);
                    out *= g.k.extent[d];
                }
                out = rowPitch;
                for(int d = 0; d < rows.rank; d++)
                {
                    fits = fits && add(rows.extent[d], sRows[d]);
                    out *= rows.extent[d];
                }
                int64_t const batchStride = out;
                for(int d = 0; d < g.lRank; d++)
                {
                    fits = fits && add(g.lExtent[d], g.lStride[which][d]);
                    out *= g.lExtent[d];
                }
                if(!fits)
                {
                    reason = "an operand has too many dimensions to pack";
                    return false;
                }
                int64_t const elements = g.nK * nRows * plan.batches;
                e.rank                 = rank;
                e.n                    = elements;
                e.nin                  = 1;
                e.inType[0]            = t.type;
                e.outType              = type;
                e.unaryOp[0]           = identity ? HIPTENSOR_OP_IDENTITY : t.unaryOp;
                e.opAB = e.opABC   = HIPTENSOR_OP_ADD;
                pack.variant.f64   = kind == GettKind::F64 || t.type == HIPTENSOR_R_64F;
                pack.variant.idx64 = out >= kIndex32Limit
                                     || std::max<int64_t>(t.spanElements(), 0) >= kIndex32Limit;
                if(!pack.variant.idx64)
                {
                    for(int d = 0; d < rank; d++)
                    {
                        auto const m = kpack::magicU31(static_cast<uint32_t>(e.extent[d]));
                        e.magic[d]   = m.first;
                        e.shift[d]   = m.second;
                    }
                }
                pack.slots = {which};
                if(elements > 0 && !planEwTiled(pack))
                {
                    int64_t const cus    = std::max<int64_t>(p.device.cuCount, 1);
                    int64_t const blocks = (elements + kEwBlock - 1) / kEwBlock;
                    pack.grid = static_cast<uint32_t>(std::clamp<int64_t>(blocks, 1, cus * 64));
                }
                op.packed = true;
                op.pack   = pack;
                op.offset = offset;
                op.bytes  = alignUp(uint64_t(out) * hiptensorDataTypeSize(type));
                op.vector = true;
                offset += op.bytes;
                aRow   = rowPitch;
                aK     = 1;
                aBatch = batchStride;
                return true;
            }

            // The configuration of the GEMM kernel for an operand kind: the large tiles, or the
            // small ones when the large ones leave CUs without a workgroup; or the one
            // HIPTENSOR_KE_GEMM_CONFIG names (a development knob for measuring the others).
            int gemmConfig(GettKind kind, int64_t nM, int64_t nN, int64_t batches, int64_t cus)
            {
                // (the GEMM solutions of one configuration don't call this)
                if(char const* env = std::getenv("HIPTENSOR_KE_GEMM_CONFIG"))
                {
                    int const c = std::atoi(env);
                    if(c >= 0 && c < kGemmConfigs)
                    {
                        return c;
                    }
                }
                int const      k     = static_cast<int>(kind);
                GemmTile const large = gemmTile(kind, kGemmLarge[k]);
                int64_t const  tiles
                    = (nM + large.m - 1) / large.m * ((nN + large.n - 1) / large.n) * batches;
                return tiles < cus ? kGemmSmall[k] : kGemmLarge[k];
            }

            // `split`: split K over workgroups when the tiles leave CUs idle (a workspace for
            // the partial tiles), else every K in one workgroup.
            // `config`: the configuration (index in kGemmTiles), or -1 for gemmConfig's.
            bool planGemm(
                Problem const& p, bool split, int config, GemmPlan& plan, std::string& reason)
            {
                plan = GemmPlan{};
                if(!planGett(p, plan.gett, reason))
                {
                    return false;
                }
                auto const& g = plan.gett.args;
                if(plan.gett.variant.complex)
                {
                    reason = "complex data run on the direct kernel";
                    return false;
                }
                auto const kind = plan.gett.variant.kind;
                if(std::string(gettAtomFamily(plan.gett.arch, kind)) == "fma")
                {
                    reason = "no matrix-core atom for the operands on this target";
                    return false;
                }
                int64_t const batches = plan.gett.batches;
                if(g.nM * g.nN * g.nK * batches < kMinProducts || g.nM < 16 || g.nN < 16)
                {
                    reason = "too small for the GEMM route";
                    return false;
                }
                int64_t const cus = std::max<int64_t>(p.device.cuCount, 1);
                if(config < 0)
                {
                    config = gemmConfig(kind, g.nM, g.nN, batches, cus);
                }
                GemmTile const tile   = gemmTile(kind, config);
                int64_t const  tilesM = (g.nM + tile.m - 1) / tile.m;
                int64_t const  tilesN = (g.nN + tile.n - 1) / tile.n;
                if(tilesM * tilesN >= kIndex32Limit)
                {
                    reason = "too many tiles for one launch";
                    return false;
                }
                plan.variant.kind    = kind;
                plan.variant.config  = config;
                plan.variant.idx64   = plan.gett.variant.idx64;
                plan.batches         = static_cast<uint32_t>(batches);
                plan.tiles           = static_cast<uint32_t>(tilesM * tilesN);
                plan.args.out        = g;
                plan.args.out.tilesN = tilesN;
                plan.args.tilesM     = tilesM;

                uint64_t offset = 0;
                if(!planOperand(p, plan, 0, offset, reason)
                   || !planOperand(p, plan, 1, offset, reason))
                {
                    return false;
                }

                // split-K when the tiles leave CUs idle and K is long
                int64_t const work   = tilesM * tilesN * batches;
                int64_t const steps  = (g.nK + tile.k - 1) / tile.k;
                int64_t       splits = 1;
                if(split && work < cus && steps >= 2 * kMinChunkSteps)
                {
                    splits = std::min(
                        {(2 * cus + work - 1) / work, steps / kMinChunkSteps, kMaxSplit});
                }
                if(split && splits == 1)
                {
                    reason = "no split of K pays off";
                    return false;
                }
                int64_t const chunkSteps = (steps + splits - 1) / splits;
                plan.args.kChunk         = std::max<int64_t>(chunkSteps, 1) * tile.k;
                splits = std::max<int64_t>((g.nK + plan.args.kChunk - 1) / plan.args.kChunk, 1);
                plan.args.split = static_cast<int32_t>(splits);
                if(splits > 1)
                {
                    uint64_t const acc = kind == GettKind::F64 ? 8 : 4;
                    plan.partialOffset = offset;
                    offset += alignUp(uint64_t(splits) * batches * g.nM * g.nN * acc);
                    int64_t const blocks = (g.nM * g.nN + kGemmBlock - 1) / kGemmBlock;
                    plan.finalGrid
                        = static_cast<uint32_t>(std::clamp<int64_t>(blocks, 1, cus * 16));
                }
                plan.workspace = offset;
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

            // ke-gemm|<atom family>-<operands>|c<config>|<A: direct or pack>-<B>|s<split>|<indexing>
            std::string specKey(GemmPlan const& plan)
            {
                auto const kind = plan.variant.kind;
                return std::string("ke-gemm|") + gettAtomFamily(plan.gett.arch, kind) + "-"
                       + kindName(kind) + "|c" + std::to_string(plan.variant.config) + "|"
                       + (plan.a.packed ? "pack" : "direct") + "-"
                       + (plan.b.packed ? "pack" : "direct") + "|s"
                       + std::to_string(plan.args.split) + "|"
                       + (plan.variant.idx64 ? "idx64" : "idx32");
            }

            bool aligned16(void const* p)
            {
                return reinterpret_cast<uintptr_t>(p) % 16 == 0;
            }

            class GemmPrepared final : public IPrepared
            {
            public:
                explicit GemmPrepared(GemmPlan plan)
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
                    return mPlan.workspace;
                }

                hiptensorStatus_t run(PlanContext const&  context,
                                      Scalars const&      scalars,
                                      Buffers const&      buffers,
                                      void*               workspace,
                                      uint64_t            workspaceSize,
                                      LaunchConfig const& cfg) const override
                {
                    bool const hasC = mPlan.gett.hasC;
                    if(scalars.alpha == nullptr || (hasC && scalars.beta == nullptr))
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    GemmArgs args = mPlan.args;
                    auto&    o    = args.out;
                    readGettScalar(scalars.alpha, mPlan.gett.scalarType, o.alpha);
                    if(hasC)
                    {
                        readGettScalar(scalars.beta, mPlan.gett.scalarType, o.beta);
                    }
                    o.A                  = buffers.A;
                    o.B                  = buffers.B;
                    o.C                  = buffers.C;
                    o.D                  = buffers.out;
                    bool const alphaLive = o.alpha[0] != 0.0 || o.alpha[1] != 0.0;
                    bool const betaLive  = o.beta[0] != 0.0 || o.beta[1] != 0.0;
                    // a tensor whose scale is zero is not read and may be null
                    if(o.D == nullptr || (alphaLive && (o.A == nullptr || o.B == nullptr))
                       || (betaLive && o.C == nullptr))
                    {
                        return HIPTENSOR_STATUS_NOT_INITIALIZED;
                    }
                    if(mPlan.tiles == 0 || mPlan.batches == 0)
                    {
                        return HIPTENSOR_STATUS_SUCCESS;
                    }
                    if(workspaceSize < mPlan.workspace
                       || (mPlan.workspace > 0 && workspace == nullptr))
                    {
                        return HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE;
                    }
                    auto* const ws = static_cast<char*>(workspace);
                    // the operands: in place, or packed (not when alpha is zero: not read)
                    auto operand = [&](Operand const& op,
                                       void const*    tensor,
                                       void const*&   matrix,
                                       int32_t&       vector) {
                        if(!op.packed)
                        {
                            matrix = tensor;
                            vector = op.vector && aligned16(tensor);
                            return hipSuccess;
                        }
                        matrix = ws + op.offset;
                        vector = 1;
                        if(!alphaLive)
                        {
                            return hipSuccess;
                        }
                        EwArgs e   = op.pack.args;
                        e.in[0]    = tensor;
                        e.out      = ws + op.offset;
                        e.scale[0] = 1.0;
                        return launchEwPlan(op.pack, e, cfg.stream);
                    };
                    if(operand(mPlan.a, o.A, args.a, args.aVector) != hipSuccess
                       || operand(mPlan.b, o.B, args.b, args.bVector) != hipSuccess)
                    {
                        return HIPTENSOR_STATUS_HIP_ERROR;
                    }
                    GemmVariant const variant = mPlan.variant;
                    if(!alphaLive)
                    {
                        // nothing to accumulate: the epilogue in one pass
                        args.split  = 1;
                        args.kChunk = o.nK;
                    }
                    if(args.split > 1)
                    {
                        args.partial = ws + mPlan.partialOffset;
                    }
                    if(launchGemm(args, variant, mPlan.tiles, mPlan.batches, cfg.stream)
                       != hipSuccess)
                    {
                        return HIPTENSOR_STATUS_HIP_ERROR;
                    }
                    if(args.split > 1
                       && launchGemmFinal(args, variant, mPlan.finalGrid, mPlan.batches, cfg.stream)
                              != hipSuccess)
                    {
                        return HIPTENSOR_STATUS_HIP_ERROR;
                    }
                    return HIPTENSOR_STATUS_SUCCESS;
                }

            private:
                GemmPlan mPlan;
                KernelId mId;
            };

            class GemmSolution final : public ISolution
            {
            public:
                GemmSolution(bool split, int config)
                    : mSplit(split)
                    , mConfig(config)
                    , mId(makeKernelId(config >= 0 ? "ke-gemm-c" + std::to_string(config)
                                       : split     ? std::string("ke-gemm-splitk")
                                                   : std::string("ke-gemm")))
                {
                }

                KernelId const& id() const override
                {
                    return mId;
                }

                Verdict admits(Problem const& problem) const override
                {
                    GemmPlan plan;
                    Verdict  verdict;
                    verdict.admits = planGemm(problem, mSplit, mConfig, plan, verdict.reason);
                    return verdict;
                }

                uint64_t workspaceSize(Problem const& problem) const override
                {
                    GemmPlan    plan;
                    std::string reason;
                    return planGemm(problem, mSplit, mConfig, plan, reason) ? plan.workspace : 0;
                }

                hiptensorStatus_t prepare(Problem const&              problem,
                                          PlanContext const&          context,
                                          std::unique_ptr<IPrepared>& out) const override
                {
                    GemmPlan    plan;
                    std::string reason;
                    if(!planGemm(problem, mSplit, mConfig, plan, reason))
                    {
                        return HIPTENSOR_STATUS_NOT_SUPPORTED;
                    }
                    out = std::make_unique<GemmPrepared>(std::move(plan));
                    return HIPTENSOR_STATUS_SUCCESS;
                }

            private:
                bool     mSplit;
                int      mConfig;
                KernelId mId;
            };
        } // namespace

        std::unique_ptr<ISolution> makeGemmSolution(bool split, int config)
        {
            return std::make_unique<GemmSolution>(split, config);
        }
    } // namespace ke
} // namespace hiptensor
