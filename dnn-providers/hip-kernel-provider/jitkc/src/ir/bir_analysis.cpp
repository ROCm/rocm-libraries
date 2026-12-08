// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "ir/bir_analysis.h"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace jitkc::ir
{

namespace
{

uint32_t alignUp(uint32_t v, uint32_t gran)
{
    if(gran <= 1)
        return v;
    return ((v + gran - 1) / gran) * gran;
}

uint32_t typeDwords(const Type& t)
{
    if(t.isVoid())
        return 0;
    if(t.isPointer())
        return (t.space == Space::LDS || t.space == Space::PRIVATE) ? 1u : 2u;
    uint32_t elemBits = scalarBits(t.scalar);
    uint32_t elemDwords = std::max<uint32_t>(1u, (elemBits + 31u) / 32u);
    if(t.isVector())
        return elemDwords * std::max<uint32_t>(1u, t.lanes);
    return elemDwords;
}

struct LoopSpan
{
    uint32_t start = 0;
    uint32_t end = 0;
};

struct OpRecord
{
    const Op* op = nullptr;
    uint32_t idx = 0;
    uint32_t loopDepth = 0;
};

struct Analyzer
{
    const Kernel& kernel;
    BirAnalysis out;
    std::vector<OpRecord> ops;
    std::vector<LoopSpan> loops;
    std::unordered_map<const Value*, uint32_t> defIdx;
    std::unordered_map<const Value*, uint32_t> lastUseIdx;
    std::unordered_set<const Value*> vectorVals;
    std::vector<std::vector<const Value*>> defsAtOp;
    std::vector<std::vector<const Value*>> endsAtOp;

    explicit Analyzer(const Kernel& k)
        : kernel(k)
    {
    }

    bool isVectorOp(const Op* op) const
    {
        if(op->result && op->result->type.isVector())
            return true;
        for(const Value* r : op->results)
        {
            if(r && r->type.isVector())
                return true;
        }
        switch(op->kind)
        {
        case OpKind::THREAD_ID:
        case OpKind::ATOMIC_ADD:
        case OpKind::ATOMIC_RMW:
        case OpKind::ATOMIC_CAS:
        case OpKind::INLINE_ASM:
        case OpKind::SHUFFLE:
        case OpKind::INTRINSIC:
            return true;
        case OpKind::LOAD:
            return !op->operands.empty() && op->operands[0]
                   && op->operands[0]->type.space != Space::CONSTANT;
        default:
            break;
        }
        for(const Value* v : op->operands)
        {
            if(v && vectorVals.count(v))
                return true;
        }
        return false;
    }

    void visitRegion(const Region& reg, uint32_t loopDepth, const Op* parentOp = nullptr)
    {
        uint32_t regEntryIdx = static_cast<uint32_t>(ops.size());
        bool parentHasVec = false;
        if(parentOp)
        {
            for(const Value* u : parentOp->operands)
            {
                if(u && vectorVals.count(u))
                {
                    parentHasVec = true;
                    break;
                }
            }
        }
        if(reg.arg)
        {
            defIdx[reg.arg] = regEntryIdx;
            if(reg.arg->type.isVector() || parentHasVec)
                vectorVals.insert(reg.arg);
        }
        for(size_t iaIdx = 0; iaIdx < reg.iterArgs.size(); ++iaIdx)
        {
            const Value* ia = reg.iterArgs[iaIdx];
            if(ia)
            {
                defIdx[ia] = regEntryIdx;
                bool initVec = ia->type.isVector() || parentHasVec;
                if(!initVec && parentOp)
                {
                    size_t off = (parentOp->kind == OpKind::FOR) ? 3u : 0u;
                    if(off + iaIdx < parentOp->operands.size() && parentOp->operands[off + iaIdx]
                       && vectorVals.count(parentOp->operands[off + iaIdx]))
                    {
                        initVec = true;
                    }
                }
                if(initVec)
                    vectorVals.insert(ia);
            }
        }

        for(const Op* op : reg.ops)
        {
            if(!op)
                continue;
            uint32_t idx = static_cast<uint32_t>(ops.size());
            ops.push_back({op, idx, loopDepth});

            if(op->kind == OpKind::LDS_ALLOC)
            {
                uint64_t elemBytes = std::max<uint64_t>(1, (scalarBits(op->result ? op->result->type.scalar : Scalar::I8) + 7) / 8);
                uint64_t lanes = op->result ? std::max<uint64_t>(1, op->result->type.lanes) : 1;
                uint64_t bytes = static_cast<uint64_t>(std::max<int64_t>(0, op->intAttr)) * elemBytes * lanes;
                out.ldsBytes += ((bytes + 15ull) / 16ull) * 16ull;
            }
            else if(op->kind == OpKind::BARRIER)
            {
                out.barrierCount++;
                if(loopDepth > 0)
                    out.loopBarrierCount++;
            }
            else if(op->kind == OpKind::INTRINSIC || op->kind == OpKind::INLINE_ASM)
            {
                if(op->strAttr.find("wmma") != std::string::npos
                   || op->strAttr.find("mfma") != std::string::npos)
                {
                    out.wmmaOps++;
                }
            }
            else if(op->kind == OpKind::FMA)
            {
                out.fmaOps++;
            }
            else if(op->kind == OpKind::LOAD)
            {
                if(!op->operands.empty() && op->operands[0])
                {
                    if(op->operands[0]->type.space == Space::LDS)
                        out.ldsOps++;
                    else if(op->operands[0]->type.space == Space::GLOBAL
                            || op->operands[0]->type.space == Space::BUFFER)
                        out.globalLoadOps++;
                }
            }
            else if(op->kind == OpKind::STORE)
            {
                if(!op->operands.empty() && op->operands[0])
                {
                    if(op->operands[0]->type.space == Space::LDS)
                        out.ldsOps++;
                    else if(op->operands[0]->type.space == Space::GLOBAL
                            || op->operands[0]->type.space == Space::BUFFER)
                        out.globalStoreOps++;
                }
            }

            bool vec = isVectorOp(op);
            if(op->result)
            {
                defIdx[op->result] = idx;
                if(vec)
                    vectorVals.insert(op->result);
            }
            for(const Value* r : op->results)
            {
                if(r)
                {
                    defIdx[r] = idx;
                    if(vec || r->type.isVector())
                        vectorVals.insert(r);
                }
            }

            for(const Value* u : op->operands)
            {
                if(u)
                    lastUseIdx[u] = std::max(lastUseIdx[u], idx);
            }

            bool isLoop = (op->kind == OpKind::FOR || op->kind == OpKind::WHILE
                           || op->kind == OpKind::REPEAT);
            uint32_t spanStart = static_cast<uint32_t>(ops.size());
            for(const auto& sub : op->regions)
            {
                if(sub)
                    visitRegion(*sub, isLoop ? (loopDepth + 1) : loopDepth, op);
            }
            if(isLoop && ops.size() > spanStart)
            {
                loops.push_back({spanStart, static_cast<uint32_t>(ops.size() - 1)});
            }
        }
    }

    void run(const desc::TargetInfo& target)
    {
        for(const Param& p : kernel.params)
        {
            if(p.value)
                defIdx[p.value] = 0;
            for(const ParamField& f : p.fields)
            {
                if(f.value)
                    defIdx[f.value] = 0;
            }
        }

        visitRegion(kernel.body, 0);
        out.opCount = static_cast<uint32_t>(ops.size());

        if(ops.empty())
            return;

        // Extend live ranges of loop-invariant values used inside loops to loop end
        for(const LoopSpan& ls : loops)
        {
            for(auto& [val, lu] : lastUseIdx)
            {
                auto dit = defIdx.find(val);
                uint32_t d = (dit != defIdx.end()) ? dit->second : 0;
                if(d < ls.start && lu >= ls.start && lu <= ls.end)
                {
                    lu = std::max(lu, ls.end);
                }
            }
        }

        defsAtOp.resize(ops.size());
        endsAtOp.resize(ops.size());
        for(const auto& [val, d] : defIdx)
        {
            auto lit = lastUseIdx.find(val);
            if(lit == lastUseIdx.end() && d == 0)
                continue;
            if(d < ops.size())
                defsAtOp[d].push_back(val);
            uint32_t lu = (lit != lastUseIdx.end()) ? lit->second : d;
            if(lu < ops.size())
                endsAtOp[lu].push_back(val);
        }

        uint32_t curVec = 0;
        uint32_t curScalar = 0;
        for(uint32_t i = 0; i < ops.size(); ++i)
        {
            for(const Value* v : defsAtOp[i])
            {
                uint32_t dw = typeDwords(v->type);
                if(vectorVals.count(v))
                    curVec += dw;
                else
                    curScalar += dw;
            }
            out.peakLiveVectorDwords = std::max(out.peakLiveVectorDwords, curVec);
            out.peakLiveScalarDwords = std::max(out.peakLiveScalarDwords, curScalar);
            for(const Value* v : endsAtOp[i])
            {
                uint32_t dw = typeDwords(v->type);
                if(vectorVals.count(v))
                    curVec = (curVec >= dw) ? (curVec - dw) : 0;
                else
                    curScalar = (curScalar >= dw) ? (curScalar - dw) : 0;
            }
        }

        out.workgroupThreads = std::max<uint32_t>(
            1u, kernel.workgroupSize[0] * kernel.workgroupSize[1] * kernel.workgroupSize[2]);
        out.estVgpr = std::max<uint32_t>(8u, out.peakLiveVectorDwords + 8u);
        out.alignedVgpr = alignUp(out.estVgpr, static_cast<uint32_t>(target.vgprGranule));
        out.estSgpr = std::max<uint32_t>(12u, out.peakLiveScalarDwords + 16u);

        uint32_t vgprWaves = static_cast<uint32_t>(target.vgprFile) / std::max<uint32_t>(1u, out.alignedVgpr);
        uint32_t maxWaves = static_cast<uint32_t>(target.maxWaves);
        out.estWavesPerSimd = std::clamp<uint32_t>(vgprWaves, 1u, maxWaves);
        uint32_t simdsPerCu = target.isCdna ? 4u : 2u;
        uint32_t wavesPerWg = std::max<uint32_t>(
            1u, (out.workgroupThreads + static_cast<uint32_t>(target.waveSize) - 1u) / static_cast<uint32_t>(target.waveSize));
        uint32_t wgsByVgpr = (out.estWavesPerSimd * simdsPerCu) / wavesPerWg;
        uint32_t wgsByLds = (out.ldsBytes > 0)
                                ? static_cast<uint32_t>(target.ldsBytes / out.ldsBytes)
                                : 32u;
        uint32_t wgsByWaves = (maxWaves * simdsPerCu) / wavesPerWg;
        out.estWgsPerCu = std::min({wgsByVgpr, wgsByLds, wgsByWaves});
    }
};

} // namespace

std::string BirAnalysis::json() const
{
    char buf[512];
    std::snprintf(
        buf,
        sizeof(buf),
        "{\"workgroup_threads\":%u,\"op_count\":%u,\"lds_bytes\":%llu,"
        "\"peak_live_scalar_dwords\":%u,\"peak_live_vector_dwords\":%u,"
        "\"est_vgpr\":%u,\"aligned_vgpr\":%u,\"est_sgpr\":%u,"
        "\"barrier_count\":%u,\"loop_barrier_count\":%u,"
        "\"wmma_ops\":%u,\"fma_ops\":%u,\"global_load_ops\":%u,\"global_store_ops\":%u,\"lds_ops\":%u,"
        "\"est_waves_per_simd\":%u,\"est_wgs_per_cu\":%u}",
        workgroupThreads,
        opCount,
        static_cast<unsigned long long>(ldsBytes),
        peakLiveScalarDwords,
        peakLiveVectorDwords,
        estVgpr,
        alignedVgpr,
        estSgpr,
        barrierCount,
        loopBarrierCount,
        wmmaOps,
        fmaOps,
        globalLoadOps,
        globalStoreOps,
        ldsOps,
        estWavesPerSimd,
        estWgsPerCu);
    return std::string(buf);
}

BirAnalysis analyzeBir(const Kernel& k, const desc::TargetInfo& target)
{
    Analyzer a(k);
    a.run(target);
    return a.out;
}

} // namespace jitkc::ir
