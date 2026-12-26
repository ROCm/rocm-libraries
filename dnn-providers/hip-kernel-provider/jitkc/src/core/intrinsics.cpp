// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/intrinsics.h"
#include "core/env.h"
#include "core/secure_env.h"
#include "desc/descriptor.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>

namespace jitkc
{

namespace
{

using namespace jitkc::ir;

// Target classes of the target table (desc/descriptor.cpp).
enum : uint32_t
{
    G90A = 1u << 0,
    G942 = 1u << 1,
    G950 = 1u << 2,
    R10 = 1u << 3, // gfx1030
    R11 = 1u << 4, // gfx110x, gfx115x, gfx11-generic
    R12 = 1u << 5, // gfx120x, gfx12-generic
    R1250 = 1u << 6, // gfx1250
    G906 = 1u << 7, // gfx906 (GCN5, no matrix cores)
    G908 = 1u << 8, // gfx908 (CDNA1)
    G94G = 1u << 9, // gfx9-4-generic (gfx942 + gfx950: what both have)
    CDNA = G90A | G942 | G950,
    RDNA = R10 | R11 | R12, // R10: gfx1030-gfx1036
    ALL = CDNA | RDNA | R1250 | G906 | G908 | G94G,
};

// The class from the target table (desc/descriptor.cpp), not from the name's spelling.
uint32_t classOf(const std::string& target)
{
    const desc::TargetInfo* t = desc::findTarget(target);
    if(t == nullptr)
    {
        return 0;
    }
    const std::string n = t->name;
    if(n == "gfx90a")
    {
        return G90A;
    }
    if(n == "gfx942")
    {
        return G942;
    }
    if(n == "gfx950")
    {
        return G950;
    }
    if(n == "gfx906")
    {
        return G906;
    }
    if(n == "gfx908")
    {
        return G908;
    }
    if(n == "gfx9-4-generic")
    {
        return G94G;
    }
    if(std::string(t->wmmaLayout) == "gfx1250")
    {
        return R1250;
    }
    switch(t->gfxMajor)
    {
    case 10:
        return R10;
    case 11:
        return R11;
    case 12:
        return R12;
    default:
        return 0;
    }
}

struct Row
{
    const char*
        family; // llvm.amdgcn.<family>, matched exactly or followed by '.' + overload suffix
    uint32_t targets;
    // For WMMA: width in bits of the A operand on gfx11; gfx12 uses half of it. 0 = no check.
    uint32_t wmmaABitsGfx11 = 0;
};

// Every row was compiled on every target class by tests/robust/fuzz.py --intrinsic-matrix:
// allowed pairs compile, refused pairs are the ones LLVM aborts or crashes on.
// clang-format off
const auto ROWS = std::to_array<Row>({
    // work-item ids, lanes, waves
    {.family="workitem.id.x", .targets=ALL}, {.family="workitem.id.y", .targets=ALL}, {.family="workitem.id.z", .targets=ALL},
    {.family="workgroup.id.x", .targets=ALL}, {.family="workgroup.id.y", .targets=ALL}, {.family="workgroup.id.z", .targets=ALL},
    {.family="readfirstlane", .targets=ALL}, {.family="readlane", .targets=ALL}, {.family="writelane", .targets=ALL},
    {.family="ds.bpermute", .targets=ALL}, {.family="ds.permute", .targets=ALL}, {.family="ds.swizzle", .targets=ALL},
    {.family="mbcnt.lo", .targets=ALL}, {.family="mbcnt.hi", .targets=ALL}, {.family="ballot", .targets=ALL}, {.family="icmp", .targets=ALL}, {.family="fcmp", .targets=ALL},
    {.family="update.dpp", .targets=ALL}, {.family="mov.dpp", .targets=ALL}, {.family="mov.dpp8", .targets=RDNA | R1250},
    {.family="permlane16", .targets=RDNA | R1250}, {.family="permlanex16", .targets=RDNA | R1250}, {.family="permlane64", .targets=R11 | R12 | R1250},
    // v_permlane{16,32}_swap_b32: result {i32, i32} (jitkc.intrinsic "{i32,i32}"); llvm-mc accepts
    // permlane32.swap on gfx950 only, permlane16.swap on gfx950 and gfx1250.
    {.family="permlane32.swap", .targets=G950}, {.family="permlane16.swap", .targets=G950 | R1250},
    {.family="set.inactive", .targets=ALL}, {.family="strict.wwm", .targets=ALL}, {.family="wwm", .targets=ALL}, {.family="wqm", .targets=ALL}, {.family="strict.wqm", .targets=ALL},
    {.family="wavefrontsize", .targets=ALL}, {.family="groupstaticsize", .targets=ALL},
    // scheduling and synchronisation
    {.family="s.barrier", .targets=ALL}, {.family="wave.barrier", .targets=ALL}, {.family="sched.barrier", .targets=ALL}, {.family="sched.group.barrier", .targets=ALL},
    {.family="iglp.opt", .targets=ALL}, {.family="s.setprio", .targets=ALL}, {.family="s.sleep", .targets=ALL}, {.family="s.waitcnt", .targets=CDNA | RDNA | G906 | G908 | G94G}, // gfx12: LLVM emits the legacy s_waitcnt, which the gfx12 assembler takes (measured)
    {.family="s.barrier.signal", .targets=R12 | R1250}, {.family="s.barrier.wait", .targets=R12 | R1250},
    // gfx12 / gfx1250 split wait counters (jitkc.wait maps vm / vs / lgkm / exp onto them).
    {.family="s.wait.loadcnt", .targets=R12 | R1250}, {.family="s.wait.storecnt", .targets=R12 | R1250}, {.family="s.wait.dscnt", .targets=R12 | R1250},
    {.family="s.wait.kmcnt", .targets=R12 | R1250}, {.family="s.wait.expcnt", .targets=R12},
    {.family="s.memtime", .targets=CDNA | R10 | G906 | G908 | G94G}, {.family="s.memrealtime", .targets=CDNA | R10 | G906 | G908 | G94G},
    // Hardware-register writes: only the (field, target class) pairs in SETREG (checkConsts).
    {.family="s.setreg", .targets=CDNA | R1250},
    // Scalar data prefetch (s_prefetch_data, gfx12 and gfx1250: compiles and assembles there, "Cannot
    // select" everywhere else). gfx1250 block-scaled GEMMs prefetch their scale rows with it.
    {.family="s.prefetch.data", .targets=R12 | R1250},
    // Per-lane global prefetch (global_prefetch_b8): gfx1250 only (compiles and assembles there only).
    {.family="global.prefetch", .targets=R1250},
    // math
    {.family="exp2", .targets=ALL}, {.family="rcp", .targets=ALL}, {.family="rsq", .targets=ALL}, {.family="sqrt", .targets=ALL}, {.family="log", .targets=ALL}, {.family="sin", .targets=ALL}, {.family="cos", .targets=ALL},
    {.family="fract", .targets=ALL}, {.family="frexp.mant", .targets=ALL}, {.family="frexp.exp", .targets=ALL}, {.family="fmed3", .targets=ALL},
    {.family="cvt.pkrtz", .targets=ALL}, {.family="perm", .targets=ALL}, {.family="ubfe", .targets=ALL}, {.family="sbfe", .targets=ALL}, {.family="class", .targets=ALL},
    {.family="div.scale", .targets=CDNA | RDNA | R1250}, {.family="div.fmas", .targets=CDNA | RDNA | R1250}, {.family="div.fixup", .targets=CDNA | RDNA | R1250}, {.family="fma.legacy", .targets=ALL}, {.family="fmul.legacy", .targets=ALL},
    {.family="fdot2", .targets=CDNA | RDNA | G906 | G908 | G94G},
    // memory
    {.family="make.buffer.rsrc", .targets=ALL}, {.family="raw.ptr.buffer.load", .targets=ALL}, {.family="raw.ptr.buffer.store", .targets=ALL},
    {.family="struct.ptr.buffer.load", .targets=ALL}, {.family="struct.ptr.buffer.store", .targets=ALL}, {.family="raw.buffer.load", .targets=ALL},
    {.family="raw.buffer.store", .targets=ALL}, {.family="s.buffer.load", .targets=ALL}, {.family="raw.ptr.buffer.atomic.add", .targets=ALL},
    {.family="raw.ptr.buffer.atomic.fadd", .targets=CDNA | R11 | R12 | R1250 | G94G},
    // Buffer -> LDS DMA (buffer_load_dword ... lds); the byte size is checked in checkOp
    // (1/2/4 on CDNA, also 12/16 on gfx950: buffer_load_dwordx3/x4 ... lds).
    {.family="raw.ptr.buffer.load.lds", .targets=CDNA | R10 | G906 | G908 | G94G},
    // ds_read_b64_tr_b16 (transposing LDS read, gfx950)
    {.family="ds.read.tr16.b64", .targets=G950},
    {.family="implicitarg.ptr", .targets=ALL}, {.family="dispatch.ptr", .targets=ALL}, {.family="kernarg.segment.ptr", .targets=ALL}, {.family="dispatch.id", .targets=ALL},
    // WMMA, gfx11 / gfx12 shapes (wave32)
    {.family="wmma.f32.16x16x16.f16", .targets=R11 | R12, .wmmaABitsGfx11=256}, {.family="wmma.f32.16x16x16.bf16", .targets=R11 | R12, .wmmaABitsGfx11=256},
    {.family="wmma.f16.16x16x16.f16", .targets=R11 | R12, .wmmaABitsGfx11=256}, {.family="wmma.bf16.16x16x16.bf16", .targets=R11 | R12, .wmmaABitsGfx11=256},
    {.family="wmma.i32.16x16x16.iu8", .targets=R11 | R12, .wmmaABitsGfx11=128}, {.family="wmma.i32.16x16x16.iu4", .targets=R11 | R12, .wmmaABitsGfx11=64},
    {.family="wmma.f32.16x16x16.fp8.fp8", .targets=R12}, {.family="wmma.f32.16x16x16.fp8.bf8", .targets=R12},
    {.family="wmma.f32.16x16x16.bf8.fp8", .targets=R12}, {.family="wmma.f32.16x16x16.bf8.bf8", .targets=R12}, {.family="wmma.i32.16x16x32.iu4", .targets=R12},
    // MFMA, CDNA
    {.family="mfma.f32.32x32x8f16", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.16x16x16f16", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.32x32x4f16", .targets=CDNA | G908 | G94G},
    {.family="mfma.f32.16x16x4f16", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.4x4x4f16", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.32x32x2f32", .targets=CDNA | G908 | G94G},
    {.family="mfma.f32.16x16x4f32", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.32x32x1f32", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.16x16x1f32", .targets=CDNA | G908 | G94G},
    {.family="mfma.f32.4x4x1f32", .targets=CDNA | G908 | G94G}, {.family="mfma.f32.32x32x8bf16.1k", .targets=CDNA | G94G}, {.family="mfma.f32.16x16x16bf16.1k", .targets=CDNA | G94G},
    {.family="mfma.f32.32x32x4bf16.1k", .targets=CDNA | G94G}, {.family="mfma.f32.16x16x4bf16.1k", .targets=CDNA | G94G}, {.family="mfma.f32.4x4x4bf16.1k", .targets=CDNA | G94G},
    {.family="mfma.f64.16x16x4f64", .targets=CDNA | G94G}, {.family="mfma.f64.4x4x4f64", .targets=CDNA | G94G},
    {.family="mfma.i32.32x32x8i8", .targets=G90A | G908}, {.family="mfma.i32.16x16x16i8", .targets=G90A | G908},
    // CDNA1's bf16 MFMAs (two bf16 per operand register; gfx90a keeps them beside the .1k forms, gfx942 drops
    // them) and the small i8 shapes. Measured by intrinsic_probes.py + probe_verify.py (LLVM 24).
    {.family="mfma.f32.32x32x4bf16", .targets=G90A | G908}, {.family="mfma.f32.16x16x8bf16", .targets=G90A | G908},
    {.family="mfma.f32.32x32x2bf16", .targets=G90A | G908}, {.family="mfma.f32.16x16x2bf16", .targets=G90A | G908},
    {.family="mfma.f32.4x4x2bf16", .targets=G90A | G908},
    {.family="mfma.i32.32x32x4i8", .targets=CDNA | G908 | G94G}, {.family="mfma.i32.16x16x4i8", .targets=CDNA | G908 | G94G},
    {.family="mfma.i32.4x4x4i8", .targets=CDNA | G908 | G94G},
    {.family="mfma.i32.32x32x16.i8", .targets=G942 | G950 | G94G}, {.family="mfma.i32.16x16x32.i8", .targets=G942 | G950 | G94G},
    {.family="mfma.f32.16x16x32.fp8.fp8", .targets=G942 | G950}, {.family="mfma.f32.16x16x32.bf8.bf8", .targets=G942 | G950},
    {.family="mfma.f32.32x32x16.fp8.fp8", .targets=G942 | G950}, {.family="mfma.f32.32x32x16.bf8.bf8", .targets=G942 | G950},
    {.family="mfma.f32.16x16x32.f16", .targets=G950}, {.family="mfma.f32.32x32x16.f16", .targets=G950},
    {.family="mfma.f32.16x16x32.bf16", .targets=G950}, {.family="mfma.f32.32x32x16.bf16", .targets=G950},
    {.family="smfmac.f32.16x16x32.f16", .targets=G942 | G950 | G94G}, {.family="smfmac.f32.32x32x16.f16", .targets=G942 | G950 | G94G},
    {.family="smfmac.f32.16x16x32.bf16", .targets=G942 | G950 | G94G}, {.family="smfmac.f32.32x32x16.bf16", .targets=G942 | G950 | G94G},
    // conversions
    {.family="cvt.pk.fp8.f32", .targets=G942 | G950 | R12 | R1250}, {.family="cvt.pk.bf8.f32", .targets=G942 | G950 | R12 | R1250},
    {.family="cvt.f32.fp8", .targets=G942 | G950 | R12 | R1250}, {.family="cvt.f32.bf8", .targets=G942 | G950 | R12 | R1250},
    // ---- Every row below measured by tests/robust/intrinsic_probes.py and probe_verify.py: compiled
    // with the table bypassed AND assembled by llvm-mc for each processor of the class.
    // gfx1250 WMMA (16x16x32 f16/bf16, exact-fp32 16x16x4, fp8/bf8 x64 and x128, scaled f8f6f4)
    {.family="wmma.f32.16x16x32.f16", .targets=R1250}, {.family="wmma.f32.16x16x32.bf16", .targets=R1250}, {.family="wmma.f32.16x16x4.f32", .targets=R1250},
    {.family="wmma.f32.16x16x64.fp8.fp8", .targets=R1250},
    {.family="wmma.f32.16x16x64.fp8.bf8", .targets=R1250}, {.family="wmma.f32.16x16x64.bf8.fp8", .targets=R1250}, {.family="wmma.f32.16x16x64.bf8.bf8", .targets=R1250},
    {.family="wmma.f32.16x16x128.fp8.fp8", .targets=R1250}, {.family="wmma.scale.f32.16x16x128.f8f6f4", .targets=R1250}, {.family="wmma.scale16.f32.16x16x128.f8f6f4", .targets=R1250},
    // gfx1250 tensor data mover, async global<->LDS, waits, named / cluster barriers, transposing loads
    {.family="tensor.load.to.lds", .targets=R1250}, {.family="tensor.store.from.lds", .targets=R1250}, {.family="s.wait.tensorcnt", .targets=R1250},
    {.family="s.wait.asynccnt", .targets=R1250}, {.family="global.load.async.to.lds.b8", .targets=R1250}, {.family="global.load.async.to.lds.b32", .targets=R1250},
    {.family="global.load.async.to.lds.b64", .targets=R1250}, {.family="global.load.async.to.lds.b128", .targets=R1250}, {.family="global.store.async.from.lds.b8", .targets=R1250},
    {.family="global.store.async.from.lds.b32", .targets=R1250}, {.family="global.store.async.from.lds.b64", .targets=R1250}, {.family="global.store.async.from.lds.b128", .targets=R1250},
    {.family="s.cluster.barrier", .targets=R12 | R1250}, {.family="s.barrier.init", .targets=R12 | R1250}, {.family="s.barrier.join", .targets=R12 | R1250},
    {.family="s.barrier.leave", .targets=R12 | R1250}, {.family="s.barrier.signal.var", .targets=R12 | R1250}, {.family="s.wakeup.barrier", .targets=R1250},
    {.family="ds.load.tr16.b128", .targets=R1250}, {.family="global.load.tr.b128", .targets=R12 | R1250}, {.family="s.alloc.vgpr", .targets=R12 | R1250},
    {.family="raw.ptr.buffer.load.async.lds", .targets=G950},
    // gfx950 scaled MFMA (f8f6f4), gfx942 XF32, mixed fp8 x bf8, gfx950 i8 shapes
    {.family="mfma.scale.f32.16x16x128.f8f6f4", .targets=G950}, {.family="mfma.scale.f32.32x32x64.f8f6f4", .targets=G950}, {.family="mfma.f32.16x16x8.xf32", .targets=G942},
    {.family="mfma.f32.32x32x4.xf32", .targets=G942}, {.family="mfma.f32.16x16x32.fp8.bf8", .targets=G942 | G950}, {.family="mfma.f32.16x16x32.bf8.fp8", .targets=G942 | G950},
    {.family="mfma.f32.32x32x16.fp8.bf8", .targets=G942 | G950}, {.family="mfma.f32.32x32x16.bf8.fp8", .targets=G942 | G950}, {.family="mfma.i32.16x16x64.i8", .targets=G950},
    {.family="mfma.i32.32x32x32.i8", .targets=G950},
    // direct global->LDS DMA (byte size checked in checkConsts: 1/2/4; 12/16 on gfx950); gfx950 transposing LDS reads
    {.family="global.load.lds", .targets=CDNA | R10 | G906 | G908 | G94G}, {.family="ds.read.tr8.b64", .targets=G950}, {.family="ds.read.tr4.b64", .targets=G950},
    {.family="ds.read.tr6.b96", .targets=G950},
    // fp8 conversions (cvt.pk.f32.*), gfx950 scaled conversions
    {.family="cvt.pk.f32.fp8", .targets=G942 | G950 | R12 | R1250}, {.family="cvt.pk.f32.bf8", .targets=G942 | G950 | R12 | R1250}, {.family="cvt.scalef32.pk.f32.fp8", .targets=G950},
    {.family="cvt.scalef32.pk.f32.bf8", .targets=G950}, {.family="cvt.scalef32.f32.fp8", .targets=G950}, {.family="cvt.scalef32.f32.bf8", .targets=G950},
    {.family="cvt.scalef32.pk.fp8.f32", .targets=G950}, {.family="cvt.scalef32.pk.bf8.f32", .targets=G950},
    // wave reductions, misc
    {.family="wave.reduce.umin", .targets=ALL}, {.family="wave.reduce.umax", .targets=ALL}, {.family="wave.reduce.min", .targets=ALL},
    {.family="wave.reduce.max", .targets=ALL}, {.family="wave.reduce.add", .targets=ALL}, {.family="wave.reduce.and", .targets=ALL},
    {.family="wave.reduce.or", .targets=ALL}, {.family="wave.reduce.xor", .targets=ALL}, {.family="wave.reduce.fadd", .targets=ALL},
    {.family="wave.reduce.fmax", .targets=ALL}, {.family="alignbyte", .targets=ALL}, {.family="s.wqm", .targets=ALL},
    {.family="s.wait.event", .targets=R11 | R12}, {.family="s.wait.event.export.ready", .targets=R11 | R12}, {.family="fdot2.f32.bf16", .targets=G950 | R11 | R12},
    // packed buffer atomics (longest match: the .v2f16 / .v2bf16 forms are their own rows)
    {.family="raw.ptr.buffer.atomic.fadd.v2f16", .targets=CDNA | R12 | R1250 | G94G}, {.family="raw.ptr.buffer.atomic.fadd.v2bf16", .targets=G950 | R12 | R1250},
    // gfx1250 cluster ids (LLVM also lowers them elsewhere; allowed where clusters exist)
    {.family="cluster.id.x", .targets=R1250}, {.family="cluster.id.y", .targets=R1250}, {.family="cluster.id.z", .targets=R1250},
    {.family="cluster.workgroup.id.x", .targets=R1250}, {.family="cluster.workgroup.id.y", .targets=R1250}, {.family="cluster.workgroup.id.z", .targets=R1250},
});
// clang-format on

const char* kPrefix = "llvm.amdgcn.";

// ".i32", ".v8f32.v16f16", ".p8.p1": only LLVM type-overload segments may follow a family name, so
// "s.barrier" does not also admit "s.barrier.init" (a gfx12 instruction that crashes gfx11).
bool overloadSuffix(const std::string& s)
{
    size_t pos = 0;
    while(pos < s.size())
    {
        if(s[pos] != '.')
        {
            return false;
        }
        const size_t end = s.find('.', pos + 1);
        std::string seg
            = s.substr(pos + 1, end == std::string::npos ? std::string::npos : end - pos - 1);
        size_t i = 0;
        if(!seg.empty() && seg[0] == 'v')
        {
            i = 1;
            while(i < seg.size() && (std::isdigit(static_cast<unsigned char>(seg[i])) != 0))
            {
                ++i;
            }
            if(i == 1)
            {
                return false;
            }
        }
        std::string elem = seg.substr(i);
        bool ok = elem == "bf16";
        if(!ok && elem.size() >= 2 && (elem[0] == 'i' || elem[0] == 'f' || elem[0] == 'p'))
        {
            ok = true;
            for(size_t j = 1; j < elem.size(); ++j)
            {
                ok &= std::isdigit(static_cast<unsigned char>(elem[j])) != 0;
            }
        }
        if(!ok)
        {
            return false;
        }
        pos = end == std::string::npos ? s.size() : end;
    }
    return true;
}

const Row* findRow(const std::string& name)
{
    const std::string rest = name.substr(std::char_traits<char>::length(kPrefix));
    const Row* best = nullptr;
    size_t bestLen = 0;
    for(const Row& r : ROWS)
    {
        const size_t n = std::char_traits<char>::length(r.family);
        if(rest.compare(0, n, r.family) == 0 && (rest.size() == n || overloadSuffix(rest.substr(n)))
           && n > bestLen)
        {
            best = &r;
            bestLen = n;
        }
    }
    return best;
}

std::string classNames(uint32_t m)
{
    static const std::array<const char*, 10> s_names = {"gfx90a",
                                                        "gfx942",
                                                        "gfx950",
                                                        "gfx103x",
                                                        "gfx11",
                                                        "gfx12",
                                                        "gfx1250",
                                                        "gfx906",
                                                        "gfx908",
                                                        "gfx9-4-generic"};
    std::string s;
    for(size_t i = 0; i < s_names.size(); ++i)
    {
        if((m & (1u << i)) != 0u)
        {
            s += (s.empty() ? "" : ", ") + std::string(s_names[i]);
        }
    }
    return s;
}

uint32_t bits(const Type& t)
{
    return scalarBits(t.scalar) * t.lanes;
}

// Integer constants seen so far in the walk (constants are built before their uses).
using Consts = std::unordered_map<const Value*, int64_t>;

// s.setreg simm16 values kernels may write: hwreg(id, offset, size) = id | offset << 6 | (size - 1) << 11.
// Measured per class like a table row (compiles with the table bypassed, the ISA assembles with llvm-mc for
// every matrix target); the class restricts what a kernel may change on which hardware.
struct Setreg
{
    int64_t simm16;
    uint32_t classes;
    const char* what;
};
const auto SETREG = std::to_array<Setreg>({
    {.simm16 = 1 | (8 << 6),
     .classes = CDNA,
     .what = "hwreg(HW_REG_MODE, 8, 1): DX10_CLAMP, on CDNA (a kernel may clear it so v_exp passes "
             "NaN)"},
    {.simm16 = 1 | (24 << 6),
     .classes = R1250,
     .what = "hwreg(HW_REG_MODE, 24, 1), on gfx1250 (block-scaled GEMMs set it before "
             "s.prefetch.data)"},
});

std::string checkConsts(const Op& op,
                        uint32_t cls,
                        const std::string& target,
                        const std::string& at,
                        const Row& r,
                        const Consts& consts)
{
    const auto constAt = [&](size_t i, int64_t& v) {
        if(i >= op.operands.size())
        {
            return false;
        }
        const auto it = consts.find(op.operands[i]);
        if(it == consts.end())
        {
            return false;
        }
        v = it->second;
        return true;
    };
    const std::string fam = r.family;
    if(fam == "s.setreg")
    {
        int64_t v = 0;
        bool listed = false;
        if(constAt(0, v))
        {
            for(const Setreg& s : SETREG)
            {
                listed |= v == s.simm16 && ((s.classes & cls) != 0u);
            }
        }
        if(!listed)
        {
            std::string allowed;
            for(const Setreg& s : SETREG)
            {
                if((s.classes & cls) != 0u)
                {
                    allowed += (allowed.empty() ? "" : "; ") + std::to_string(s.simm16) + " = "
                               + s.what;
                }
            }
            return at
                   + "intrinsic 'llvm.amdgcn.s.setreg' may only write the hardware-register fields "
                     "in "
                     "src/core/intrinsics.cpp SETREG (a constant hwreg operand): "
                   + allowed;
        }
    }
    // ballot.i32 is the wave32 form; on a wave64 target LLVM cannot select it.
    if(fam == "ballot" && (op.result != nullptr) && op.result->type == Type::scalarTy(Scalar::I32))
    {
        if(const desc::TargetInfo* ti = desc::findTarget(target);
           (ti != nullptr) && ti->waveSize == 64)
        {
            return at + "intrinsic '" + op.strAttr + "' on " + target
                   + " (wave64): use llvm.amdgcn.ballot.i64";
        }
    }
    if(fam == "raw.ptr.buffer.load.lds" || fam == "global.load.lds")
    {
        int64_t v = 0;
        const bool ok = constAt(2, v)
                        && (v == 1 || v == 2 || v == 4 || (cls == G950 && (v == 12 || v == 16)));
        if(!ok)
        {
            return at + "intrinsic 'llvm.amdgcn." + fam + "' on " + target
                   + " takes a constant byte size (operand 3) of 1, 2 or 4"
                   + (cls == G950 ? ", 12 or 16" : "");
        }
    }
    return {};
}

// Generic masked memory intrinsics: the alignment operand must be a constant power of two. LLVM 23
// takes the alignment as a parameter attribute; the bitcode reader upgrades the old operand form
// and calls report_fatal_error on a bad value, which would end an in-process compile.
std::string
    checkMasked(const Op& op, const std::string& name, const std::string& at, const Consts& consts)
{
    struct MaskedForm
    {
        const char* prefix;
        size_t alignOperand;
    };
    static const std::array<MaskedForm, 4> s_kMasked
        = {{{.prefix = "llvm.masked.load.", .alignOperand = 1},
            {.prefix = "llvm.masked.gather.", .alignOperand = 1},
            {.prefix = "llvm.masked.store.", .alignOperand = 2},
            {.prefix = "llvm.masked.scatter.", .alignOperand = 2}}};
    for(const auto& m : s_kMasked)
    {
        if(!name.starts_with(m.prefix))
        {
            continue;
        }
        const auto it = m.alignOperand < op.operands.size()
                            ? consts.find(op.operands[m.alignOperand])
                            : consts.end();
        const int64_t a = it == consts.end() ? 0 : it->second;
        if(a <= 0 || (a & (a - 1)) != 0 || a > (int64_t(1) << 32))
        {
            std::string msg = at;
            msg.append("intrinsic '")
                .append(name)
                .append("': the alignment (operand ")
                .append(std::to_string(m.alignOperand + 1))
                .append(") must be a constant power of two");
            if(it != consts.end())
            {
                msg.append(", got ").append(std::to_string(a));
            }
            return msg;
        }
    }
    return {};
}

std::string checkOp(const Op& op, uint32_t cls, const std::string& target, const Consts& consts)
{
    const std::string& name = op.strAttr;
    const std::string at = op.loc.empty() ? "" : op.loc + ": ";
    if(auto e = checkMasked(op, name, at, consts); !e.empty())
    {
        return e;
    }
    // Integer immediates must fit 32 bits: wider constants in immarg slots crash selection.
    if(!name.starts_with(kPrefix))
    {
        return {};
    }
    // Measurement switch only (never set in production): measure what a port reaches once the
    // table has the rows it needs, with LLVM as the only judge. A missing instruction then aborts
    // in the backend instead of a diagnostic. Ignored in secure execution.
    static const bool s_noTable = intrinsicTableDisabled(isSecureExecution());
    if(s_noTable)
    {
        return {};
    }
    const Row* r = findRow(name);
    if(r == nullptr)
    {
        return at + "intrinsic '" + name
               + "' is not in jitkc's AMDGPU intrinsic table (src/core/intrinsics.cpp); LLVM "
                 "does not check "
                 "whether a target has an AMDGPU instruction, so each one is listed with the "
                 "targets it exists on";
    }
    if((r->targets & cls) == 0u)
    {
        return at + "intrinsic '" + name + "' does not exist on " + target
               + " (available on: " + classNames(r->targets) + ")";
    }
    if(r->wmmaABitsGfx11 != 0u)
    {
        // A is operand 0, or 1 for the integer forms (operand 0 is the A signedness flag).
        const size_t ai = name.find(".iu") != std::string::npos ? 1 : 0;
        const uint32_t want = cls == R11 ? r->wmmaABitsGfx11 : r->wmmaABitsGfx11 / 2;
        if(op.operands.size() <= ai || bits(op.operands[ai]->type) != want)
        {
            return at + "intrinsic '" + name + "' on " + target + " takes a " + std::to_string(want)
                   + "-bit A operand (gfx11 and gfx12 WMMA operand shapes differ), got "
                   + (op.operands.size() > ai ? op.operands[ai]->type.str() : std::string("none"));
        }
    }
    return checkConsts(op, cls, target, at, *r, consts);
}

// Target rules of the memory model: the cluster scope exists on gfx1250 only, !amdgpu.last.use on
// gfx12 and gfx1250.
std::string checkMemOp(const Op& op, uint32_t cls, const std::string& target)
{
    const std::string at = op.loc.empty() ? "" : op.loc + ": ";
    if(op.mem.ordering != Ordering::NOT_ATOMIC && op.mem.scope == SyncScope::CLUSTER
       && cls != R1250)
    {
        return at + std::string(opName(op.kind)) + ": scope 'cluster' exists on gfx1250 only (not "
               + target + ")";
    }
    if(((op.mem.md & MD_LAST_USE) != 0) && ((cls & (R12 | R1250)) == 0u))
    {
        return at + "load: md last_use (!amdgpu.last.use) exists on gfx12 and gfx1250 only (not "
               + target + ")";
    }
    // Packed f16 / bf16 atomic add: only where the hardware has the instruction (global_atomic_pk_add_*,
    // ds_pk_add_rtn_*; measured, tests/mm/check_mm.py). Elsewhere LLVM would expand it to a CAS loop.
    if(op.kind == OpKind::ATOMIC_RMW && (op.result != nullptr) && op.result->type.isVector())
    {
        const bool lds = op.operands[0]->type.space == Space::LDS;
        const bool bf = op.result->type.scalar == Scalar::BF16;
        const uint32_t ok = (lds || bf) ? (G942 | G950 | G94G | R12 | R1250)
                                        : (G90A | G942 | G950 | G94G | R12 | R1250);
        if((cls & ok) == 0u)
        {
            return at + "atomic add of " + op.result->type.str() + (lds ? " in LDS" : "") + ": "
                   + target
                   + " has no packed atomic add instruction (available on: " + classNames(ok)
                   + "); add the two halves with scalar f32 atomics, or reduce first";
        }
    }
    return {};
}

std::string walk(const Region& r, uint32_t cls, const std::string& target, Consts& consts)
{
    for(const Op* op : r.ops)
    {
        if(auto e = checkMemOp(*op, cls, target); !e.empty())
        {
            return e;
        }
        if(op->kind == OpKind::CONST_INT && (op->result != nullptr))
        {
            consts[op->result] = op->intAttr;
        }
        if(op->kind == OpKind::INTRINSIC)
        {
            if(auto e = checkOp(*op, cls, target, consts); !e.empty())
            {
                return e;
            }
        }
        for(const auto& sub : op->regions)
        {
            if(auto e = walk(*sub, cls, target, consts); !e.empty())
            {
                return e;
            }
        }
    }
    return {};
}

} // namespace

std::string checkIntrinsics(const Kernel& k, const std::string& target)
{
    Consts consts;
    for(const Op* op : k.consts)
    { // interned constants (no region)
        if(op->kind == OpKind::CONST_INT && (op->result != nullptr))
        {
            consts[op->result] = op->intAttr;
        }
    }
    if(auto e = walk(k.body, classOf(target), target, consts); !e.empty())
    {
        return e;
    }
    for(const auto& f : k.funcs)
    { // device functions (jitkc.func)
        if(auto e = walk(f->body, classOf(target), target, consts); !e.empty())
        {
            return e;
        }
    }
    return {};
}

bool intrinsicTableDisabled(bool secure)
{
    const auto e = getSecureEnv("JITKC_EXPERIMENT_NO_INTRINSIC_TABLE", secure);
    return e && !e->empty() && *e != "0";
}

std::string intrinsicTable()
{
    std::string s;
    for(const Row& r : ROWS)
    {
        s += std::string(kPrefix) + r.family + "\t" + classNames(r.targets) + "\n";
    }
    return s;
}

} // namespace jitkc
