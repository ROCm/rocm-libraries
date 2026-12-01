// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/intrinsics.h"
#include "core/env.h"
#include "desc/descriptor.h"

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
    if(!t)
        return 0;
    std::string n = t->name;
    if(n == "gfx90a")
        return G90A;
    if(n == "gfx942")
        return G942;
    if(n == "gfx950")
        return G950;
    if(n == "gfx906")
        return G906;
    if(n == "gfx908")
        return G908;
    if(n == "gfx9-4-generic")
        return G94G;
    if(std::string(t->wmmaLayout) == "gfx1250")
        return R1250;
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
const Row kRows[] = {
    // work-item ids, lanes, waves
    {"workitem.id.x", ALL}, {"workitem.id.y", ALL}, {"workitem.id.z", ALL},
    {"workgroup.id.x", ALL}, {"workgroup.id.y", ALL}, {"workgroup.id.z", ALL},
    {"readfirstlane", ALL}, {"readlane", ALL}, {"writelane", ALL},
    {"ds.bpermute", ALL}, {"ds.permute", ALL}, {"ds.swizzle", ALL},
    {"mbcnt.lo", ALL}, {"mbcnt.hi", ALL}, {"ballot", ALL}, {"icmp", ALL}, {"fcmp", ALL},
    {"update.dpp", ALL}, {"mov.dpp", ALL}, {"mov.dpp8", RDNA | R1250},
    {"permlane16", RDNA | R1250}, {"permlanex16", RDNA | R1250}, {"permlane64", R11 | R12 | R1250},
    // v_permlane{16,32}_swap_b32: result {i32, i32} (jitkc.intrinsic "{i32,i32}"); llvm-mc accepts
    // permlane32.swap on gfx950 only, permlane16.swap on gfx950 and gfx1250.
    {"permlane32.swap", G950}, {"permlane16.swap", G950 | R1250},
    {"set.inactive", ALL}, {"strict.wwm", ALL}, {"wwm", ALL}, {"wqm", ALL}, {"strict.wqm", ALL},
    {"wavefrontsize", ALL}, {"groupstaticsize", ALL},
    // scheduling and synchronisation
    {"s.barrier", ALL}, {"wave.barrier", ALL}, {"sched.barrier", ALL}, {"sched.group.barrier", ALL},
    {"iglp.opt", ALL}, {"s.setprio", ALL}, {"s.sleep", ALL}, {"s.waitcnt", CDNA | RDNA | G906 | G908 | G94G}, // gfx12: LLVM emits the legacy s_waitcnt, which the gfx12 assembler takes (measured)
    {"s.barrier.signal", R12 | R1250}, {"s.barrier.wait", R12 | R1250},
    // gfx12 / gfx1250 split wait counters (jitkc.wait maps vm / vs / lgkm / exp onto them).
    {"s.wait.loadcnt", R12 | R1250}, {"s.wait.storecnt", R12 | R1250}, {"s.wait.dscnt", R12 | R1250},
    {"s.wait.kmcnt", R12 | R1250}, {"s.wait.expcnt", R12},
    {"s.memtime", CDNA | R10 | G906 | G908 | G94G}, {"s.memrealtime", CDNA | R10 | G906 | G908 | G94G},
    // Hardware-register writes: only the (field, target class) pairs in kSetreg (checkConsts).
    {"s.setreg", CDNA | R1250},
    // Scalar data prefetch (s_prefetch_data, gfx12 and gfx1250: compiles and assembles there, "Cannot
    // select" everywhere else). gfx1250 block-scaled GEMMs prefetch their scale rows with it.
    {"s.prefetch.data", R12 | R1250},
    // Per-lane global prefetch (global_prefetch_b8): gfx1250 only (compiles and assembles there only).
    {"global.prefetch", R1250},
    // math
    {"exp2", ALL}, {"rcp", ALL}, {"rsq", ALL}, {"sqrt", ALL}, {"log", ALL}, {"sin", ALL}, {"cos", ALL},
    {"fract", ALL}, {"frexp.mant", ALL}, {"frexp.exp", ALL}, {"fmed3", ALL},
    {"cvt.pkrtz", ALL}, {"perm", ALL}, {"ubfe", ALL}, {"sbfe", ALL}, {"class", ALL},
    {"div.scale", CDNA | RDNA | R1250}, {"div.fmas", CDNA | RDNA | R1250}, {"div.fixup", CDNA | RDNA | R1250}, {"fma.legacy", ALL}, {"fmul.legacy", ALL},
    {"fdot2", CDNA | RDNA | G906 | G908 | G94G},
    // memory
    {"make.buffer.rsrc", ALL}, {"raw.ptr.buffer.load", ALL}, {"raw.ptr.buffer.store", ALL},
    {"struct.ptr.buffer.load", ALL}, {"struct.ptr.buffer.store", ALL}, {"raw.buffer.load", ALL},
    {"raw.buffer.store", ALL}, {"s.buffer.load", ALL}, {"raw.ptr.buffer.atomic.add", ALL},
    {"raw.ptr.buffer.atomic.fadd", CDNA | R11 | R12 | R1250 | G94G},
    // Buffer -> LDS DMA (buffer_load_dword ... lds); the byte size is checked in checkOp
    // (1/2/4 on CDNA, also 12/16 on gfx950: buffer_load_dwordx3/x4 ... lds).
    {"raw.ptr.buffer.load.lds", CDNA | R10 | G906 | G908 | G94G},
    // ds_read_b64_tr_b16 (transposing LDS read, gfx950)
    {"ds.read.tr16.b64", G950},
    {"implicitarg.ptr", CDNA | RDNA | R1250}, {"dispatch.ptr", CDNA | RDNA | R1250}, {"kernarg.segment.ptr", CDNA | RDNA | R1250}, {"dispatch.id", ALL},
    // WMMA, gfx11 / gfx12 shapes (wave32)
    {"wmma.f32.16x16x16.f16", R11 | R12, 256}, {"wmma.f32.16x16x16.bf16", R11 | R12, 256},
    {"wmma.f16.16x16x16.f16", R11 | R12, 256}, {"wmma.bf16.16x16x16.bf16", R11 | R12, 256},
    {"wmma.i32.16x16x16.iu8", R11 | R12, 128}, {"wmma.i32.16x16x16.iu4", R11 | R12, 64},
    {"wmma.f32.16x16x16.fp8.fp8", R12}, {"wmma.f32.16x16x16.fp8.bf8", R12},
    {"wmma.f32.16x16x16.bf8.fp8", R12}, {"wmma.f32.16x16x16.bf8.bf8", R12}, {"wmma.i32.16x16x32.iu4", R12},
    // MFMA, CDNA
    {"mfma.f32.32x32x8f16", CDNA | G908 | G94G}, {"mfma.f32.16x16x16f16", CDNA | G908 | G94G}, {"mfma.f32.32x32x4f16", CDNA | G908 | G94G},
    {"mfma.f32.16x16x4f16", CDNA | G908 | G94G}, {"mfma.f32.4x4x4f16", CDNA | G908 | G94G}, {"mfma.f32.32x32x2f32", CDNA | G908 | G94G},
    {"mfma.f32.16x16x4f32", CDNA | G908 | G94G}, {"mfma.f32.32x32x1f32", CDNA | G908 | G94G}, {"mfma.f32.16x16x1f32", CDNA | G908 | G94G},
    {"mfma.f32.4x4x1f32", CDNA | G908 | G94G}, {"mfma.f32.32x32x8bf16.1k", CDNA | G94G}, {"mfma.f32.16x16x16bf16.1k", CDNA | G94G},
    {"mfma.f32.32x32x4bf16.1k", CDNA | G94G}, {"mfma.f32.16x16x4bf16.1k", CDNA | G94G}, {"mfma.f32.4x4x4bf16.1k", CDNA | G94G},
    {"mfma.f64.16x16x4f64", CDNA | G94G}, {"mfma.f64.4x4x4f64", CDNA | G94G},
    {"mfma.i32.32x32x8i8", G90A | G908}, {"mfma.i32.16x16x16i8", G90A | G908},
    {"mfma.i32.32x32x16.i8", G942 | G950 | G94G}, {"mfma.i32.16x16x32.i8", G942 | G950 | G94G},
    {"mfma.f32.16x16x32.fp8.fp8", G942 | G950}, {"mfma.f32.16x16x32.bf8.bf8", G942 | G950},
    {"mfma.f32.32x32x16.fp8.fp8", G942 | G950}, {"mfma.f32.32x32x16.bf8.bf8", G942 | G950},
    {"mfma.f32.16x16x32.f16", G950}, {"mfma.f32.32x32x16.f16", G950},
    {"mfma.f32.16x16x32.bf16", G950}, {"mfma.f32.32x32x16.bf16", G950},
    {"smfmac.f32.16x16x32.f16", G942 | G950 | G94G}, {"smfmac.f32.32x32x16.f16", G942 | G950 | G94G},
    {"smfmac.f32.16x16x32.bf16", G942 | G950 | G94G}, {"smfmac.f32.32x32x16.bf16", G942 | G950 | G94G},
    // conversions
    {"cvt.pk.fp8.f32", G942 | G950 | R12 | R1250}, {"cvt.pk.bf8.f32", G942 | G950 | R12 | R1250},
    {"cvt.f32.fp8", G942 | G950 | R12 | R1250}, {"cvt.f32.bf8", G942 | G950 | R12 | R1250},
    // ---- Every row below measured by tests/robust/intrinsic_probes.py and probe_verify.py: compiled
    // with the table bypassed AND assembled by llvm-mc for each processor of the class.
    // gfx1250 WMMA (16x16x32 f16/bf16, fp8/bf8 x64 and x128, scaled f8f6f4)
    {"wmma.f32.16x16x32.f16", R1250}, {"wmma.f32.16x16x32.bf16", R1250}, {"wmma.f32.16x16x64.fp8.fp8", R1250},
    {"wmma.f32.16x16x64.fp8.bf8", R1250}, {"wmma.f32.16x16x64.bf8.fp8", R1250}, {"wmma.f32.16x16x64.bf8.bf8", R1250},
    {"wmma.f32.16x16x128.fp8.fp8", R1250}, {"wmma.scale.f32.16x16x128.f8f6f4", R1250}, {"wmma.scale16.f32.16x16x128.f8f6f4", R1250},
    // gfx1250 tensor data mover, async global<->LDS, waits, named / cluster barriers, transposing loads
    {"tensor.load.to.lds", R1250}, {"tensor.store.from.lds", R1250}, {"s.wait.tensorcnt", R1250},
    {"s.wait.asynccnt", R1250}, {"global.load.async.to.lds.b8", R1250}, {"global.load.async.to.lds.b32", R1250},
    {"global.load.async.to.lds.b64", R1250}, {"global.load.async.to.lds.b128", R1250}, {"global.store.async.from.lds.b8", R1250},
    {"global.store.async.from.lds.b32", R1250}, {"global.store.async.from.lds.b64", R1250}, {"global.store.async.from.lds.b128", R1250},
    {"s.cluster.barrier", R12 | R1250}, {"s.barrier.init", R12 | R1250}, {"s.barrier.join", R12 | R1250},
    {"s.barrier.leave", R12 | R1250}, {"s.barrier.signal.var", R12 | R1250}, {"s.wakeup.barrier", R1250},
    {"ds.load.tr16.b128", R1250}, {"global.load.tr.b128", R12 | R1250}, {"s.alloc.vgpr", R12 | R1250},
    {"raw.ptr.buffer.load.async.lds", G950},
    // gfx950 scaled MFMA (f8f6f4), gfx942 XF32, mixed fp8 x bf8, gfx950 i8 shapes
    {"mfma.scale.f32.16x16x128.f8f6f4", G950}, {"mfma.scale.f32.32x32x64.f8f6f4", G950}, {"mfma.f32.16x16x8.xf32", G942},
    {"mfma.f32.32x32x4.xf32", G942}, {"mfma.f32.16x16x32.fp8.bf8", G942 | G950}, {"mfma.f32.16x16x32.bf8.fp8", G942 | G950},
    {"mfma.f32.32x32x16.fp8.bf8", G942 | G950}, {"mfma.f32.32x32x16.bf8.fp8", G942 | G950}, {"mfma.i32.16x16x64.i8", G950},
    {"mfma.i32.32x32x32.i8", G950},
    // direct global->LDS DMA (byte size checked in checkConsts: 1/2/4; 12/16 on gfx950); gfx950 transposing LDS reads
    {"global.load.lds", CDNA | R10 | G906 | G908 | G94G}, {"ds.read.tr8.b64", G950}, {"ds.read.tr4.b64", G950},
    {"ds.read.tr6.b96", G950},
    // fp8 conversions (cvt.pk.f32.*), gfx950 scaled conversions
    {"cvt.pk.f32.fp8", G942 | G950 | R12 | R1250}, {"cvt.pk.f32.bf8", G942 | G950 | R12 | R1250}, {"cvt.scalef32.pk.f32.fp8", G950},
    {"cvt.scalef32.pk.f32.bf8", G950}, {"cvt.scalef32.f32.fp8", G950}, {"cvt.scalef32.f32.bf8", G950},
    {"cvt.scalef32.pk.fp8.f32", G950}, {"cvt.scalef32.pk.bf8.f32", G950},
    // wave reductions, misc
    {"wave.reduce.umin", ALL}, {"wave.reduce.umax", ALL}, {"wave.reduce.min", ALL},
    {"wave.reduce.max", ALL}, {"wave.reduce.add", ALL}, {"wave.reduce.and", ALL},
    {"wave.reduce.or", ALL}, {"wave.reduce.xor", ALL}, {"wave.reduce.fadd", ALL},
    {"wave.reduce.fmax", ALL}, {"alignbyte", ALL}, {"s.wqm", ALL},
    {"s.wait.event", R11 | R12}, {"s.wait.event.export.ready", R11 | R12}, {"fdot2.f32.bf16", G950 | R11 | R12},
    // packed buffer atomics (longest match: the .v2f16 / .v2bf16 forms are their own rows)
    {"raw.ptr.buffer.atomic.fadd.v2f16", CDNA | R12 | R1250 | G94G}, {"raw.ptr.buffer.atomic.fadd.v2bf16", G950 | R12 | R1250},
    // gfx1250 cluster ids (LLVM also lowers them elsewhere; allowed where clusters exist)
    {"cluster.id.x", R1250}, {"cluster.id.y", R1250}, {"cluster.id.z", R1250},
    {"cluster.workgroup.id.x", R1250}, {"cluster.workgroup.id.y", R1250}, {"cluster.workgroup.id.z", R1250},
};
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
            return false;
        size_t end = s.find('.', pos + 1);
        std::string seg
            = s.substr(pos + 1, end == std::string::npos ? std::string::npos : end - pos - 1);
        size_t i = 0;
        if(!seg.empty() && seg[0] == 'v')
        {
            i = 1;
            while(i < seg.size() && std::isdigit(static_cast<unsigned char>(seg[i])))
                ++i;
            if(i == 1)
                return false;
        }
        std::string elem = seg.substr(i);
        bool ok = elem == "bf16";
        if(!ok && elem.size() >= 2 && (elem[0] == 'i' || elem[0] == 'f' || elem[0] == 'p'))
        {
            ok = true;
            for(size_t j = 1; j < elem.size(); ++j)
                ok &= std::isdigit(static_cast<unsigned char>(elem[j])) != 0;
        }
        if(!ok)
            return false;
        pos = end == std::string::npos ? s.size() : end;
    }
    return true;
}

const Row* findRow(const std::string& name)
{
    std::string rest = name.substr(std::char_traits<char>::length(kPrefix));
    const Row* best = nullptr;
    size_t bestLen = 0;
    for(const Row& r : kRows)
    {
        size_t n = std::char_traits<char>::length(r.family);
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
    static const char* names[] = {"gfx90a",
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
    for(int i = 0; i < 10; ++i)
        if(m & (1u << i))
            s += (s.empty() ? "" : ", ") + std::string(names[i]);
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
const Setreg kSetreg[] = {
    {1 | (8 << 6),
     CDNA,
     "hwreg(HW_REG_MODE, 8, 1): DX10_CLAMP, on CDNA (FlyDSL CDNA attention clears it so v_exp "
     "passes NaN)"},
    {1 | (24 << 6),
     R1250,
     "hwreg(HW_REG_MODE, 24, 1), on gfx1250 (block-scaled GEMMs set it before "
     "s.prefetch.data)"},
};

std::string checkConsts(const Op& op,
                        uint32_t cls,
                        const std::string& target,
                        const std::string& at,
                        const Row& r,
                        const Consts& consts)
{
    auto constAt = [&](size_t i, int64_t& v) {
        if(i >= op.operands.size())
            return false;
        auto it = consts.find(op.operands[i]);
        if(it == consts.end())
            return false;
        v = it->second;
        return true;
    };
    const std::string fam = r.family;
    if(fam == "s.setreg")
    {
        int64_t v = 0;
        bool listed = false;
        if(constAt(0, v))
            for(const Setreg& s : kSetreg)
                listed |= v == s.simm16 && (s.classes & cls);
        if(!listed)
        {
            std::string allowed;
            for(const Setreg& s : kSetreg)
                if(s.classes & cls)
                    allowed += (allowed.empty() ? "" : "; ") + std::to_string(s.simm16) + " = "
                               + s.what;
            return at
                   + "intrinsic 'llvm.amdgcn.s.setreg' may only write the hardware-register fields "
                     "in "
                     "src/core/intrinsics.cpp kSetreg (a constant hwreg operand): "
                   + allowed;
        }
    }
    // ballot.i32 is the wave32 form; on a wave64 target LLVM cannot select it.
    if(fam == "ballot" && op.result && op.result->type == Type::scalarTy(Scalar::I32))
        if(const desc::TargetInfo* ti = desc::findTarget(target); ti && ti->waveSize == 64)
            return at + "intrinsic '" + op.strAttr + "' on " + target
                   + " (wave64): use llvm.amdgcn.ballot.i64";
    if(fam == "raw.ptr.buffer.load.lds" || fam == "global.load.lds")
    {
        int64_t v = 0;
        bool ok = constAt(2, v)
                  && (v == 1 || v == 2 || v == 4 || (cls == G950 && (v == 12 || v == 16)));
        if(!ok)
            return at + "intrinsic 'llvm.amdgcn." + fam + "' on " + target
                   + " takes a constant byte size (operand 3) of 1, 2 or 4"
                   + (cls == G950 ? ", 12 or 16" : "");
    }
    return {};
}

// Generic masked memory intrinsics: the alignment operand must be a constant power of two. LLVM 23
// takes the alignment as a parameter attribute; the bitcode reader upgrades the old operand form
// and calls report_fatal_error on a bad value, which would end an in-process compile.
std::string
    checkMasked(const Op& op, const std::string& name, const std::string& at, const Consts& consts)
{
    static const struct
    {
        const char* prefix;
        size_t alignOperand;
    } kMasked[] = {{"llvm.masked.load.", 1},
                   {"llvm.masked.gather.", 1},
                   {"llvm.masked.store.", 2},
                   {"llvm.masked.scatter.", 2}};
    for(const auto& m : kMasked)
    {
        if(name.rfind(m.prefix, 0) != 0)
            continue;
        auto it = m.alignOperand < op.operands.size() ? consts.find(op.operands[m.alignOperand])
                                                      : consts.end();
        const int64_t a = it == consts.end() ? 0 : it->second;
        if(a <= 0 || (a & (a - 1)) != 0 || a > (int64_t(1) << 32))
            return at + "intrinsic '" + name + "': the alignment (operand "
                   + std::to_string(m.alignOperand + 1) + ") must be a constant power of two"
                   + (it == consts.end() ? std::string() : ", got " + std::to_string(a));
    }
    return {};
}

std::string checkOp(const Op& op, uint32_t cls, const std::string& target, const Consts& consts)
{
    const std::string& name = op.strAttr;
    std::string at = op.loc.empty() ? "" : op.loc + ": ";
    if(auto e = checkMasked(op, name, at, consts); !e.empty())
        return e;
    // Integer immediates must fit 32 bits: wider constants in immarg slots crash selection.
    if(name.rfind(kPrefix, 0) != 0)
        return {};
    // Measurement switch only (never set in production): measure what a port reaches once the
    // table has the rows it needs, with LLVM as the only judge. A missing instruction then aborts
    // in the backend instead of a diagnostic.
    static const bool noTable = [] {
        const auto e = jitkc::getEnv("JITKC_EXPERIMENT_NO_INTRINSIC_TABLE");
        return e && !e->empty() && *e != "0";
    }();
    if(noTable)
        return {};
    const Row* r = findRow(name);
    if(!r)
        return at + "intrinsic '" + name
               + "' is not in jitkc's AMDGPU intrinsic table (src/core/intrinsics.cpp); LLVM "
                 "does not check "
                 "whether a target has an AMDGPU instruction, so each one is listed with the "
                 "targets it exists on";
    if(!(r->targets & cls))
        return at + "intrinsic '" + name + "' does not exist on " + target
               + " (available on: " + classNames(r->targets) + ")";
    if(r->wmmaABitsGfx11)
    {
        // A is operand 0, or 1 for the integer forms (operand 0 is the A signedness flag).
        size_t ai = name.find(".iu") != std::string::npos ? 1 : 0;
        uint32_t want = cls == R11 ? r->wmmaABitsGfx11 : r->wmmaABitsGfx11 / 2;
        if(op.operands.size() <= ai || bits(op.operands[ai]->type) != want)
            return at + "intrinsic '" + name + "' on " + target + " takes a " + std::to_string(want)
                   + "-bit A operand (gfx11 and gfx12 WMMA operand shapes differ), got "
                   + (op.operands.size() > ai ? op.operands[ai]->type.str() : std::string("none"));
    }
    return checkConsts(op, cls, target, at, *r, consts);
}

// Target rules of the memory model: the cluster scope exists on gfx1250 only, !amdgpu.last.use on
// gfx12 and gfx1250.
std::string checkMemOp(const Op& op, uint32_t cls, const std::string& target)
{
    std::string at = op.loc.empty() ? "" : op.loc + ": ";
    if(op.mem.ordering != Ordering::NotAtomic && op.mem.scope == SyncScope::Cluster && cls != R1250)
        return at + std::string(opName(op.kind)) + ": scope 'cluster' exists on gfx1250 only (not "
               + target + ")";
    if((op.mem.md & MdLastUse) && !(cls & (R12 | R1250)))
        return at + "load: md last_use (!amdgpu.last.use) exists on gfx12 and gfx1250 only (not "
               + target + ")";
    // Packed f16 / bf16 atomic add: only where the hardware has the instruction (global_atomic_pk_add_*,
    // ds_pk_add_rtn_*; measured, tests/mm/check_mm.py). Elsewhere LLVM would expand it to a CAS loop.
    if(op.kind == OpKind::AtomicRmw && op.result && op.result->type.isVector())
    {
        const bool lds = op.operands[0]->type.space == Space::Lds,
                   bf = op.result->type.scalar == Scalar::BF16;
        const uint32_t ok = (lds || bf) ? (G942 | G950 | G94G | R12 | R1250)
                                        : (G90A | G942 | G950 | G94G | R12 | R1250);
        if(!(cls & ok))
            return at + "atomic add of " + op.result->type.str() + (lds ? " in LDS" : "") + ": "
                   + target
                   + " has no packed atomic add instruction (available on: " + classNames(ok)
                   + "); add the two halves with scalar f32 atomics, or reduce first";
    }
    return {};
}

std::string walk(const Region& r, uint32_t cls, const std::string& target, Consts& consts)
{
    for(const Op* op : r.ops)
    {
        if(auto e = checkMemOp(*op, cls, target); !e.empty())
            return e;
        if(op->kind == OpKind::ConstInt && op->result)
            consts[op->result] = op->intAttr;
        if(op->kind == OpKind::Intrinsic)
            if(auto e = checkOp(*op, cls, target, consts); !e.empty())
                return e;
        for(const auto& sub : op->regions)
            if(auto e = walk(*sub, cls, target, consts); !e.empty())
                return e;
    }
    return {};
}

} // namespace

std::string checkIntrinsics(const Kernel& k, const std::string& target)
{
    Consts consts;
    for(const Op* op : k.consts) // interned constants (no region)
        if(op->kind == OpKind::ConstInt && op->result)
            consts[op->result] = op->intAttr;
    if(auto e = walk(k.body, classOf(target), target, consts); !e.empty())
        return e;
    for(const auto& f : k.funcs) // device functions (jitkc.func)
        if(auto e = walk(f->body, classOf(target), target, consts); !e.empty())
            return e;
    return {};
}

std::string intrinsicTable()
{
    std::string s;
    for(const Row& r : kRows)
        s += std::string(kPrefix) + r.family + "\t" + classNames(r.targets) + "\n";
    return s;
}

} // namespace jitkc
