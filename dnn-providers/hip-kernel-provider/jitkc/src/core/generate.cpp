// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Generation + code generation (the compiler library, jitkc_compiler): what runs in jitkc-worker (every
// compile of the C API and jitkc), jitkc bir (the front end only) and the test tools. Links LLVM; the C API
// library (jitkc_client) never does.
#include "codegen/codegen.h"
#include "core/compiler.h"
#include "core/env.h"
#include "core/fusion.h"
#include "core/intrinsics.h"
#include "core/local_compiler.h"
#include "core/phase.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <regex>
#include <sstream>
#include <utility>

namespace jitkc
{

using json = nlohmann::json;

namespace
{

json valJson(const desc::Val& v)
{
    if(auto* i = std::get_if<int64_t>(&v))
    {
        return *i;
    }
    if(auto* b = std::get_if<bool>(&v))
    {
        return *b;
    }
    return std::get<std::string>(v);
}

// LLVM rejects a kernel whose static LDS exceeds the target with "local memory (N) exceeds limit
// (M) in function 'f'". Returns the structured jitkc diagnostic for it, or "" if diag is
// some other error.
std::string mapLdsOverflow(const std::string& diag, const std::string& target)
{
    const size_t at = diag.find("local memory (");
    if(at == std::string::npos || diag.find("exceeds limit", at) == std::string::npos)
    {
        return {};
    }
    const long long used = std::atoll(diag.c_str() + at + 14);
    return "resource limit: LDS: the kernel allocates " + std::to_string(used)
           + " bytes of LDS, more than the " + std::to_string(desc::findTarget(target)->ldsBytes)
           + " bytes a workgroup may use on " + target
           + "; shrink the jitkc.lds buffers (or add a descriptor constraint on target.lds_bytes)";
}

} // namespace

Stage compileKernel(const CompileRequest& req, Artifact& out, std::string& diag)
{
    PreparedCompile p;
    if(const Stage s = prepareCompile(req, codegen::toolchainVersion(), p, diag); s != Stage::OK)
    {
        return s;
    }
    return compilePrepared(req, p, out, diag);
}

Stage compilePrepared(const CompileRequest& req,
                      const PreparedCompile& p,
                      Artifact& out,
                      std::string& diag)
{
    const desc::Descriptor& d = *req.descriptor;
    const desc::KnobValues& knobs = p.knobs;
    const std::vector<fusion::HookDecl>& hooks = p.hooks;
    const fusion::Request& fusionReq = p.fusionReq;
    const ModuleSet& modules = p.modules;
    const std::string& language = p.language;
    const std::string& key = p.key;

    // Declare params from the descriptor: the kernel code only ever sees these.
    ir::Kernel k;
    k.name = d.entry;
    ir::Builder b(k);
    GenContext gc{.b = b,
                  .params = {},
                  .knobs = knobs,
                  .target = req.target,
                  .chunkName = d.kernelFile,
                  .firstLine = (req.kernelFile != nullptr) ? req.kernelFile->codeFirstLine : 1};
    gc.modules = &modules;
    gc.hookDecls = &hooks;
    gc.fusionRequest = &fusionReq;
    gc.llvmVersion = codegen::llvmVersion();
    if(const desc::TargetInfo* ti = desc::findTarget(req.target);
       (ti != nullptr) && gc.llvmVersion[0] < ti->minLlvm)
    {
        diag = "target " + req.target + " needs LLVM " + std::to_string(ti->minLlvm)
               + " or newer; this compiler links LLVM " + std::to_string(gc.llvmVersion[0]) + "."
               + std::to_string(gc.llvmVersion[1]);
        return Stage::UNSUPPORTED;
    }
    std::vector<ArgInfo> args;
    for(const desc::ParamDecl& p : d.params)
    {
        std::string err;
        if(p.hostOnly)
        {
            continue; // a launch value, not a kernel argument
        }
        if(p.isStruct())
        {
            // By-value struct: one kernarg; each field is a named value for the kernel code.
            ArgInfo ai;
            ai.name = p.name;
            std::vector<std::pair<std::string, ir::Type>> fts;
            uint32_t off = 0;
            for(const desc::ParamFieldDecl& f : p.fields)
            {
                const std::string fs = desc::expandTemplate(f.typeTemplate, knobs, err);
                auto ft = err.empty() ? ir::parseType(fs) : std::nullopt;
                if(!ft || !ft->isScalar() || ft->scalar == ir::Scalar::I1)
                {
                    diag = "param '" + p.name + "' field '" + f.name + "': bad type '" + fs + "'"
                           + (err.empty() ? "" : ": " + err);
                    return Stage::PARSE;
                }
                const uint32_t sz = ir::scalarBits(ft->scalar) / 8;
                off = (off + sz - 1) / sz * sz;
                ai.fields.push_back({.name = f.name, .type = *ft, .offset = off});
                off += sz;
                fts.emplace_back(f.name, *ft);
            }
            std::vector<ir::Value*> vs = b.structParam(p.name, fts);
            for(size_t i = 0; i < vs.size(); ++i)
            {
                gc.params[p.fields[i].name] = vs[i];
            }
            for(const desc::Expr& f : p.facts)
            {
                ai.facts.push_back(f.text());
            }
            args.push_back(ai);
            continue;
        }
        const std::string ts = desc::expandTemplate(p.typeTemplate, knobs, err);
        if(!err.empty())
        {
            diag = "param '" + p.name + "': " + err;
            return Stage::PARSE;
        }
        auto t = ir::parseType(ts);
        if(!t || t->isVoid())
        {
            diag = "param '" + p.name + "': bad type '" + ts + "'";
            return Stage::PARSE;
        }
        // Kernel arguments point to global (or constant) memory; an LDS, private or buffer-resource
        // pointer cannot be passed in, and indexing a buffer resource crashes LLVM.
        if(t->isPointer() && t->space != ir::Space::GLOBAL && t->space != ir::Space::CONSTANT)
        {
            diag = "param '" + p.name + "': type '" + ts
                   + "' cannot be a kernel argument (pointer params are ptr<T,global> or "
                     "ptr<T,constant>)";
            return Stage::PARSE;
        }
        gc.params[p.name] = b.param(p.name, *t, p.attrs);
        // Facts usable by codegen (jitkc.param_facts("assume")): bounds and a multiple of an integer scalar.
        if(t->isScalar() && t->isIntElem() && t->scalar != ir::Scalar::I1 && !k.params.empty())
        {
            ir::ParamAttrs& pa = k.params.back().attrs;
            static const std::regex s_bound(R"(^\s*(\w+)\s*(>=|>|<=|<)\s*(-?\d+)\s*$)");
            static const std::regex s_multiple(R"(^\s*(\w+)\s*%\s*(\d+)\s*==\s*0\s*$)");
            for(const desc::Expr& f : p.facts)
            {
                std::smatch m;
                const std::string& text = f.text();
                if(std::regex_match(text, m, s_bound) && m[1] == p.name)
                {
                    const int64_t v = std::stoll(m[3]);
                    const std::string op = m[2];
                    if(op == ">=" || op == ">")
                    {
                        const int64_t lo = op == ">" ? v + 1 : v;
                        pa.lo = pa.hasLo ? std::max(pa.lo, lo) : lo;
                        pa.hasLo = true;
                    }
                    else
                    {
                        const int64_t hi = op == "<" ? v - 1 : v;
                        pa.hi = pa.hasHi ? std::min(pa.hi, hi) : hi;
                        pa.hasHi = true;
                    }
                }
                else if(std::regex_match(text, m, s_multiple) && m[1] == p.name
                        && std::stoull(m[2]) > 1)
                {
                    pa.multipleOf = std::stoull(m[2]);
                }
            }
        }
        ArgInfo ai;
        ai.name = p.name;
        ai.type = *t;
        for(const desc::Expr& f : p.facts)
        {
            ai.facts.push_back(f.text());
        }
        args.push_back(ai);
    }

    // Fusion params follow the descriptor's params in the kernel signature.
    for(const fusion::ExtraParam& p : fusionReq.params)
    {
        if(gc.params.contains(p.name))
        {
            diag = "fusion param '" + p.name + "' collides with a descriptor param";
            return Stage::UNSUPPORTED;
        }
        const ir::Type t = *ir::parseType(p.type);
        gc.params[p.name] = b.param(p.name, t, p.attrs);
        ArgInfo ai;
        ai.name = p.name;
        ai.type = t;
        args.push_back(ai);
    }
    // Lets marked for the kernel follow: wave-uniform arguments whose values the host evaluates when it
    // packs the arguments (jitkcArtifactPackKernargs), read with jitkc.let("name").
    for(const desc::LetDecl& l : d.lets)
    {
        if(l.kernelType.empty())
        {
            continue;
        }
        if(gc.params.contains(l.name))
        {
            diag = "let '" + l.name + "' collides with a kernel param";
            return Stage::UNSUPPORTED;
        }
        const ir::Type t = *ir::parseType(l.kernelType);
        gc.lets[l.name] = b.param(l.name, t, ir::ParamAttrs{});
        ArgInfo ai;
        ai.name = l.name;
        ai.type = t;
        ai.let = true;
        args.push_back(ai);
    }
    gc.hook = [&](const std::string& name,
                  ir::Value* v,
                  const std::map<std::string, ir::Value*>& coords,
                  ir::Value* valid) {
        const fusion::HookDecl* decl = nullptr;
        for(const fusion::HookDecl& h : hooks)
        {
            if(h.name == name)
            {
                decl = &h;
            }
        }
        if(!decl)
        {
            b.fail("kernel code calls hook '" + name
                   + "', which the descriptor's fusion section does not declare");
            return v;
        }
        std::string err;
        ir::Value* r = fusion::apply(b, *decl, fusionReq, gc.params, v, coords, valid, err);
        if(!err.empty())
        {
            b.fail(err);
        }
        return r;
    };

    // Workgroup size comes from the descriptor and is baked into the kernel.
    const desc::Expr::Env knobEnv
        = d.withLets([&](const std::string& n) -> std::optional<desc::Val> {
              if(const auto it = knobs.find(n); it != knobs.end())
              {
                  return it->second;
              }
              if(n.starts_with("target."))
              {
                  return desc::targetFact(req.target, n.substr(7));
              }
              return std::nullopt;
          });
    std::array<uint32_t, 3> wg{};
    for(int i = 0; i < 3; ++i)
    {
        std::string err;
        auto v = d.launch.workgroup[i].eval(knobEnv, err);
        if(!v || !std::holds_alternative<int64_t>(*v) || std::get<int64_t>(*v) < 1
           || std::get<int64_t>(*v) > 1024)
        {
            diag = "launch.workgroup[" + std::to_string(i) + "] '" + d.launch.workgroup[i].text()
                   + "': " + (err.empty() ? "must be an integer in 1..1024" : err);
            return Stage::UNSUPPORTED;
        }
        wg[i] = static_cast<uint32_t>(std::get<int64_t>(*v));
    }
    b.setWorkgroupSize(wg[0], wg[1], wg[2]);

    Generator gen = req.generator;
    if(!gen)
    {
        if(language == "lua")
        {
            // jkl is a jkl-inspired language, so jkl-era kernel files run unchanged once they say so
            diag = "kernel file language 'lua': jitkc's kernel language is jkl (a "
                   "source-compatible subset of "
                   "Lua 5.4): write 'language: jkl' (kb/language/jkl.md)";
            return Stage::PARSE;
        }
        if(language != "jkl")
        {
            diag = "kernel file language '" + language + "' is not supported (jkl only)";
            return Stage::PARSE;
        }
        gen = jklGenerator(*req.kernelFile, d.kernelFile);
    }
    const auto tGen = std::chrono::steady_clock::now();
    setPhase("front end (kernel code builds BIR)");
    const std::string genErr = gen(gc);
    const double genMs
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tGen)
              .count();
    if(const auto& e = genErr; !e.empty())
    {
        diag = e;
        // jitkc.require (in the kernel or in a module it imports) rejects a knob combination or
        // target: that is "unsupported", not a generator bug.
        return e.find(": unsupported: ") != std::string::npos ? Stage::UNSUPPORTED
                                                              : Stage::GENERATE;
    }
    if(!b.ok())
    {
        diag = "kernel code: " + b.error();
        return Stage::GENERATE;
    }
    setPhase("BIR verify and checks");
    if(const auto e = ir::verify(k); !e.empty())
    {
        diag = "kernel code: " + e;
        return Stage::GENERATE;
    }
    if(const auto e = checkIntrinsics(k, req.target); !e.empty())
    {
        diag = "kernel code: " + e;
        return Stage::UNSUPPORTED;
    }
    if(req.emitBir || req.birOnly)
    {
        out.bir = ir::print(k, req.birOnly && req.birLocations);
        if(req.birOnly && req.birLocations)
        {
            for(const auto& [key, text] : gc.notes)
            {
                out.bir.append("note ").append(key).append(" = ").append(text).append("\n");
            }
        }
    }
    if(req.birOnly)
    {
        return Stage::OK;
    }

    // Device variables (jitkc.var) are declared storage, not live registers: every jitkc.var is a whole
    // scalar or vector (no dynamic indexing), so SROA/mem2reg promotes all of them to SSA values, and
    // what the kernel needs in registers is what is live at once (attention kernels that declare
    // 1-1.5 KiB per lane of loop state allocate under 256 VGPRs). So the declared size is not a
    // register-file limit. The hard ceiling is the hardware's: one lane's private (scratch) segment
    // (maxScratchPerLane). Storage beyond it could not be held even if all of it spilled, and LLVM
    // assumes every frame offset is below it (GCNSubtarget::getKnownHighZeroBitsForFrameIndex), so it
    // is never compiled. Above the register file it is only a warning; the post-codegen resource
    // report below says what was actually spilled. Compile time is bounded by the compile worker's
    // deadline and memory cap.
    std::vector<std::string> warnings = p.warnings;
    if(k.ops.size() > ir::WARN_OPS)
    {
        warnings.push_back(
            "large kernel: " + std::to_string(k.ops.size()) + " BIR ops (above "
            + std::to_string(ir::WARN_OPS)
            + ", LLVM's time grows faster than linearly: tens of seconds "
              "at 60k ops of unrolled code); prefer jitkc.for_ device loops to jkl unrolling");
    }
    const desc::TargetInfo* ti = desc::findTarget(req.target);
    const uint64_t maxLane = maxScratchPerLane(*ti);
    {
        uint64_t varBytes = 0;
        for(const auto& op : k.ops)
        {
            if(op->kind == ir::OpKind::VAR_ALLOC)
            {
                varBytes += static_cast<uint64_t>((ir::scalarBits(op->result->type.scalar) + 7) / 8)
                            * op->result->type.lanes;
            }
        }
        // gfx90a+: 512 VGPR+AGPR (one file); gfx908: 256 VGPRs, its AGPRs hold only MFMA operands
        // and copies (v_accvgpr_read / write); others: 256 VGPRs. x 4 B.
        const bool unifiedAgprs
            = ti->isCdna && ti->waveSize == 64 && std::string(ti->name) != "gfx908";
        const uint64_t regBytes = unifiedAgprs ? 2048 : 1024;
        if(varBytes > maxLane)
        {
            diag = "resource limit: scratch: the kernel's jitkc.var storage is "
                   + std::to_string(varBytes) + " bytes per thread, more than the "
                   + std::to_string(maxLane) + "-byte private segment one lane of " + req.target
                   + " can address, even if all of it spilled. Shrink the per-wave tile, or add a "
                     "descriptor constraint that excludes this knob combination";
            return Stage::UNSUPPORTED;
        }
        if(varBytes > regBytes)
        {
            warnings.push_back(
                "jitkc.var storage is " + std::to_string(varBytes)
                + " bytes per thread, more than the " + std::to_string(regBytes)
                + "-byte register file of " + req.target
                + ": it fits only if not all of it is live at once (see resources for spills)");
        }
    }

    // Static LDS fits the target before LLVM sees it: LLVM's own check runs late, after sizes
    // that overflow 32 bits have already been folded.
    {
        uint64_t ldsBytes = 0;
        for(const auto& op : k.ops)
        {
            if(op->kind == ir::OpKind::LDS_ALLOC)
            {
                ldsBytes += static_cast<uint64_t>(op->intAttr)
                            * ((ir::scalarBits(op->result->type.scalar) + 7) / 8);
            }
        }
        const auto limit = static_cast<uint64_t>(desc::findTarget(req.target)->ldsBytes);
        if(ldsBytes > limit)
        {
            diag = "resource limit: LDS: the kernel allocates " + std::to_string(ldsBytes)
                   + " bytes of LDS, more than the " + std::to_string(limit)
                   + " bytes a workgroup may use on " + req.target
                   + "; shrink the jitkc.lds buffers (or add a descriptor constraint on "
                     "target.lds_bytes)";
            return Stage::UNSUPPORTED;
        }
    }

    const codegen::Options co{.target = req.target,
                              .keepLlvmText = req.emitLlvm,
                              .keepIsa = req.emitIsa,
                              .kernargPreload = kernargPreloadFor(req.target),
                              .debugLines = req.debugLines,
                              .debugFile = d.kernelFile};
    codegen::Output cg;
    const std::string cgErr = codegen::compile(k, co, cg);
    // Measurement aid (JITKC_PHASE_TIMES=1): one stderr line per compile with the BIR op count and the
    // time of each phase. Times never enter the metadata (artifacts are deterministic).
    if(const auto pt = jitkc::getEnv("JITKC_PHASE_TIMES"); pt && !pt->empty() && *pt != "0")
    {
        std::fprintf(stderr,
                     "jitkc-phase-times kernel=%s target=%s ops=%zu gen_ms=%.1f emit_ms=%.1f "
                     "front_o3_ms=%.1f back_ms=%.1f link_ms=%.1f codegen_ms=%.1f\n",
                     d.name.c_str(),
                     req.target.c_str(),
                     k.ops.size(),
                     genMs,
                     cg.emitMs,
                     cg.frontO3Ms,
                     cg.backMs,
                     cg.linkMs,
                     cg.codegenMs);
    }
    if(const auto& e = cgErr; !e.empty())
    {
        if(const auto lds = mapLdsOverflow(e, req.target); !lds.empty())
        {
            diag = lds;
            return Stage::UNSUPPORTED;
        }
        diag = e;
        return Stage::COMPILE;
    }

    // Map the code object's explicit kernel arguments onto descriptor params (same order).
    json md = json::parse(cg.metadataJson.empty() ? "[]" : cg.metadataJson);
    if(!md.is_array() || md.empty())
    {
        diag = "code object has no kernel metadata";
        return Stage::COMPILE;
    }
    const json& km = md[0];
    const json mdArgs = km.value(".args", json::array());
    size_t explicitArgs = 0;
    for(const json& a : mdArgs)
    {
        const std::string kind = a.value(".value_kind", "");
        if(kind.starts_with("hidden_"))
        {
            continue;
        }
        if(explicitArgs >= args.size())
        {
            diag = "code object has more explicit kernel arguments than the descriptor declares";
            return Stage::COMPILE;
        }
        args[explicitArgs].offset = a.value(".offset", 0u);
        args[explicitArgs].size = a.value(".size", 0u);
        ++explicitArgs;
    }
    // Resource limit: static LDS from the code object, plus dynamic LDS when the descriptor's
    // expression depends only on knobs and target facts (param-dependent amounts are checked at
    // launch by jitkcArtifactLaunchDims).
    {
        const int64_t ldsLimit = desc::findTarget(req.target)->ldsBytes;
        const int64_t staticLds = km.value(".group_segment_fixed_size", int64_t(0));
        int64_t dynLds = 0;
        if(d.launch.dynamicLds)
        {
            std::string err;
            if(auto v = d.launch.dynamicLds->eval(knobEnv, err);
               v && std::holds_alternative<int64_t>(*v))
            {
                dynLds = std::get<int64_t>(*v);
            }
        }
        if(dynLds < 0)
        {
            diag = "launch.dynamic_lds '" + d.launch.dynamicLds->text() + "' is negative ("
                   + std::to_string(dynLds) + ")";
            return Stage::UNSUPPORTED;
        }
        if(dynLds > ldsLimit
           || staticLds + dynLds > ldsLimit) // first test keeps the sum from overflowing
        {
            diag = "resource limit: LDS: the kernel uses " + std::to_string(staticLds)
                   + " bytes of static LDS"
                   + ((dynLds != 0) ? " + " + std::to_string(dynLds) + " bytes of dynamic LDS"
                                    : std::string())
                   + ", more than the " + std::to_string(ldsLimit)
                   + " bytes a workgroup may use on " + req.target;
            return Stage::UNSUPPORTED;
        }
    }
    if(explicitArgs != args.size())
    {
        diag = "code object has " + std::to_string(explicitArgs)
               + " explicit arguments, descriptor declares " + std::to_string(args.size());
        return Stage::COMPILE;
    }

    json meta;
    meta["schema"] = "jitkc.artifact/v0";
    meta["kernel"] = d.name;
    meta["symbol"] = km.value(".name", d.entry);
    meta["target"] = req.target;
    meta["key"] = key;
    meta["compiler"] = {{"jitkc", buildId()}, {"llvm", cg.llvmVersion}};
    json knobsJ = json::object();
    for(const auto& [n, v] : knobs)
    {
        knobsJ[n] = valJson(v);
    }
    meta["knobs"] = knobsJ;
    json params = json::array();
    for(const ArgInfo& a : args)
    {
        if(a.fields.empty())
        {
            json pj = {{"name", a.name},
                       {"type", a.type.str()},
                       {"offset", a.offset},
                       {"size", a.size},
                       {"facts", a.facts}};
            if(a.let)
            {
                pj["let"] = true; // the host evaluates the let of this name
            }
            params.push_back(std::move(pj));
            continue;
        }
        json fields = json::array();
        for(const ArgField& f : a.fields)
        {
            fields.push_back({{"name", f.name}, {"type", f.type.str()}, {"offset", f.offset}});
        }
        params.push_back({{"name", a.name},
                          {"type", "struct"},
                          {"offset", a.offset},
                          {"size", a.size},
                          {"facts", a.facts},
                          {"fields", fields}});
    }
    meta["params"] = params;
    meta["kernarg_size"] = km.value(".kernarg_segment_size", 0u);
    json grid = json::array();
    for(const desc::Expr& g : d.launch.grid)
    {
        grid.push_back(g.text());
    }
    meta["launch"] = {{"workgroup", {wg[0], wg[1], wg[2]}},
                      {"grid", grid},
                      {"dynamic_lds", d.launch.dynamicLds ? d.launch.dynamicLds->text() : "0"}};
    json appl = json::array();
    for(const desc::Expr& e : d.applicability)
    {
        appl.push_back(e.text());
    }
    meta["applicability"] = appl;
    if(!d.lets.empty())
    {
        // Launch and applicability expressions may read lets; an artifact carries them so it can
        // be launched from its metadata alone.
        json lets = json::array();
        for(const desc::LetDecl& l : d.lets)
        {
            lets.push_back({{"name", l.name}, {"expr", l.expr.text()}});
        }
        meta["let"] = lets;
    }
    json hooksJ = json::array();
    for(const fusion::HookDecl& h : hooks)
    {
        hooksJ.push_back({{"name", h.name},
                          {"kind", h.prologue ? "prologue" : "epilogue"},
                          {"param", h.param},
                          {"coords", h.coords}});
    }
    meta["hooks"] = hooksJ;
    meta["fusion"] = fusionReq.canonical.empty() ? json(nullptr) : json::parse(fusionReq.canonical);
    // Modules the kernel names with jitkc.import string literals (transitively, so a superset of the
    // ones a given knob vector runs), with the file read and a digest of its text; the key covers
    // the same text.
    json modsJ = json::array();
    for(const auto& [name, m] : modules.found)
    {
        modsJ.push_back({{"name", name},
                         {"file", m.chunk},
                         {"path", m.path},
                         {"digest", moduleDigest(m.text)}});
    }
    meta["modules"] = modsJ;
    if(modules.usesStd())
    {
        meta["std_version"] = modules.stdVersion;
    }
    // jitkc.note: opaque to the compiler; only written when a kernel or module published one, so
    // other artifacts' metadata is unchanged.
    if(!gc.notes.empty())
    {
        json notes = json::object();
        for(const auto& [key, text] : gc.notes)
        {
            notes[key] = json::parse(text);
        }
        meta["notes"] = notes;
    }
    meta["resources"]
        = {{"vgpr", km.value(".vgpr_count", 0)},
           {"sgpr", km.value(".sgpr_count", 0)},
           {"agpr", km.value(".agpr_count", 0)},
           {"vgpr_spill", km.value(".vgpr_spill_count", 0)},
           {"sgpr_spill", km.value(".sgpr_spill_count", 0)},
           // SGPR spills split by where they go: VGPR lanes (v_writelane / v_readlane, no memory
           // traffic) or memory through scratch. LLVM spills SGPRs to VGPR lanes and falls back to
           // memory only when it has no lanes left; the code object counts both together, so a
           // kernel with any scratch has its SGPR spills counted as memory spills (conservative).
           {"sgpr_spill_lanes",
            km.value(".private_segment_fixed_size", 0) == 0 ? km.value(".sgpr_spill_count", 0) : 0},
           {"sgpr_spill_memory",
            km.value(".private_segment_fixed_size", 0) == 0 ? 0 : km.value(".sgpr_spill_count", 0)},
           {"lds_bytes", km.value(".group_segment_fixed_size", 0)},
           {"scratch_bytes", km.value(".private_segment_fixed_size", 0)},
           {"wavefront_size", km.value(".wavefront_size", 0)}};
    // Post-codegen resource report. A private segment beyond the hardware's per-lane limit cannot be
    // launched (COMPUTE_TMPRING_SIZE.WAVESIZE): an error. Spills to scratch above SCRATCH_WARN_BYTES
    // (one register file's worth) usually mean a tile too large for the target: a warning, in the
    // metadata and through the log callback.
    {
        const int64_t scratch = km.value(".private_segment_fixed_size", int64_t(0));
        const int64_t vSpill = km.value(".vgpr_spill_count", int64_t(0));
        if(scratch < 0 || std::cmp_greater(scratch, maxLane))
        {
            diag = "resource limit: scratch: the kernel needs " + std::to_string(scratch)
                   + " bytes of private memory per thread"
                   + ((vSpill != 0) ? " (" + std::to_string(vSpill) + " VGPRs spilled)"
                                    : std::string())
                   + ", more than the " + std::to_string(maxLane) + " bytes one lane of "
                   + req.target + " can address";
            return Stage::UNSUPPORTED;
        }
        if(std::cmp_greater(scratch, SCRATCH_WARN_BYTES))
        {
            warnings.push_back(
                "register spills: " + std::to_string(vSpill) + " VGPRs spilled, "
                + std::to_string(scratch) + " bytes of scratch per thread on " + req.target
                + " (slow memory traffic; shrink the per-wave tile or the loop state)");
        }
    }
    if(!warnings.empty())
    {
        meta["warnings"] = warnings;
    }
    meta["amdhsa"] = km;
    meta["code_object"]
        = {{"bytes", cg.codeObject.size()}, {"fnv1a64", codeObjectDigest(cg.codeObject)}};

    out.metadataJson = meta.dump(2);
    if(const auto e = artifactFromMetadata(out.metadataJson, out); !e.empty())
    {
        diag = e;
        return Stage::COMPILE;
    }
    out.codeObject = std::move(cg.codeObject);
    out.relocatable = std::move(cg.relocatable);
    out.llvm = std::move(cg.llvmText);
    out.isa = std::move(cg.isa);

    return Stage::OK;
}

std::shared_ptr<const worker::LocalCompiler> localCompiler()
{
    auto lc = std::make_shared<worker::LocalCompiler>();
    lc->toolchain = codegen::toolchainVersion();
    lc->compile =
        [](const CompileRequest& req, const PreparedCompile& p, Artifact& out, std::string& diag) {
            return compilePrepared(req, p, out, diag);
        };
    return lc;
}

} // namespace jitkc
