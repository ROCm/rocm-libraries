// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The compile request's host half (the C API library, jitkc_client, links no LLVM): knob
// resolution, fusion request, module snapshot, content key, and the bounded metadata loader. Generation
// and code generation are in generate.cpp (the compiler library).
#include "core/compiler.h"
#include "core/fusion.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>

#include <string>

namespace jitkc
{

using json = nlohmann::json;

// cmake/build_id.cmake: the git commit of the source tree (+ "-dirty"), "unknown", or -DJITKC_BUILD_ID.
extern const char* const kBuildIdSuffix;

// Part of every content key (and of the worker handshake): a compiler built from other sources gives
// other keys, so a persisted artifact is never served by a compiler that might generate other bytes.
const char* buildId()
{
    static const std::string id = std::string("jitkc-0.0.1+") + kBuildIdSuffix;
    return id.c_str();
}

// FNV-1a over a list of fields with length prefixes, run with two offsets for a 128-bit key.
std::string contentKey(const std::vector<std::string>& fields)
{
    auto run = [&](uint64_t h) {
        for(const std::string& f : fields)
        {
            uint64_t n = f.size();
            for(int i = 0; i < 8; ++i)
            {
                h ^= (n >> (8 * i)) & 0xff;
                h *= 1099511628211ull;
            }
            for(unsigned char c : f)
            {
                h ^= c;
                h *= 1099511628211ull;
            }
        }
        return h;
    };
    char buf[40];
    std::snprintf(buf,
                  sizeof(buf),
                  "%016llx%016llx",
                  static_cast<unsigned long long>(run(14695981039346656037ull)),
                  static_cast<unsigned long long>(run(0x9e3779b97f4a7c15ull)));
    return buf;
}

static desc::Val jsonVal(const json& j)
{
    if(j.is_boolean())
        return desc::Val(j.get<bool>());
    if(j.is_number_integer())
        return desc::Val(j.get<int64_t>());
    return desc::Val(j.get<std::string>());
}

std::string codeObjectDigest(const std::vector<uint8_t>& bytes)
{
    uint64_t h = 14695981039346656037ull;
    for(uint8_t c : bytes)
    {
        h ^= c;
        h *= 1099511628211ull;
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

static std::string artifactFromMetadataJson(const std::string& text, Artifact& a);

// Metadata comes back from caches and disk, so it is untrusted input: wrong JSON types and
// out-of-range offsets are diagnostics, never exceptions or out-of-bounds kernarg writes.
std::string artifactFromMetadata(const std::string& text, Artifact& a)
{
    try
    {
        return artifactFromMetadataJson(text, a);
    }
    catch(const std::exception& e)
    {
        return std::string("artifact metadata: wrong value type: ") + e.what();
    }
}

static std::string artifactFromMetadataJson(const std::string& text, Artifact& a)
{
    json j;
    try
    {
        j = json::parse(text);
    }
    catch(const std::exception& e)
    {
        return std::string("artifact metadata: invalid JSON: ") + e.what();
    }
    if(!j.is_object() || j.value("schema", "") != "jitkc.artifact/v0")
        return "artifact metadata: schema must be jitkc.artifact/v0";
    a.metadataJson = text;
    a.symbol = j.value("symbol", "");
    a.target = j.value("target", "");
    a.key = j.value("key", "");
    // Kernarg segments are small (the hardware limit is 4 KiB of explicit args on most targets);
    // 64 KiB bounds every offset check below with room to spare.
    constexpr int64_t kMaxKernarg = 1 << 16;
    int64_t kernarg = j.value("kernarg_size", int64_t(0));
    if(kernarg < 0 || kernarg > kMaxKernarg)
        return "artifact metadata: kernarg_size " + std::to_string(kernarg) + " out of range";
    a.kernargSize = static_cast<uint32_t>(kernarg);
    a.args.clear();
    for(const json& p : j.value("params", json::array()))
    {
        ArgInfo ai;
        ai.name = p.value("name", "");
        int64_t off = p.value("offset", int64_t(0)), size = p.value("size", int64_t(0));
        if(p.contains("fields"))
        {
            // By-value struct param: every field must be a scalar that lies inside the param's bytes.
            if(!p["fields"].is_array() || p["fields"].empty())
                return "artifact metadata: param " + ai.name + " has an empty field list";
            for(const json& f : p["fields"])
            {
                ArgField af;
                af.name = f.value("name", "");
                auto ft = ir::parseType(f.value("type", ""));
                if(!ft || !ft->isScalar())
                    return "artifact metadata: bad type for field " + af.name + " of param "
                           + ai.name;
                af.type = *ft;
                int64_t foff = f.value("offset", int64_t(0));
                int64_t fsize = (ir::scalarBits(af.type.scalar) + 7) / 8;
                if(foff < 0 || foff + fsize > size)
                    return "artifact metadata: field " + af.name + " of param " + ai.name
                           + " offset " + std::to_string(foff) + " lies outside the param's "
                           + std::to_string(size) + " bytes";
                af.offset = static_cast<uint32_t>(foff);
                ai.fields.push_back(af);
            }
            if(off < 0 || size <= 0 || off + size > kMaxKernarg)
                return "artifact metadata: param " + ai.name + " offset " + std::to_string(off)
                       + " / size " + std::to_string(size) + " is invalid";
        }
        else
        {
            auto t = ir::parseType(p.value("type", ""));
            if(!t)
                return "artifact metadata: bad type for param " + ai.name;
            ai.type = *t;
            uint32_t need = ai.type.isPointer()
                                ? 8
                                : (ir::scalarBits(ai.type.scalar) + 7) / 8 * ai.type.lanes;
            if(off < 0 || size < need || off + size > kMaxKernarg)
                return "artifact metadata: param " + ai.name + " offset " + std::to_string(off)
                       + " / size " + std::to_string(size) + " is invalid for type "
                       + ai.type.str();
        }
        ai.offset = static_cast<uint32_t>(off);
        ai.size = static_cast<uint32_t>(size);
        for(const json& f : p.value("facts", json::array()))
            ai.facts.push_back(f.get<std::string>());
        a.args.push_back(ai);
    }
    json launch = j.value("launch", json::object());
    json wg = launch.value("workgroup", json::array({1, 1, 1}));
    json grid = launch.value("grid", json::array({"1", "1", "1"}));
    if(!wg.is_array() || wg.size() != 3 || !grid.is_array() || grid.size() != 3)
        return "artifact metadata: launch.workgroup and launch.grid must have 3 entries";
    for(int i = 0; i < 3; ++i)
    {
        int64_t w = wg[i].get<int64_t>();
        if(w < 1 || w > 1024)
            return "artifact metadata: launch.workgroup[" + std::to_string(i) + "] out of range";
        a.workgroup[i] = static_cast<uint32_t>(w);
        a.grid[i] = grid[i].get<std::string>();
    }
    a.dynamicLds = launch.value("dynamic_lds", "0");
    a.codeObjectDigest = j.value("code_object", json::object()).value("fnv1a64", "");
    int64_t lds = j.value("resources", json::object()).value("lds_bytes", int64_t(0));
    if(lds < 0 || lds > (int64_t(1) << 32) - 1)
        return "artifact metadata: resources.lds_bytes out of range";
    a.staticLds = static_cast<uint32_t>(lds);
    a.applicability.clear();
    for(const json& e : j.value("applicability", json::array()))
        a.applicability.push_back(e.get<std::string>());
    auto lets = std::make_shared<std::vector<std::pair<std::string, std::string>>>();
    for(const json& l : j.value("let", json::array()))
        lets->emplace_back(l.value("name", ""), l.value("expr", ""));
    a.lets = lets;
    a.knobs.clear();
    json knobs = j.value("knobs", json::object());
    for(auto& [k, v] : knobs.items())
        a.knobs[k] = jsonVal(v);
    return {};
}

Stage prepareCompile(const CompileRequest& req,
                     const std::string& toolchain,
                     PreparedCompile& p,
                     std::string& diag)
{
    const desc::Descriptor& d = *req.descriptor;
    if(auto e = desc::resolveKnobs(d, req.knobs, req.target, p.knobs); !e.empty())
    {
        diag = e;
        return Stage::Unsupported;
    }

    p.language = "lua";
    if(req.kernelFile)
        if(auto it = req.kernelFile->header.find("language"); it != req.kernelFile->header.end())
            p.language = it->second;
    if(auto e = fusion::parseHooks(d.sourceText, p.hooks); !e.empty())
    {
        diag = e;
        return Stage::Parse;
    }
    if(!req.fusionJson.empty())
        if(auto e = fusion::parseRequest(req.fusionJson, p.hooks, p.fusionReq); !e.empty())
        {
            diag = e;
            return Stage::Unsupported;
        }
    // Modules the kernel imports (transitively): resolved and read here, before the key, so the
    // key covers every module's text and generation runs exactly that text. A compile worker gets
    // the host's snapshot (resolvedModules) instead of reading files itself.
    if(req.resolvedModules)
        p.modules = *req.resolvedModules;
    else if(req.kernelFile && !req.generator)
        if(auto e = resolveModules(req.kernelFile->code, req.modules, p.modules); !e.empty())
        {
            diag = e;
            return Stage::Parse;
        }
    // The std pin: a kernel names the std major it is written against; another major fails
    // closed before anything runs. Checked whenever the kernel imports std.
    if(p.modules.usesStd())
    {
        const std::string& v = p.modules.stdVersion;
        const std::string major = v.substr(0, v.find('.'));
        if(!d.stdPin.empty() && d.stdPin != major)
        {
            diag = "descriptor '" + d.name + "' pins jitkc-std major " + d.stdPin + " (\"std\": \""
                   + d.stdPin + "\"), but this compiler's std is "
                   + (v.empty() ? std::string("unversioned (no VERSION file)") : v)
                   + "; compile it with a matching std (std_dir / --std-dir) or port the kernel";
            return Stage::Unsupported;
        }
        if(d.stdPin.empty())
            p.warnings.push_back("descriptor '" + d.name
                                 + "' imports jitkc-std but does not pin its major (add \"std\": \""
                                 + (major.empty() ? std::string("1") : major)
                                 + "\"); compiled against std "
                                 + (v.empty() ? "(unversioned)" : v));
    }
    // Key inputs (A5). The descriptor enters canonicalized (parsed and re-serialized: whitespace and
    // key order do not matter), as does the fusion request; knobs enter resolved (an explicit
    // default equals an omitted knob). The kernel text enters raw: it is a program, and a comment
    // or blank line moves the kernel lines that diagnostics and BIR locations name.
    p.key = contentKey({buildId(),
                        toolchain,
                        json::parse(d.sourceText).dump(),
                        req.kernelText,
                        p.modules.keyText(),
                        desc::knobsJson(p.knobs),
                        req.target,
                        req.generator ? "native-generator" : p.language,
                        p.fusionReq.canonical});
    return Stage::Ok;
}

uint64_t maxScratchPerLane(const desc::TargetInfo& t)
{
    // COMPUTE_TMPRING_SIZE.WAVESIZE (LLVM GCNSubtarget::getMaxWaveScratchSize): gfx9/gfx10 a 13-bit
    // field in units of 256 dwords, gfx11 15 bits in units of 64 dwords, gfx12 (and gfx1250) 18 bits
    // in units of 64 dwords. Per lane: divided by the wave size.
    uint64_t wave = t.gfxMajor >= 12   ? 256ull * ((1u << 18) - 1)
                    : t.gfxMajor == 11 ? 256ull * ((1u << 15) - 1)
                                       : 1024ull * ((1u << 13) - 1);
    return wave / static_cast<uint64_t>(t.waveSize);
}

} // namespace jitkc
