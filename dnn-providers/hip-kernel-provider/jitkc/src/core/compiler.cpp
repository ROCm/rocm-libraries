// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The compile request's host half (the C API library, jitkc_client, links no LLVM): knob
// resolution, fusion request, module snapshot, content key, and the bounded metadata loader. Generation
// and code generation are in generate.cpp (the compiler library).
#include "core/compiler.h"
#include "core/env.h"
#include "core/fusion.h"
#include "core/input_limits.h"
#include "core/phase.h"
#include "core/secure_env.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>

#include <string>
#include <utility>

namespace jitkc
{

using json = nlohmann::json;

// cmake/build_id.cmake: -DJITKC_BUILD_ID, the git commit of the source tree (+ "-dirty"), or "src-" and a
// hash of the compiler's sources (a source archive).
extern const char* const BUILD_ID_SUFFIX;

// Part of every content key (and of the worker handshake): a compiler built from other sources gives
// other keys, so a persisted artifact is never served by a compiler that might generate other bytes.
const char* buildId()
{
    static const std::string s_id = std::string("jitkc-0.0.1+") + BUILD_ID_SUFFIX;
    return s_id.c_str();
}

bool kernargPreloadFor(const std::string& target)
{
    const std::string chip = target.substr(0, target.find(':'));
    if(chip != "gfx942" && chip != "gfx950")
    {
        return false;
    }
    static const bool s_on = kernargPreloadRequested(isSecureExecution());
    return s_on;
}

bool kernargPreloadRequested(bool secure)
{
    return getSecureEnv("JITKC_KERNARG_PRELOAD", secure).value_or("") == "1";
}

bool debugLinesRequested(bool secure)
{
    return getSecureEnv("JITKC_DEBUG_LINES", secure).value_or("") == "1";
}

// FNV-1a over a list of fields with length prefixes, run with two offsets for a 128-bit key.
std::string contentKey(const std::vector<std::string>& fields)
{
    const auto run = [&](uint64_t h) {
        for(const std::string& f : fields)
        {
            const uint64_t n = f.size();
            for(int i = 0; i < 8; ++i)
            {
                h ^= (n >> (8 * i)) & 0xff;
                h *= 1099511628211ull;
            }
            for(const unsigned char c : f)
            {
                h ^= c;
                h *= 1099511628211ull;
            }
        }
        return h;
    };
    std::array<char, 40> buf{};
    std::snprintf(buf.data(),
                  buf.size(),
                  "%016llx%016llx",
                  static_cast<unsigned long long>(run(14695981039346656037ull)),
                  static_cast<unsigned long long>(run(0x9e3779b97f4a7c15ull)));
    return buf.data();
}

static desc::Val jsonVal(const json& j)
{
    if(j.is_boolean())
    {
        return {j.get<bool>()};
    }
    if(j.is_number_integer())
    {
        return {j.get<int64_t>()};
    }
    return {j.get<std::string>()};
}

std::string codeObjectDigest(const std::vector<uint8_t>& bytes)
{
    uint64_t h = 14695981039346656037ull;
    for(const uint8_t c : bytes)
    {
        h ^= c;
        h *= 1099511628211ull;
    }
    std::array<char, 20> buf{};
    std::snprintf(buf.data(), buf.size(), "%016llx", static_cast<unsigned long long>(h));
    return buf.data();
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
    if(const auto err = jsonNestingError(text, "the document"); !err.empty())
    {
        return "artifact metadata: " + err;
    }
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
    {
        return "artifact metadata: schema must be jitkc.artifact/v0";
    }
    a.metadataJson = text;
    a.symbol = j.value("symbol", "");
    a.target = j.value("target", "");
    a.key = j.value("key", "");
    // Kernarg segments are small (the hardware limit is 4 KiB of explicit args on most targets);
    // 64 KiB bounds every offset check below with room to spare.
    constexpr int64_t MAX_KERNARG = 1 << 16;
    const int64_t kernarg = j.value("kernarg_size", int64_t(0));
    if(kernarg < 0 || kernarg > MAX_KERNARG)
    {
        return "artifact metadata: kernarg_size " + std::to_string(kernarg) + " out of range";
    }
    a.kernargSize = static_cast<uint32_t>(kernarg);
    a.args.clear();
    for(const json& p : j.value("params", json::array()))
    {
        ArgInfo ai;
        ai.name = p.value("name", "");
        const int64_t off = p.value("offset", int64_t(0));
        const int64_t size = p.value("size", int64_t(0));
        if(p.contains("fields"))
        {
            // By-value struct param: every field must be a scalar that lies inside the param's bytes.
            if(!p["fields"].is_array() || p["fields"].empty())
            {
                return "artifact metadata: param " + ai.name + " has an empty field list";
            }
            for(const json& f : p["fields"])
            {
                ArgField af;
                af.name = f.value("name", "");
                auto ft = ir::parseType(f.value("type", ""));
                if(!ft || !ft->isScalar())
                {
                    return "artifact metadata: bad type for field " + af.name + " of param "
                           + ai.name;
                }
                af.type = *ft;
                const int64_t foff = f.value("offset", int64_t(0));
                const int64_t fsize = (ir::scalarBits(af.type.scalar) + 7) / 8;
                if(foff < 0 || foff + fsize > size)
                {
                    return "artifact metadata: field " + af.name + " of param " + ai.name
                           + " offset " + std::to_string(foff) + " lies outside the param's "
                           + std::to_string(size) + " bytes";
                }
                af.offset = static_cast<uint32_t>(foff);
                ai.fields.push_back(af);
            }
            if(off < 0 || size <= 0 || off + size > MAX_KERNARG)
            {
                return "artifact metadata: param " + ai.name + " offset " + std::to_string(off)
                       + " / size " + std::to_string(size) + " is invalid";
            }
        }
        else
        {
            auto t = ir::parseType(p.value("type", ""));
            if(!t)
            {
                return "artifact metadata: bad type for param " + ai.name;
            }
            ai.type = *t;
            const uint32_t need = ai.type.isPointer()
                                      ? 8
                                      : (ir::scalarBits(ai.type.scalar) + 7) / 8 * ai.type.lanes;
            if(off < 0 || std::cmp_less(size, need) || off + size > MAX_KERNARG)
            {
                return "artifact metadata: param " + ai.name + " offset " + std::to_string(off)
                       + " / size " + std::to_string(size) + " is invalid for type "
                       + ai.type.str();
            }
        }
        ai.offset = static_cast<uint32_t>(off);
        ai.size = static_cast<uint32_t>(size);
        for(const json& f : p.value("facts", json::array()))
        {
            ai.facts.push_back(f.get<std::string>());
        }
        ai.let = p.value("let", false);
        if(ai.let && (!ai.fields.empty() || ai.type.isPointer()))
        {
            return "artifact metadata: let param " + ai.name + " must be an integer scalar";
        }
        a.args.push_back(ai);
    }
    const json launch = j.value("launch", json::object());
    json wg = launch.value("workgroup", json::array({1, 1, 1}));
    json grid = launch.value("grid", json::array({"1", "1", "1"}));
    if(!wg.is_array() || wg.size() != 3 || !grid.is_array() || grid.size() != 3)
    {
        return "artifact metadata: launch.workgroup and launch.grid must have 3 entries";
    }
    for(int i = 0; i < 3; ++i)
    {
        const int64_t w = wg[i].get<int64_t>();
        if(w < 1 || w > 1024)
        {
            return "artifact metadata: launch.workgroup[" + std::to_string(i) + "] out of range";
        }
        a.workgroup[i] = static_cast<uint32_t>(w);
        a.grid[i] = grid[i].get<std::string>();
    }
    // The product too: a workgroup has at most 1024 threads (compiled kernels pass IR verification's
    // check; this holds hand-edited metadata to it).
    if(uint64_t(a.workgroup[0]) * a.workgroup[1] * a.workgroup[2] > 1024)
    {
        return "artifact metadata: launch.workgroup " + std::to_string(a.workgroup[0]) + " x "
               + std::to_string(a.workgroup[1]) + " x " + std::to_string(a.workgroup[2])
               + " has more than 1024 threads";
    }
    a.dynamicLds = launch.value("dynamic_lds", "0");
    a.codeObjectDigest = j.value("code_object", json::object()).value("fnv1a64", "");
    const int64_t lds = j.value("resources", json::object()).value("lds_bytes", int64_t(0));
    if(lds < 0 || lds > (int64_t(1) << 32) - 1)
    {
        return "artifact metadata: resources.lds_bytes out of range";
    }
    a.staticLds = static_cast<uint32_t>(lds);
    a.applicability.clear();
    for(const json& e : j.value("applicability", json::array()))
    {
        a.applicability.push_back(e.get<std::string>());
    }
    const auto lets = std::make_shared<std::vector<std::pair<std::string, std::string>>>();
    for(const json& l : j.value("let", json::array()))
    {
        lets->emplace_back(l.value("name", ""), l.value("expr", ""));
    }
    a.lets = lets;
    a.letExprs = desc::parseLetTexts(lets);
    a.knobs.clear();
    json knobs = j.value("knobs", json::object());
    for(auto& [k, v] : knobs.items())
    {
        a.knobs[k] = jsonVal(v);
    }
    return {};
}

Stage prepareCompile(const CompileRequest& req,
                     const std::string& toolchain,
                     PreparedCompile& p,
                     std::string& diag)
{
    setPhase("resolve (knobs, modules, fusion request, key)");
    const desc::Descriptor& d = *req.descriptor;
    if(const auto e = desc::resolveKnobs(d, req.knobs, req.target, p.knobs); !e.empty())
    {
        diag = e;
        return Stage::UNSUPPORTED;
    }

    p.language = "jkl";
    if(req.kernelFile != nullptr)
    {
        if(const auto it = req.kernelFile->header.find("language");
           it != req.kernelFile->header.end())
        {
            p.language = it->second;
        }
    }
    if(const auto e = fusion::parseHooks(d.sourceText, p.hooks); !e.empty())
    {
        diag = e;
        return Stage::PARSE;
    }
    if(!req.fusionJson.empty())
    {
        if(const auto e = fusion::parseRequest(req.fusionJson, p.hooks, p.fusionReq); !e.empty())
        {
            diag = e;
            return Stage::UNSUPPORTED;
        }
    }
    // Modules the kernel imports (transitively): resolved and read here, before the key, so the
    // key covers every module's text and generation runs exactly that text. A compile worker gets
    // the host's snapshot (resolvedModules) instead of reading files itself.
    if(req.resolvedModules != nullptr)
    {
        p.modules = *req.resolvedModules;
    }
    else if((req.kernelFile != nullptr) && !req.generator)
    {
        if(const auto e = resolveModules(req.kernelFile->code, req.modules, p.modules); !e.empty())
        {
            diag = e;
            return Stage::PARSE;
        }
    }
    // The std pin: a kernel names the std major it is written against; another major fails
    // closed before anything runs. Checked whenever the kernel imports std.
    if(p.modules.usesStd())
    {
        const std::string& v = p.modules.stdVersion;
        const std::string major = v.substr(0, v.find('.'));
        if(!d.stdPin.empty() && d.stdPin != major)
        {
            diag = "descriptor '" + d.name + "' pins jitkc-std major " + d.stdPin + R"( ("std": ")"
                   + d.stdPin + "\"), but this compiler's std is "
                   + (v.empty() ? std::string("unversioned (no VERSION file)") : v)
                   + "; compile it with a matching std (std_dir / --std-dir) or port the kernel";
            return Stage::UNSUPPORTED;
        }
        if(d.stdPin.empty())
        {
            p.warnings.push_back("descriptor '" + d.name
                                 + R"(' imports jitkc-std but does not pin its major (add "std": ")"
                                 + (major.empty() ? std::string("1") : major)
                                 + "\"); compiled against std "
                                 + (v.empty() ? "(unversioned)" : v));
        }
    }
    // Key inputs (A5). The descriptor enters canonicalized (parsed and re-serialized: whitespace and
    // key order do not matter), as does the fusion request; knobs enter resolved (an explicit
    // default equals an omitted knob). The kernel text enters raw: it is a program, and a comment
    // or blank line moves the kernel lines that diagnostics and BIR locations name.
    std::vector<std::string> keyFields{buildId(),
                                       toolchain,
                                       json::parse(d.sourceText).dump(),
                                       req.kernelText,
                                       p.modules.keyText(),
                                       desc::knobsJson(p.knobs),
                                       req.target,
                                       req.generator ? "native-generator" : p.language,
                                       p.fusionReq.canonical};
    // Codegen options that change the code object; absent when off, so default keys do not move.
    if(kernargPreloadFor(req.target))
    {
        keyFields.emplace_back("kernarg-preload");
    }
    if(req.debugLines)
    {
        keyFields.emplace_back("debug-lines");
    }
    p.key = contentKey(keyFields);
    return Stage::OK;
}

uint64_t maxScratchPerLane(const desc::TargetInfo& t)
{
    // COMPUTE_TMPRING_SIZE.WAVESIZE (LLVM GCNSubtarget::getMaxWaveScratchSize): gfx9/gfx10 a 13-bit
    // field in units of 256 dwords, gfx11 15 bits in units of 64 dwords, gfx12 (and gfx1250) 18 bits
    // in units of 64 dwords. Per lane: divided by the wave size.
    uint64_t wave = 1024ull * ((1u << 13) - 1);
    if(t.gfxMajor >= 12)
    {
        wave = 256ull * ((1u << 18) - 1);
    }
    else if(t.gfxMajor == 11)
    {
        wave = 256ull * ((1u << 15) - 1);
    }
    return wave / static_cast<uint64_t>(t.waveSize);
}

} // namespace jitkc
