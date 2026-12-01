// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C API over the C++ core. No exception crosses this boundary.
#include "jitkc/jitkc.h"

#include "api_internal.h"
#include "core/compiler.h"
#include "core/portable_math.h"
#include "runtime/hip_runtime.h"
#include "worker/client.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>

using json = nlohmann::json;

struct jitkc_diag
{
    std::string msg;
    jitkc_failure failure = JITKC_FAILURE_NONE;
    bool cached = false;
};
struct jitkc_context
{
    std::string stdDir; // empty = shipped default
    std::vector<std::string> modulePaths;
    std::shared_ptr<jitkc::worker::Pool>
        pool; // compile isolation (worker/client.h), shared by identical configs
    std::mutex statsMutex;
    std::string statsJson; // last jitkc_context_worker_stats_json result
};
struct jitkc_kernel
{
    jitkc::desc::Descriptor desc;
    jitkc::desc::KernelFile file;
    std::string kernelText;
    std::string schema;
    std::string baseDir; // directory of the descriptor file; empty when loaded from memory
    mutable std::string modulesJson; // last jitkc_kernel_modules_json result
    mutable std::string resolveJson; // last jitkc_kernel_resolve_json result
    mutable std::string bindJson; // last jitkc_kernel_bind_json result
};
struct jitkc_knobs
{
    const jitkc_kernel* kernel;
    jitkc::desc::KnobValues values;
};
struct jitkc_artifact
{
    jitkc::Artifact a;
    // jitkc_launch: this artifact's HIP function per device, so a launch takes no global lock (launchMutex
    // guards it; the modules live in the process-wide cache).
    mutable std::mutex launchMutex;
    mutable std::vector<std::pair<int, void*>> functions;
};
struct jitkc_args
{
    struct V
    {
        enum
        {
            Ptr,
            Int,
            Float
        } kind;
        const void* p;
        int64_t i;
        double f;
    };
    std::map<std::string, V> values;
};

namespace
{

jitkc_status fail(jitkc_diag** diag, jitkc_status s, const std::string& msg)
{
    if(diag)
        *diag = new jitkc_diag{msg};
    return s;
}

jitkc_status stageStatus(jitkc::Stage s)
{
    switch(s)
    {
    case jitkc::Stage::Ok:
        return JITKC_OK;
    case jitkc::Stage::Unsupported:
        return JITKC_ERROR_UNSUPPORTED;
    case jitkc::Stage::Generate:
        return JITKC_ERROR_GENERATE;
    case jitkc::Stage::Compile:
        return JITKC_ERROR_COMPILE;
    case jitkc::Stage::Io:
        return JITKC_ERROR_IO;
    case jitkc::Stage::Parse:
        return JITKC_ERROR_PARSE;
    case jitkc::Stage::Worker:
        return JITKC_ERROR_WORKER;
    case jitkc::Stage::Internal:
        return JITKC_ERROR_INTERNAL;
    }
    return JITKC_ERROR_INTERNAL;
}

std::string schemaJson(const jitkc::desc::Descriptor& d)
{
    json j;
    j["name"] = d.name;
    json params = json::array();
    for(const auto& p : d.params)
    {
        json f = json::array();
        for(const auto& e : p.facts)
            f.push_back(e.text());
        json pj = {{"name", p.name}, {"type", p.typeTemplate}, {"facts", f}, {"doc", p.doc}};
        if(p.hostOnly)
            pj["host_only"] = true;
        if(p.tensor)
        {
            json dims = json::array(), strides = json::array();
            for(const auto& e : p.tensor->dims)
                dims.push_back(e.text());
            for(const auto& e : p.tensor->strides)
                strides.push_back(e.text());
            pj["tensor"] = {{"dims", dims}};
            if(!strides.empty())
                pj["tensor"]["strides"] = strides;
        }
        if(p.isStruct())
        {
            json fields = json::array();
            for(const auto& fd : p.fields)
                fields.push_back({{"name", fd.name}, {"type", fd.typeTemplate}, {"doc", fd.doc}});
            pj["fields"] = fields;
        }
        params.push_back(pj);
    }
    j["params"] = params;
    json knobs = json::array();
    for(const auto& k : d.knobs)
    {
        json kj;
        kj["name"] = k.name;
        kj["type"] = k.kind == jitkc::desc::Knob::Kind::Int    ? "int"
                     : k.kind == jitkc::desc::Knob::Kind::Enum ? "enum"
                                                               : "bool";
        kj["role"] = k.role == jitkc::desc::Knob::Role::Tuning     ? "tuning"
                     : k.role == jitkc::desc::Knob::Role::Semantic ? "semantic"
                                                                   : "bucket";
        json vals = json::array();
        for(const auto& v : k.enumerate())
        {
            if(auto* i = std::get_if<int64_t>(&v))
                vals.push_back(*i);
            else if(auto* b = std::get_if<bool>(&v))
                vals.push_back(*b);
            else
                vals.push_back(std::get<std::string>(v));
        }
        kj["values"] = vals;
        if(k.def)
            kj["default"] = json::parse(jitkc::desc::knobsJson({{"d", *k.def}}))["d"];
        knobs.push_back(kj);
    }
    j["knobs"] = knobs;
    json c = json::array();
    for(const auto& e : d.constraints)
        c.push_back(e.text());
    j["constraints"] = c;
    json a = json::array();
    for(const auto& e : d.applicability)
        a.push_back(e.text());
    j["applicability"] = a;
    json lets = json::array();
    for(const auto& l : d.lets)
        lets.push_back({{"name", l.name}, {"expr", l.expr.text()}});
    j["let"] = lets;
    if(d.op)
    {
        json bind = json::object();
        for(const auto& [n, e] : d.op->bind)
            bind[n] = e.text();
        json req = json::array();
        for(const auto& e : d.op->require)
            req.push_back(e.text());
        j["op"] = {{"name", d.op->name}, {"bind", bind}, {"require", req}};
    }
    return j.dump(2);
}

// Environment for runtime expressions: params (ints only), knobs, target facts.
jitkc::desc::Expr::Env argEnv(const jitkc::Artifact& a, const jitkc_args* args)
{
    return jitkc::desc::withLetTexts(
        [&a, args](const std::string& n) -> std::optional<jitkc::desc::Val> {
            if(args)
                if(auto it = args->values.find(n);
                   it != args->values.end() && it->second.kind == jitkc_args::V::Int)
                    return jitkc::desc::Val(it->second.i);
            if(auto it = a.knobs.find(n); it != a.knobs.end())
                return it->second;
            if(n.rfind("target.", 0) == 0)
                return jitkc::desc::targetFact(a.target, n.substr(7));
            return std::nullopt;
        },
        a.lets);
}

// The kernel-side environment for a knob assignment and runtime values: integer args, knobs,
// target facts, then the descriptor's lets.
jitkc::desc::Expr::Env kernelEnv(const jitkc::desc::Descriptor& d,
                                 const jitkc::desc::KnobValues& knobs,
                                 const std::string& target,
                                 const jitkc_args* args)
{
    return d.withLets(
        [&knobs, target, args](const std::string& n) -> std::optional<jitkc::desc::Val> {
            if(args)
                if(auto it = args->values.find(n);
                   it != args->values.end() && it->second.kind == jitkc_args::V::Int)
                    return jitkc::desc::Val(it->second.i);
            if(auto it = knobs.find(n); it != knobs.end())
                return it->second;
            if(n.rfind("target.", 0) == 0)
                return jitkc::desc::targetFact(target, n.substr(7));
            return std::nullopt;
        });
}

json valJson(const jitkc::desc::Val& v)
{
    if(auto* i = std::get_if<int64_t>(&v))
        return *i;
    if(auto* b = std::get_if<bool>(&v))
        return *b;
    return std::get<std::string>(v);
}

// Evaluates e; a failure that comes from a name absent from env gives null (the caller did not
// supply that value), any other failure (division by zero, a type mismatch) an error.
std::optional<json> evalOrNull(const jitkc::desc::Expr& e,
                               const jitkc::desc::Expr::Env& env,
                               const std::string& what,
                               std::string& err)
{
    std::string why;
    auto v = e.eval(env, why);
    if(v)
        return valJson(*v);
    for(const std::string& n : e.names())
        if(!env(n))
            return json(nullptr);
    err = what + " '" + e.text() + "': " + why;
    return std::nullopt;
}

std::optional<int64_t>
    evalInt(const std::string& text, const jitkc::desc::Expr::Env& env, std::string& err)
{
    auto e = jitkc::desc::Expr::parse(text, err);
    if(!e)
        return std::nullopt;
    auto v = e->eval(env, err);
    if(!v)
        return std::nullopt;
    if(auto* i = std::get_if<int64_t>(&*v))
        return *i;
    err = "'" + text + "' is not an integer";
    return std::nullopt;
}

std::string checkBool(const std::string& text, const jitkc::desc::Expr::Env& env, const char* what)
{
    std::string err;
    auto e = jitkc::desc::Expr::parse(text, err);
    if(!e)
        return std::string(what) + " '" + text + "': " + err;
    auto v = e->eval(env, err);
    if(!v)
        return std::string(what) + " '" + text + "': " + err;
    if(!std::holds_alternative<bool>(*v))
        return std::string(what) + " '" + text + "' is not boolean";
    if(!std::get<bool>(*v))
        return std::string(what) + " does not hold: " + text;
    return {};
}

// Reads a descriptor or kernel file: regular files only (not /dev/zero, a FIFO or a directory)
// and at most 16 MiB, so a bad path cannot hang the caller or exhaust its memory.
std::string readFile(const std::string& path, bool& ok)
{
    constexpr std::uintmax_t kMaxFile = 16u << 20;
    std::error_code ec;
    ok = std::filesystem::is_regular_file(path, ec)
         && std::filesystem::file_size(path, ec) <= kMaxFile && !ec;
    if(!ok)
        return {};
    std::ifstream f(path, std::ios::binary);
    ok = static_cast<bool>(f);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

jitkc_status loadKernel(const std::string& descJson,
                        const std::string& kernelText,
                        jitkc_kernel** out,
                        jitkc_diag** diag)
{
    auto k = std::make_unique<jitkc_kernel>();
    if(auto e = jitkc::desc::parseDescriptor(descJson, k->desc); !e.empty())
        return fail(diag, JITKC_ERROR_PARSE, e);
    if(auto e = jitkc::desc::parseKernelFile(kernelText, k->file); !e.empty())
        return fail(diag, JITKC_ERROR_PARSE, k->desc.kernelFile + ": " + e);
    if(auto it = k->file.header.find("kernel");
       it != k->file.header.end() && it->second != k->desc.name)
        return fail(diag,
                    JITKC_ERROR_PARSE,
                    k->desc.kernelFile + ": 'kernel: " + it->second
                        + "' does not match descriptor name '" + k->desc.name + "'");
    k->kernelText = kernelText;
    k->schema = schemaJson(k->desc);
    *out = k.release();
    return JITKC_OK;
}

} // namespace

extern "C" {

int jitkc_api_version(void)
{
    return JITKC_API_VERSION;
}
const char* jitkc_build_id(void)
{
    return jitkc::buildId();
}

const char* jitkc_target_facts_json(const char* target)
{
    if(!target)
        return nullptr;
    const jitkc::desc::TargetInfo* t = jitkc::desc::findTarget(target);
    if(!t)
        return nullptr;
    // One immutable string per table row, built on first use.
    static std::mutex mu;
    static std::map<std::string, std::string> cache;
    std::lock_guard<std::mutex> lock(mu);
    std::string& s = cache[t->name];
    if(s.empty())
        s = json{{"name", t->name},
                 {"wave_size", t->waveSize},
                 {"lds_bytes", t->ldsBytes},
                 {"has_wmma", t->hasWmma},
                 {"has_mfma", t->hasMfma},
                 {"is_rdna", t->isRdna},
                 {"is_cdna", t->isCdna},
                 {"gfx_major", t->gfxMajor},
                 {"buffer_rsrc_word3", t->bufferRsrcWord3},
                 {"wmma_layout", t->wmmaLayout},
                 {"min_llvm", t->minLlvm}}
                .dump();
    return s.c_str();
}

const char* jitkc_status_string(jitkc_status s)
{
    switch(s)
    {
    case JITKC_OK:
        return "ok";
    case JITKC_ERROR_INVALID_ARGUMENT:
        return "invalid argument";
    case JITKC_ERROR_PARSE:
        return "parse error";
    case JITKC_ERROR_UNSUPPORTED:
        return "unsupported";
    case JITKC_ERROR_GENERATE:
        return "kernel generation failed";
    case JITKC_ERROR_COMPILE:
        return "compile failed";
    case JITKC_ERROR_IO:
        return "i/o error";
    case JITKC_ERROR_INTERNAL:
        return "internal error";
    case JITKC_ERROR_WORKER:
        return "compile worker failed";
    case JITKC_ERROR_RUNTIME:
        return "GPU runtime error";
    }
    return "unknown";
}

const char* jitkc_diag_message(const jitkc_diag* d)
{
    return d ? d->msg.c_str() : "";
}
void jitkc_diag_destroy(jitkc_diag* d)
{
    delete d;
}
jitkc_failure jitkc_diag_failure(const jitkc_diag* d)
{
    return d ? d->failure : JITKC_FAILURE_NONE;
}
int jitkc_diag_cached(const jitkc_diag* d)
{
    return d && d->cached ? 1 : 0;
}
const char* jitkc_failure_string(jitkc_failure f)
{
    return jitkc::worker::failureName(static_cast<jitkc::worker::Failure>(f));
}

void jitkc_set_log_callback(jitkc_log_fn fn, void* user)
{
    jitkc::worker::setLogCallback(fn, user);
}
void jitkc_negative_cache_clear(void)
{
    jitkc::worker::negativeCacheClear();
}
void jitkc_artifact_cache_clear(void)
{
    jitkc::worker::artifactCacheClear();
}

jitkc_status jitkc_context_create(const jitkc_context_options* opts, jitkc_context** out)
{
    return jitkc::api::contextCreate(opts, nullptr, out);
}

} // extern "C"

namespace jitkc::api
{

const Artifact& artifactOf(const jitkc_artifact* a)
{
    return a->a;
}
jitkc_artifact* wrapArtifact(Artifact a)
{
    return new jitkc_artifact{std::move(a)};
}

jitkc_status contextCreate(const jitkc_context_options* opts,
                           std::shared_ptr<const worker::LocalCompiler> local,
                           jitkc_context** out)
{
    if(!out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        auto c = std::make_unique<jitkc_context>();
        auto has = [&](size_t offset, size_t size) {
            return opts && opts->struct_size >= offset + size;
        };
        if(has(offsetof(jitkc_context_options, std_dir), sizeof(const char*)) && opts->std_dir)
            c->stdDir = opts->std_dir;
        if(has(offsetof(jitkc_context_options, module_path_count), sizeof(size_t))
           && opts->module_paths)
            for(size_t i = 0; i < opts->module_path_count; ++i)
                if(opts->module_paths[i])
                    c->modulePaths.push_back(opts->module_paths[i]);
        jitkc::worker::Config wc;
        wc.local = std::move(local);
        if(has(offsetof(jitkc_context_options, worker_pool_size), sizeof(uint32_t))
           && opts->worker_pool_size)
            wc.poolSize = opts->worker_pool_size;
        if(has(offsetof(jitkc_context_options, worker_deadline_ms), sizeof(uint32_t))
           && opts->worker_deadline_ms)
            wc.deadlineMs = opts->worker_deadline_ms;
        if(has(offsetof(jitkc_context_options, worker_memory_cap_bytes), sizeof(uint64_t))
           && opts->worker_memory_cap_bytes)
            wc.memoryCapBytes = opts->worker_memory_cap_bytes;
        if(has(offsetof(jitkc_context_options, worker_path), sizeof(const char*))
           && opts->worker_path)
            wc.workerPath = opts->worker_path;
        c->pool = jitkc::worker::sharedPool(jitkc::worker::withEnvironment(wc));
        *out = c.release();
        return JITKC_OK;
    }
    catch(const std::exception&)
    {
        return JITKC_ERROR_INTERNAL;
    }
}

} // namespace jitkc::api

extern "C" {

void jitkc_context_destroy(jitkc_context* ctx)
{
    delete ctx;
}

const char* jitkc_context_worker_stats_json(jitkc_context* ctx)
{
    if(!ctx)
        return "";
    try
    {
        jitkc::worker::Stats s = ctx->pool->stats();
        json j = {{"local", ctx->pool->config().local != nullptr},
                  {"spawns", s.spawns},
                  {"spawn_failures", s.spawnFailures},
                  {"requests", s.requests},
                  {"failures", s.failures},
                  {"negative_hits", s.negativeHits},
                  {"cache_hits", s.cacheHits},
                  {"round_trip_us", s.roundTripMicros},
                  {"worker_us", s.workerMicros},
                  {"last_startup_us", s.lastStartupMicros},
                  {"retired", s.retired},
                  {"pids", ctx->pool->workerPids()}};
        std::lock_guard<std::mutex> l(ctx->statsMutex);
        ctx->statsJson = j.dump();
        return ctx->statsJson.c_str();
    }
    catch(const std::exception&)
    {
        return "";
    }
}

jitkc_status jitkc_kernel_load_file(jitkc_context* ctx,
                                    const char* descriptor_path,
                                    jitkc_kernel** out,
                                    jitkc_diag** diag)
{
    if(!ctx || !descriptor_path || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        bool ok = false;
        std::string dj = readFile(descriptor_path, ok);
        if(!ok)
            return fail(diag,
                        JITKC_ERROR_IO,
                        std::string("cannot read ") + descriptor_path
                            + " (missing, not a regular file, or over 16 MiB)");
        jitkc::desc::Descriptor probe;
        if(auto e = jitkc::desc::parseDescriptor(dj, probe); !e.empty())
            return fail(diag, JITKC_ERROR_PARSE, std::string(descriptor_path) + ": " + e);
        // The kernel file sits next to its descriptor: a relative path that stays below it.
        std::filesystem::path rel(probe.kernelFile);
        if(probe.kernelFile.empty() || rel.is_absolute() || rel.has_root_name()
           || std::any_of(
               rel.begin(), rel.end(), [](const std::filesystem::path& c) { return c == ".."; }))
            return fail(diag,
                        JITKC_ERROR_PARSE,
                        std::string(descriptor_path) + ": \"kernel\": '" + probe.kernelFile
                            + "' must be a relative path inside the descriptor's directory");
        auto kpath = std::filesystem::path(descriptor_path).parent_path() / rel;
        std::string kt = readFile(kpath.string(), ok);
        if(!ok)
            return fail(diag,
                        JITKC_ERROR_IO,
                        "cannot read kernel file " + kpath.string()
                            + " (missing, not a regular file, or over 16 MiB)");
        jitkc_status st = loadKernel(dj, kt, out, diag);
        if(st == JITKC_OK)
        {
            std::error_code ec;
            std::filesystem::path parent = std::filesystem::path(descriptor_path).parent_path();
            if(parent.empty())
                parent = ".";
            auto dir = std::filesystem::absolute(parent, ec);
            (*out)->baseDir = ec ? parent.string() : dir.string();
        }
        return st;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_kernel_load(jitkc_context* ctx,
                               const char* descriptor_json,
                               const char* kernel_text,
                               jitkc_kernel** out,
                               jitkc_diag** diag)
{
    if(!ctx || !descriptor_json || !kernel_text || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        return loadKernel(descriptor_json, kernel_text, out, diag);
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

void jitkc_kernel_destroy(jitkc_kernel* k)
{
    delete k;
}
const char* jitkc_kernel_name(const jitkc_kernel* k)
{
    return k ? k->desc.name.c_str() : "";
}
// Module search for kernel `k` in context `ctx`: the context's std directory; the descriptor's
// module_paths (relative to the descriptor), then the context's roots; and the module bundle
// beside the descriptor (jitkc_modules/), searched last. Returns a diagnostic or empty.
static std::string
    moduleSearch(const jitkc_context* ctx, const jitkc_kernel* k, jitkc::ModuleSearch& out)
{
    out = jitkc::ModuleSearch{};
    out.stdDir = ctx->stdDir;
    for(const std::string& p : k->desc.modulePaths)
    {
        std::filesystem::path mp(p);
        if(mp.is_relative())
        {
            if(k->baseDir.empty())
                return "descriptor module_paths entry '" + p
                       + "' is relative, but the kernel was loaded from memory: load it with "
                         "jitkc_kernel_load_file "
                         "or pass the directory as a context module path";
            mp = std::filesystem::path(k->baseDir) / mp;
        }
        out.roots.push_back(mp.lexically_normal().string());
    }
    for(const std::string& p : ctx->modulePaths)
        out.roots.push_back(p);
    if(!k->baseDir.empty())
        out.bundleDir = (std::filesystem::path(k->baseDir) / jitkc::kModuleBundleDir)
                            .lexically_normal()
                            .string();
    return {};
}

const char* jitkc_kernel_schema_json(const jitkc_kernel* k)
{
    return k ? k->schema.c_str() : "";
}

jitkc_status jitkc_kernel_modules_json(jitkc_context* ctx,
                                       const jitkc_kernel* k,
                                       const char** out,
                                       jitkc_diag** diag)
{
    if(!ctx || !k || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        jitkc::ModuleSearch search;
        if(std::string e = moduleSearch(ctx, k, search); !e.empty())
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
        jitkc::ModuleSet set;
        if(std::string e = jitkc::resolveModules(k->file.code, search, set); !e.empty())
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
        json mods = json::array(), missing = json::array();
        for(const auto& [name, m] : set.found)
            mods.push_back({{"name", name},
                            {"path", m.path},
                            {"bundle_path", m.chunk},
                            {"digest", jitkc::moduleDigest(m.text)}});
        for(const auto& [name, where] : set.missing)
            missing.push_back({{"name", name}, {"searched", where}});
        k->modulesJson = json{{"modules", mods},
                              {"missing", missing},
                              {"std_version", set.usesStd() ? json(set.stdVersion) : json(nullptr)}}
                             .dump();
        *out = k->modulesJson.c_str();
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_knobs_create(const jitkc_kernel* k, jitkc_knobs** out)
{
    if(!k || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    *out = new jitkc_knobs{k, {}};
    return JITKC_OK;
}
void jitkc_knobs_destroy(jitkc_knobs* kn)
{
    delete kn;
}

static jitkc_status
    setKnob(jitkc_knobs* kn, const char* name, jitkc::desc::Val v, jitkc_diag** diag)
{
    if(!kn || !name)
        return JITKC_ERROR_INVALID_ARGUMENT;
    const jitkc::desc::Knob* k = kn->kernel->desc.knob(name);
    if(!k)
        return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, std::string("unknown knob '") + name + "'");
    if(auto e = k->checkValue(v); !e.empty())
        return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
    kn->values[name] = v;
    return JITKC_OK;
}

jitkc_status jitkc_knobs_set_int(jitkc_knobs* kn, const char* name, int64_t v, jitkc_diag** diag)
{
    return setKnob(kn, name, jitkc::desc::Val(v), diag);
}
jitkc_status jitkc_knobs_set_bool(jitkc_knobs* kn, const char* name, int v, jitkc_diag** diag)
{
    return setKnob(kn, name, jitkc::desc::Val(v != 0), diag);
}
jitkc_status
    jitkc_knobs_set_enum(jitkc_knobs* kn, const char* name, const char* v, jitkc_diag** diag)
{
    return setKnob(kn, name, jitkc::desc::Val(std::string(v ? v : "")), diag);
}
jitkc_status jitkc_knobs_set_json(jitkc_knobs* kn, const char* text, jitkc_diag** diag)
{
    if(!kn || !text)
        return JITKC_ERROR_INVALID_ARGUMENT;
    json j;
    try
    {
        j = json::parse(text);
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_PARSE, std::string("knobs JSON: ") + e.what());
    }
    if(!j.is_object())
        return fail(diag, JITKC_ERROR_PARSE, "knobs JSON must be an object");
    for(auto& [name, v] : j.items())
    {
        jitkc::desc::Val val;
        if(v.is_boolean())
            val = v.get<bool>();
        else if(v.is_number_integer())
            val = v.get<int64_t>();
        else if(v.is_string())
            val = v.get<std::string>();
        else
            return fail(diag,
                        JITKC_ERROR_INVALID_ARGUMENT,
                        "knob '" + name + "' must be int, bool or string");
        if(jitkc_status s = setKnob(kn, name.c_str(), val, diag); s != JITKC_OK)
            return s;
    }
    return JITKC_OK;
}

jitkc_status
    jitkc_check(const jitkc_kernel* k, const jitkc_knobs* kn, const char* target, jitkc_diag** diag)
{
    if(!k || !target)
        return JITKC_ERROR_INVALID_ARGUMENT;
    jitkc::desc::KnobValues resolved;
    if(auto e = jitkc::desc::resolveKnobs(
           k->desc, kn ? kn->values : jitkc::desc::KnobValues{}, target, resolved);
       !e.empty())
        return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
    return JITKC_OK;
}

// The compile request jitkc_compile (and jitkc_compile_key) builds. Returns a diagnostic or empty.
static std::string compileRequest(const jitkc_context* ctx,
                                  const jitkc_kernel* k,
                                  const jitkc_knobs* kn,
                                  const char* target,
                                  const jitkc_compile_options* opts,
                                  jitkc::CompileRequest& req)
{
    req.descriptor = &k->desc;
    req.kernelFile = &k->file;
    req.kernelText = k->kernelText;
    if(kn)
        req.knobs = kn->values;
    req.target = target;
    if(std::string e = moduleSearch(ctx, k, req.modules); !e.empty())
        return e;
    uint32_t emit
        = (opts && opts->struct_size >= offsetof(jitkc_compile_options, emit) + sizeof(uint32_t))
              ? opts->emit
              : 0;
    if(opts
       && opts->struct_size >= offsetof(jitkc_compile_options, fusion_json) + sizeof(const char*)
       && opts->fusion_json)
        req.fusionJson = opts->fusion_json;
    req.emitBir = emit & JITKC_EMIT_BIR;
    req.emitLlvm = emit & JITKC_EMIT_LLVM;
    req.emitIsa = emit & JITKC_EMIT_ISA;
    return {};
}

jitkc_status jitkc_compile_key(jitkc_context* ctx,
                               const jitkc_kernel* k,
                               const jitkc_knobs* kn,
                               const char* target,
                               const jitkc_compile_options* opts,
                               char* key,
                               size_t cap,
                               jitkc_diag** diag)
{
    if(!ctx || !k || !target || !key || cap < JITKC_KEY_BYTES)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        jitkc::CompileRequest req;
        if(std::string e = compileRequest(ctx, k, kn, target, opts, req); !e.empty())
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
        std::string kv;
        jitkc::worker::Outcome o = ctx->pool->key(req, kv);
        if(o.stage != jitkc::Stage::Ok)
        {
            if(diag)
                *diag = new jitkc_diag{o.diag, static_cast<jitkc_failure>(o.failure), false};
            return stageStatus(o.stage);
        }
        if(kv.size() + 1 > cap)
            return fail(diag, JITKC_ERROR_INTERNAL, "content key longer than JITKC_KEY_BYTES");
        std::memcpy(key, kv.c_str(), kv.size() + 1);
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

} // extern "C"

jitkc_status jitkc::api::frontEnd(jitkc_context* ctx,
                                  const jitkc_kernel* k,
                                  const jitkc_knobs* kn,
                                  const char* target,
                                  std::string& bir,
                                  jitkc_diag** diag)
{
    if(!ctx || !k || !target)
        return JITKC_ERROR_INVALID_ARGUMENT;
    if(!ctx->pool->config().local)
        return fail(diag,
                    JITKC_ERROR_INVALID_ARGUMENT,
                    "front-end-only compiles need a context with a LocalCompiler");
    try
    {
        jitkc::CompileRequest req;
        if(std::string e = compileRequest(ctx, k, kn, target, nullptr, req); !e.empty())
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
        req.birOnly = true;
        jitkc::Artifact art;
        jitkc::worker::Outcome o = ctx->pool->compile(req, art);
        if(o.stage != jitkc::Stage::Ok)
        {
            if(diag)
                *diag = new jitkc_diag{
                    o.diag, static_cast<jitkc_failure>(o.failure), o.fromNegativeCache};
            return stageStatus(o.stage);
        }
        bir = std::move(art.bir);
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

extern "C" {

jitkc_status jitkc_compile(jitkc_context* ctx,
                           const jitkc_kernel* k,
                           const jitkc_knobs* kn,
                           const char* target,
                           const jitkc_compile_options* opts,
                           jitkc_artifact** out,
                           jitkc_diag** diag)
{
    if(!ctx || !k || !target || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        jitkc::CompileRequest req;
        if(std::string e = compileRequest(ctx, k, kn, target, opts, req); !e.empty())
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
        auto a = std::make_unique<jitkc_artifact>();
        jitkc::worker::Outcome o = ctx->pool->compile(req, a->a);
        if(o.stage != jitkc::Stage::Ok)
        {
            if(diag)
                *diag = new jitkc_diag{
                    o.diag, static_cast<jitkc_failure>(o.failure), o.fromNegativeCache};
            return stageStatus(o.stage);
        }
        // Compile warnings (resource report: spills, jitkc.var storage above the register file) are in
        // the metadata; each goes to the log callback once per jitkc_compile that returns them.
        if(a->a.metadataJson.find("\"warnings\"") != std::string::npos)
        {
            auto md = nlohmann::json::parse(a->a.metadataJson, nullptr, false);
            if(md.is_object() && md.contains("warnings") && md["warnings"].is_array())
                for(const auto& w : md["warnings"])
                    if(w.is_string())
                        jitkc::worker::log(jitkc::worker::LogWarn,
                                           "kernel " + k->desc.name + " on " + req.target + ": "
                                               + w.get<std::string>());
        }
        *out = a.release();
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

void jitkc_artifact_destroy(jitkc_artifact* a)
{
    delete a;
}

jitkc_status jitkc_artifact_code_object(const jitkc_artifact* a, const void** bytes, size_t* size)
{
    if(!a || !bytes || !size)
        return JITKC_ERROR_INVALID_ARGUMENT;
    *bytes = a->a.codeObject.data();
    *size = a->a.codeObject.size();
    return JITKC_OK;
}
const char* jitkc_artifact_symbol(const jitkc_artifact* a)
{
    return a ? a->a.symbol.c_str() : "";
}
const char* jitkc_artifact_metadata_json(const jitkc_artifact* a)
{
    return a ? a->a.metadataJson.c_str() : "";
}
const char* jitkc_artifact_key(const jitkc_artifact* a)
{
    return a ? a->a.key.c_str() : "";
}
const char* jitkc_artifact_text(const jitkc_artifact* a, const char* what)
{
    if(!a || !what)
        return nullptr;
    const std::string* s = !std::strcmp(what, "bir")    ? &a->a.bir
                           : !std::strcmp(what, "llvm") ? &a->a.llvm
                           : !std::strcmp(what, "isa")  ? &a->a.isa
                                                        : nullptr;
    return (s && !s->empty()) ? s->c_str() : nullptr;
}

jitkc_status jitkc_artifact_load(const void* code_object,
                                 size_t size,
                                 const char* metadata_json,
                                 jitkc_artifact** out,
                                 jitkc_diag** diag)
{
    if(!code_object || !metadata_json || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        auto a = std::make_unique<jitkc_artifact>();
        if(auto e = jitkc::artifactFromMetadata(metadata_json, a->a); !e.empty())
            return fail(diag, JITKC_ERROR_PARSE, e);
        const auto* p = static_cast<const uint8_t*>(code_object);
        a->a.codeObject.assign(p, p + size);
        *out = a.release();
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_args_create(jitkc_args** out)
{
    if(!out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    *out = new jitkc_args{};
    return JITKC_OK;
}
void jitkc_args_destroy(jitkc_args* a)
{
    delete a;
}
jitkc_status jitkc_args_set_ptr(jitkc_args* a, const char* name, const void* p)
{
    if(!a || !name)
        return JITKC_ERROR_INVALID_ARGUMENT;
    a->values[name] = {jitkc_args::V::Ptr, p, 0, 0.0};
    return JITKC_OK;
}
jitkc_status jitkc_args_set_int(jitkc_args* a, const char* name, int64_t v)
{
    if(!a || !name)
        return JITKC_ERROR_INVALID_ARGUMENT;
    a->values[name] = {jitkc_args::V::Int, nullptr, v, 0.0};
    return JITKC_OK;
}
jitkc_status jitkc_args_set_float(jitkc_args* a, const char* name, double v)
{
    if(!a || !name)
        return JITKC_ERROR_INVALID_ARGUMENT;
    a->values[name] = {jitkc_args::V::Float, nullptr, 0, v};
    return JITKC_OK;
}

jitkc_status
    jitkc_artifact_check_args(const jitkc_artifact* art, const jitkc_args* args, jitkc_diag** diag)
{
    if(!art || !args)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        auto env = argEnv(art->a, args);
        for(const jitkc::ArgInfo& p : art->a.args)
        {
            for(const jitkc::ArgField& f : p.fields)
                if(!args->values.count(f.name))
                    return fail(diag,
                                JITKC_ERROR_INVALID_ARGUMENT,
                                "missing value for field '" + f.name + "' of param '" + p.name
                                    + "'");
            if(p.fields.empty() && !args->values.count(p.name))
                return fail(
                    diag, JITKC_ERROR_INVALID_ARGUMENT, "missing value for param '" + p.name + "'");
            for(const std::string& f : p.facts)
                if(auto e = checkBool(f, env, ("param '" + p.name + "' fact").c_str()); !e.empty())
                    return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        }
        for(const std::string& a : art->a.applicability)
            if(auto e = checkBool(a, env, "applicability"); !e.empty())
                return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_kernel_check_args(const jitkc_kernel* k,
                                     const jitkc_knobs* kn,
                                     const char* target,
                                     const jitkc_args* args,
                                     jitkc_diag** diag)
{
    if(!k || !target || !args)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        jitkc::desc::KnobValues resolved;
        if(auto e = jitkc::desc::resolveKnobs(
               k->desc, kn ? kn->values : jitkc::desc::KnobValues{}, target, resolved);
           !e.empty())
            return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        jitkc::desc::Expr::Env env = kernelEnv(k->desc, resolved, target, args);
        auto evaluable = [&](const jitkc::desc::Expr& e) {
            for(const std::string& n : e.names())
                if(!env(n))
                    return false;
            return true;
        };
        auto check = [&](const jitkc::desc::Expr& e, const std::string& what) -> std::string {
            if(!evaluable(e))
                return {};
            return checkBool(e.text(), env, what.c_str());
        };
        for(const auto& p : k->desc.params)
            for(const auto& f : p.facts)
                if(auto e = check(f, "param '" + p.name + "' fact"); !e.empty())
                    return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        for(const auto& a : k->desc.applicability)
            if(auto e = check(a, "applicability"); !e.empty())
                return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_kernel_resolve_json(const jitkc_kernel* k,
                                       const jitkc_knobs* kn,
                                       const char* target,
                                       const jitkc_args* args,
                                       const char** out,
                                       jitkc_diag** diag)
{
    if(!k || !target || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        jitkc::desc::KnobValues resolved;
        if(auto e = jitkc::desc::resolveKnobs(
               k->desc, kn ? kn->values : jitkc::desc::KnobValues{}, target, resolved);
           !e.empty())
            return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        auto env = kernelEnv(k->desc, resolved, target, args);
        std::string err;
        json lets = json::object();
        for(const auto& l : k->desc.lets)
        {
            auto v = evalOrNull(l.expr, env, "let '" + l.name + "'", err);
            if(!v)
                return fail(diag, JITKC_ERROR_UNSUPPORTED, err);
            lets[l.name] = *v;
        }
        json tensors = json::object();
        for(const auto& p : k->desc.params)
        {
            if(!p.tensor)
                continue;
            json dims = json::array(), strides = json::array();
            for(const auto& e : p.tensor->dims)
            {
                auto v = evalOrNull(e, env, "param '" + p.name + "' tensor dim", err);
                if(!v)
                    return fail(diag, JITKC_ERROR_UNSUPPORTED, err);
                dims.push_back(*v);
            }
            if(!p.tensor->strides.empty())
            {
                for(const auto& e : p.tensor->strides)
                {
                    auto v = evalOrNull(e, env, "param '" + p.name + "' tensor stride", err);
                    if(!v)
                        return fail(diag, JITKC_ERROR_UNSUPPORTED, err);
                    strides.push_back(*v);
                }
            }
            else
            {
                // Packed row-major over the dims; unknown where a dim to its right is unknown.
                std::optional<int64_t> run = 1;
                std::vector<json> rev;
                for(size_t i = dims.size(); i-- > 0;)
                {
                    rev.push_back(run ? json(*run) : json(nullptr));
                    int64_t next = 0;
                    if(run && dims[i].is_number_integer()
                       && !jitkc::mulOverflow(*run, dims[i].get<int64_t>(), &next))
                        run = next;
                    else
                        run.reset();
                }
                for(size_t i = rev.size(); i-- > 0;)
                    strides.push_back(rev[i]);
            }
            tensors[p.name] = {{"dims", dims}, {"strides", strides}};
        }
        k->resolveJson = json{{"let", lets}, {"tensors", tensors}}.dump();
        *out = k->resolveJson.c_str();
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_kernel_bind_json(const jitkc_kernel* k,
                                    const jitkc_knobs* kn,
                                    const char* target,
                                    const char* problem_json,
                                    const char** out,
                                    jitkc_diag** diag)
{
    if(!k || !target || !problem_json || !out)
        return JITKC_ERROR_INVALID_ARGUMENT;
    if(!k->desc.op)
        return fail(diag,
                    JITKC_ERROR_INVALID_ARGUMENT,
                    "descriptor '" + k->desc.name + "' names no operation (op)");
    try
    {
        json prob;
        try
        {
            prob = json::parse(problem_json);
        }
        catch(const std::exception& e)
        {
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, std::string("problem: ") + e.what());
        }
        if(!prob.is_object())
            return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, "problem: expected a JSON object");
        if(!jitkc::desc::findTarget(target))
            return fail(
                diag, JITKC_ERROR_INVALID_ARGUMENT, jitkc::desc::unknownTargetError(target));
        jitkc::desc::KnobValues resolved;
        if(kn)
            if(auto e = jitkc::desc::resolveKnobs(k->desc, kn->values, target, resolved);
               !e.empty())
                return fail(diag, JITKC_ERROR_UNSUPPORTED, e);
        const std::string tgt = target;
        jitkc::desc::Expr::Env env = [&](const std::string& n) -> std::optional<jitkc::desc::Val> {
            if(auto it = prob.find(n); it != prob.end())
            {
                if(it->is_boolean())
                    return jitkc::desc::Val(it->get<bool>());
                if(it->is_number_integer())
                    return jitkc::desc::Val(it->get<int64_t>());
                if(it->is_string())
                    return jitkc::desc::Val(it->get<std::string>());
                return std::nullopt;
            }
            if(auto it = resolved.find(n); it != resolved.end())
                return it->second;
            if(n.rfind("target.", 0) == 0)
                return jitkc::desc::targetFact(tgt, n.substr(7));
            return std::nullopt;
        };
        auto floatRole = [&](const jitkc::desc::Expr& e) -> std::string {
            for(const std::string& n : e.names())
                if(auto it = prob.find(n); it != prob.end() && it->is_number_float())
                    return n;
            return {};
        };
        json values = json::object();
        std::string err;
        for(const auto& [name, e] : k->desc.op->bind)
        {
            const std::string& text = e.text();
            const jitkc::desc::ParamDecl* param = nullptr;
            for(const auto& p : k->desc.params)
                if(p.name == name)
                    param = &p;
            if(param && param->typeTemplate.rfind("ptr<", 0) == 0)
            {
                // a tensor role: its bare name, or an expression giving the name
                if(e.names().size() == 1 && e.names()[0] == text)
                {
                    values[name] = text;
                    continue;
                }
                auto v = evalOrNull(e, env, "op.bind '" + name + "'", err);
                if(!v)
                    return fail(diag, JITKC_ERROR_UNSUPPORTED, err);
                if(!v->is_null() && !v->is_string())
                    return fail(diag,
                                JITKC_ERROR_UNSUPPORTED,
                                "op.bind '" + name + "' = '" + text
                                    + "' is a pointer; it must give a tensor role's name");
                values[name] = *v;
                continue;
            }
            const bool bare = e.names().size() == 1 && e.names()[0] == text;
            if(bare && prob.contains(text))
            {
                values[name] = prob[text];
                continue;
            }
            if(auto f = floatRole(e); !f.empty())
                return fail(diag,
                            JITKC_ERROR_INVALID_ARGUMENT,
                            "op.bind '" + name + "' = '" + text + "' reads role '" + f
                                + "', which is not an integer; only a bare name binds a float");
            auto v = evalOrNull(e, env, "op.bind '" + name + "'", err);
            if(!v)
                return fail(diag, JITKC_ERROR_UNSUPPORTED, err);
            values[name] = *v;
        }
        // A param or field absent from bind takes the role of its own name.
        auto implicit = [&](const std::string& n, bool pointer) {
            if(values.contains(n))
                return;
            if(pointer)
                values[n] = n;
            else if(prob.contains(n))
                values[n] = prob[n];
        };
        for(const auto& p : k->desc.params)
        {
            if(p.isStruct())
            {
                for(const auto& f : p.fields)
                    implicit(f.name, false);
                continue;
            }
            implicit(p.name, p.typeTemplate.rfind("ptr<", 0) == 0);
        }
        for(const auto& r : k->desc.op->require)
        {
            if(auto f = floatRole(r); !f.empty())
                return fail(diag,
                            JITKC_ERROR_INVALID_ARGUMENT,
                            "op.require '" + r.text() + "' reads role '" + f
                                + "', which is not an integer");
            auto v = evalOrNull(r, env, "op.require", err);
            if(!v)
                return fail(diag, JITKC_ERROR_UNSUPPORTED, err);
            if(v->is_null())
                continue;
            if(!v->is_boolean())
                return fail(
                    diag, JITKC_ERROR_UNSUPPORTED, "op.require '" + r.text() + "' is not boolean");
            if(!v->get<bool>())
                return fail(diag,
                            JITKC_ERROR_UNSUPPORTED,
                            k->desc.name + " computes " + k->desc.op->name
                                + " only when: " + r.text());
        }
        k->bindJson = json{{"op", k->desc.op->name}, {"values", values}}.dump();
        *out = k->bindJson.c_str();
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status jitkc_artifact_arg_offsets(const jitkc_artifact* art,
                                        uint32_t* offsets,
                                        size_t cap,
                                        size_t* count)
{
    if(!art || !count)
        return JITKC_ERROR_INVALID_ARGUMENT;
    *count = art->a.args.size();
    if(!offsets)
        return JITKC_OK;
    if(cap < art->a.args.size())
        return JITKC_ERROR_INVALID_ARGUMENT;
    for(size_t i = 0; i < art->a.args.size(); ++i)
        offsets[i] = art->a.args[i].offset;
    return JITKC_OK;
}

static jitkc_status packKernargs(const jitkc::Artifact& a,
                                 const jitkc_args* args,
                                 void* buf,
                                 size_t cap,
                                 size_t* size,
                                 jitkc_diag** diag);

jitkc_status jitkc_artifact_pack_kernargs(const jitkc_artifact* art,
                                          const jitkc_args* args,
                                          void* buf,
                                          size_t cap,
                                          size_t* size,
                                          jitkc_diag** diag)
{
    if(!art || !args || !size)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        return packKernargs(art->a, args, buf, cap, size, diag);
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

static jitkc_status packKernargs(const jitkc::Artifact& a,
                                 const jitkc_args* args,
                                 void* buf,
                                 size_t cap,
                                 size_t* size,
                                 jitkc_diag** diag)
{
    size_t need = a.kernargSize;
    for(const jitkc::ArgInfo& p : a.args)
        need = std::max<size_t>(need, p.offset + p.size);
    *size = need;
    if(!buf)
        return JITKC_OK;
    if(cap < need)
        return fail(diag,
                    JITKC_ERROR_INVALID_ARGUMENT,
                    "kernarg buffer too small: need " + std::to_string(need));
    std::memset(buf, 0, need);
    auto* base = static_cast<uint8_t*>(buf);
    // Writes one value of type `type` named `name` at dst; empty string on success.
    auto put = [&](const std::string& name,
                   const jitkc::ir::Type& type,
                   uint32_t size,
                   uint8_t* dst) -> std::string {
        auto it = args->values.find(name);
        if(it == args->values.end())
            return "missing value for param '" + name + "'";
        const jitkc_args::V& v = it->second;
        if(type.isPointer())
        {
            if(v.kind != jitkc_args::V::Ptr)
                return "param '" + name + "' needs a pointer";
            std::memcpy(dst, &v.p, sizeof(void*));
            return {};
        }
        using jitkc::ir::Scalar;
        Scalar s = type.scalar;
        if(type.isFloatElem())
        {
            double d = v.kind == jitkc_args::V::Float ? v.f : static_cast<double>(v.i);
            if(s == Scalar::F32)
            {
                float f = static_cast<float>(d);
                std::memcpy(dst, &f, 4);
            }
            else if(s == Scalar::F64)
                std::memcpy(dst, &d, 8);
            else
            {
                // f16 / bf16 by-value params: round-to-nearest-even from f32 bits.
                float f = static_cast<float>(d);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                uint16_t h;
                if(s == Scalar::BF16)
                    h = static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                else
                    h = jitkc::floatToHalfBits(f);
                std::memcpy(dst, &h, 2);
            }
        }
        else
        {
            if(v.kind != jitkc_args::V::Int)
                return "param '" + name + "' needs an integer";
            int64_t i = v.i;
            std::memcpy(dst, &i, std::min<size_t>(size, 8));
        }
        return {};
    };
    for(const jitkc::ArgInfo& p : a.args)
    {
        if(p.fields.empty())
        {
            if(auto e = put(p.name, p.type, p.size, base + p.offset); !e.empty())
                return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
            continue;
        }
        for(const jitkc::ArgField& f : p.fields)
            if(auto e = put(f.name,
                            f.type,
                            jitkc::ir::scalarBits(f.type.scalar) / 8,
                            base + p.offset + f.offset);
               !e.empty())
                return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, e);
    }
    return JITKC_OK;
}

jitkc_status jitkc_artifact_launch_dims(const jitkc_artifact* art,
                                        const jitkc_args* args,
                                        uint32_t grid[3],
                                        uint32_t block[3],
                                        uint32_t* dynamic_lds,
                                        jitkc_diag** diag)
{
    if(!art || !grid || !block)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        auto env = argEnv(art->a, args);
        for(int i = 0; i < 3; ++i)
        {
            std::string err;
            auto g = evalInt(art->a.grid[i], env, err);
            if(!g || *g < 1)
                return fail(diag,
                            JITKC_ERROR_INVALID_ARGUMENT,
                            "grid[" + std::to_string(i) + "] '" + art->a.grid[i]
                                + "': " + (err.empty() ? "must be >= 1" : err));
            if(*g > 0xffffffffll)
                return fail(diag,
                            JITKC_ERROR_UNSUPPORTED,
                            "grid[" + std::to_string(i) + "] '" + art->a.grid[i]
                                + "' = " + std::to_string(*g)
                                + " workgroups does not fit the 32-bit grid size");
            grid[i] = static_cast<uint32_t>(*g);
            block[i] = art->a.workgroup[i];
        }
        if(dynamic_lds)
        {
            std::string err;
            auto l = evalInt(art->a.dynamicLds, env, err);
            if(!l)
                return fail(diag, JITKC_ERROR_INVALID_ARGUMENT, "dynamic_lds: " + err);
            if(*l < 0 || *l > (int64_t(1) << 32) - 1)
                return fail(diag,
                            JITKC_ERROR_INVALID_ARGUMENT,
                            "dynamic_lds '" + art->a.dynamicLds + "' = " + std::to_string(*l)
                                + " is out of range");
            *dynamic_lds = static_cast<uint32_t>(*l);
            // Static + dynamic LDS must fit the target; a launch over the limit fails in the
            // driver with an opaque error, so reject it here with the numbers.
            if(const auto* t = jitkc::desc::findTarget(art->a.target);
               t && int64_t(art->a.staticLds) + *l > t->ldsBytes)
                return fail(diag,
                            JITKC_ERROR_UNSUPPORTED,
                            "resource limit: LDS: " + std::to_string(art->a.staticLds)
                                + " bytes static + " + std::to_string(*l)
                                + " bytes dynamic exceeds the " + std::to_string(t->ldsBytes)
                                + " bytes a workgroup may use on " + art->a.target);
        }
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

} // extern "C"

// ---- launching on the caller's stream ----------------------------------------------------------------

namespace
{

// Process-wide module cache: one hipModule_t + hipFunction_t per (code object bytes, symbol, device), kept for
// the life of the process (unloading could race a launch another thread enqueued, or a captured graph).
struct ModuleCache
{
    std::mutex m;
    std::map<std::string, void*> functions; // key -> hipFunction_t
};
ModuleCache& moduleCache()
{
    static ModuleCache* c
        = new ModuleCache; // never destroyed: modules outlive static destruction order
    return *c;
}

std::string moduleKey(const jitkc::Artifact& a, int device)
{
    return jitkc::codeObjectDigest(a.codeObject) + ":" + std::to_string(a.codeObject.size()) + ":"
           + a.symbol + ":" + std::to_string(device);
}

// The artifact's function on `device` (the calling thread's current device), loading the module when this
// (code object, device) has none yet. A load during stream capture is refused with the advice to prepare.
jitkc_status functionFor(const jitkc_artifact* art,
                         const jitkc::hip::Api& hip,
                         int device,
                         void* captureStream,
                         void** fn,
                         jitkc_diag** diag)
{
    {
        std::lock_guard<std::mutex> g(art->launchMutex);
        for(const auto& [d, f] : art->functions)
            if(d == device)
            {
                *fn = f;
                return JITKC_OK;
            }
    }
    const std::string key = moduleKey(art->a, device);
    ModuleCache& cache = moduleCache();
    std::lock_guard<std::mutex> g(cache.m);
    auto it = cache.functions.find(key);
    if(it == cache.functions.end())
    {
        if(captureStream && hip.streamIsCapturing)
        {
            int status = 0;
            if(hip.streamIsCapturing(captureStream, &status) == 0 && status != 0)
                return fail(diag,
                            JITKC_ERROR_RUNTIME,
                            "jitkc_launch: the stream is capturing and " + art->a.symbol
                                + " is not loaded on device " + std::to_string(device)
                                + " (a module load is not allowed during capture): call "
                                  "jitkc_artifact_prepare(artifact, "
                                + std::to_string(device) + ") before the capture");
        }
        void* module = nullptr;
        if(int e = hip.moduleLoadData(&module, art->a.codeObject.data()); e != 0)
            return fail(diag,
                        JITKC_ERROR_RUNTIME,
                        "hipModuleLoadData on device " + std::to_string(device)
                            + " (code object for " + art->a.target
                            + "): " + jitkc::hip::describe(hip, e));
        void* f = nullptr;
        if(int e = hip.moduleGetFunction(&f, module, art->a.symbol.c_str()); e != 0)
            return fail(diag,
                        JITKC_ERROR_RUNTIME,
                        "hipModuleGetFunction(" + art->a.symbol
                            + "): " + jitkc::hip::describe(hip, e));
        it = cache.functions.emplace(key, f).first;
    }
    *fn = it->second;
    std::lock_guard<std::mutex> ga(art->launchMutex);
    art->functions.emplace_back(device, *fn);
    return JITKC_OK;
}

} // namespace

extern "C" {

jitkc_status jitkc_artifact_prepare(const jitkc_artifact* art, int device, jitkc_diag** diag)
{
    if(!art || art->a.codeObject.empty() || device < 0)
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        std::string err;
        const jitkc::hip::Api* hip = jitkc::hip::api(err);
        if(!hip)
            return fail(diag, JITKC_ERROR_RUNTIME, err);
        int cur = 0;
        if(int e = hip->getDevice(&cur); e != 0)
            return fail(
                diag, JITKC_ERROR_RUNTIME, "hipGetDevice: " + jitkc::hip::describe(*hip, e));
        if(cur != device)
            if(int e = hip->setDevice(device); e != 0)
                return fail(diag,
                            JITKC_ERROR_RUNTIME,
                            "hipSetDevice(" + std::to_string(device)
                                + "): " + jitkc::hip::describe(*hip, e));
        void* fn = nullptr;
        jitkc_status s = functionFor(art, *hip, device, nullptr, &fn, diag);
        if(cur != device)
            hip->setDevice(cur);
        return s;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

jitkc_status
    jitkc_launch(const jitkc_artifact* art, const jitkc_args* args, void* stream, jitkc_diag** diag)
{
    if(!art || art->a.codeObject.empty())
        return JITKC_ERROR_INVALID_ARGUMENT;
    try
    {
        if(jitkc_status s = jitkc_artifact_check_args(art, args, diag); s != JITKC_OK)
            return s;
        // Kernel arguments: a small buffer on the stack, a heap one past it. hipModuleLaunchKernel copies them
        // at the enqueue (and a graph capture records them by value).
        size_t size = 0;
        if(jitkc_status s = jitkc_artifact_pack_kernargs(art, args, nullptr, 0, &size, diag);
           s != JITKC_OK)
            return s;
        alignas(16) unsigned char small[1024];
        std::vector<unsigned char> big;
        unsigned char* buf = small;
        if(size > sizeof(small))
        {
            big.resize(size);
            buf = big.data();
        }
        if(jitkc_status s = jitkc_artifact_pack_kernargs(art, args, buf, size, &size, diag);
           s != JITKC_OK)
            return s;
        uint32_t grid[3], block[3], lds = 0;
        if(jitkc_status s = jitkc_artifact_launch_dims(art, args, grid, block, &lds, diag);
           s != JITKC_OK)
            return s;
        std::string err;
        const jitkc::hip::Api* hip = jitkc::hip::api(err);
        if(!hip)
            return fail(diag, JITKC_ERROR_RUNTIME, err);
        int device = 0;
        if(int e = hip->getDevice(&device); e != 0)
            return fail(
                diag, JITKC_ERROR_RUNTIME, "hipGetDevice: " + jitkc::hip::describe(*hip, e));
        void* fn = nullptr;
        if(jitkc_status s = functionFor(art, *hip, device, stream, &fn, diag); s != JITKC_OK)
            return s;
        void* extra[] = {jitkc::hip::kParamBufferPointer,
                         buf,
                         jitkc::hip::kParamBufferSize,
                         &size,
                         jitkc::hip::kParamEnd};
        if(int e = hip->moduleLaunchKernel(fn,
                                           grid[0],
                                           grid[1],
                                           grid[2],
                                           block[0],
                                           block[1],
                                           block[2],
                                           lds,
                                           stream,
                                           nullptr,
                                           extra);
           e != 0)
            return fail(diag,
                        JITKC_ERROR_RUNTIME,
                        "hipModuleLaunchKernel(" + art->a.symbol + ", grid "
                            + std::to_string(grid[0]) + "x" + std::to_string(grid[1]) + "x"
                            + std::to_string(grid[2]) + ", workgroup " + std::to_string(block[0])
                            + "x" + std::to_string(block[1]) + "x" + std::to_string(block[2]) + ", "
                            + std::to_string(lds) + " B dynamic LDS) on device "
                            + std::to_string(device) + ": " + jitkc::hip::describe(*hip, e));
        return JITKC_OK;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_ERROR_INTERNAL, e.what());
    }
}

} // extern "C"
