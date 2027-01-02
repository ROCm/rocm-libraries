// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// C API over the C++ core. No exception crosses this boundary.
#include "jitkc/jitkc.h"

#include "api_internal.h"
#include "core/compiler.h"
#include "core/env.h"
#include "core/immortal.h"
#include "core/input_limits.h"
#include "core/line_endings.h"
#include "core/portable_math.h"
#include "core/secure_env.h"
#include "runtime/hip_runtime.h"
#include "worker/client.h"
#include "worker/process.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>

using json = nlohmann::json;

struct JitkcDiag
{
    std::string msg;
    jitkcFailure_t failure = JITKC_FAILURE_NONE;
    bool cached = false;
};
struct JitkcContext
{
    std::string stdDir; // empty = shipped default
    std::vector<std::string> modulePaths;
    std::shared_ptr<jitkc::worker::Pool>
        pool; // compile isolation (worker/client.h), shared by identical configs
    std::mutex statsMutex;
    std::string statsJson; // last jitkcContextWorkerStatsJson result
    std::string workerExe; // last jitkcContextJitAvailable result
};
struct JitkcKernel
{
    jitkc::desc::Descriptor desc;
    jitkc::desc::KernelFile file;
    std::string kernelText;
    std::string schema;
    std::string baseDir; // directory of the descriptor file; empty when loaded from memory

    // The strings jitkcKernel{Modules,Resolve,Bind}Json return: one per (function, calling thread), so
    // concurrent calls on one kernel never race, and a call on one thread never moves or frees the string
    // another thread is reading. A thread's string lives until its next call of the same function on this
    // kernel, or jitkcKernelDestroy. Node-based map: an insert moves no other entry.
    enum class Text
    {
        MODULES,
        RESOLVE,
        BIND
    };
    const char* keep(Text which, std::string text) const
    {
        const std::lock_guard<std::mutex> lock(_textsMutex);
        std::string& slot = _texts[{which, std::this_thread::get_id()}];
        slot = std::move(text);
        return slot.c_str();
    }

private:
    mutable std::mutex _textsMutex;
    mutable std::map<std::pair<Text, std::thread::id>, std::string> _texts;
};
struct JitkcKnobs
{
    const jitkcKernel_t* kernel;
    jitkc::desc::KnobValues values;
};
struct JitkcArtifact
{
    jitkc::Artifact a;
    // jitkcLaunch: this artifact's HIP function per device, so a launch takes no global lock (launchMutex
    // guards it; the modules live in the process-wide cache).
    mutable std::mutex launchMutex;
    mutable std::vector<std::pair<int, void*>> functions;
    // jitkcLaunch: the last args that passed the argument check, as the check reads them (each name
    // and kind, and each integer's value: pointers and floats enter no expression), with the launch
    // geometry they gave. Args equal to them skip the check and the geometry (checkedMutex).
    mutable std::mutex checkedMutex;
    mutable std::vector<std::pair<std::string, std::pair<int, int64_t>>> checkedArgs;
    mutable bool checkedValid = false;
    mutable std::array<uint32_t, 3> checkedGrid = {1, 1, 1};
    mutable std::array<uint32_t, 3> checkedBlock = {1, 1, 1};
    mutable uint32_t checkedLds = 0;
};
struct JitkcArgs
{
    struct V
    {
        enum
        {
            PTR,
            INT,
            FLOAT
        } kind;
        const void* p;
        int64_t i;
        double f;
    };
    std::map<std::string, V> values;
};

namespace
{

jitkcStatus_t fail(jitkcDiag_t** diag, jitkcStatus_t s, const std::string& msg)
{
    if(diag != nullptr)
    {
        *diag = new jitkcDiag_t{.msg = msg,
                                .failure = jitkc::isInputLimitDiagnostic(msg)
                                               ? JITKC_FAILURE_INPUT_LIMIT
                                               : JITKC_FAILURE_NONE};
    }
    return s;
}

// The failure class of a compile outcome: the worker's, or input-limit for a request over a size limit.
jitkcFailure_t failureOf(const jitkc::worker::Outcome& o)
{
    if(o.failure == jitkc::worker::Failure::NONE && jitkc::isInputLimitDiagnostic(o.diag))
    {
        return JITKC_FAILURE_INPUT_LIMIT;
    }
    return static_cast<jitkcFailure_t>(o.failure);
}

jitkcStatus_t stageStatus(jitkc::Stage s)
{
    switch(s)
    {
    case jitkc::Stage::OK:
        return JITKC_STATUS_SUCCESS;
    case jitkc::Stage::UNSUPPORTED:
        return JITKC_STATUS_UNSUPPORTED;
    case jitkc::Stage::GENERATE:
        return JITKC_STATUS_GENERATE_ERROR;
    case jitkc::Stage::COMPILE:
        return JITKC_STATUS_COMPILE_ERROR;
    case jitkc::Stage::IO:
        return JITKC_STATUS_IO_ERROR;
    case jitkc::Stage::PARSE:
        return JITKC_STATUS_PARSE_ERROR;
    case jitkc::Stage::WORKER:
        return JITKC_STATUS_WORKER_ERROR;
    case jitkc::Stage::INTERNAL:
        return JITKC_STATUS_INTERNAL_ERROR;
    }
    return JITKC_STATUS_INTERNAL_ERROR;
}

const char* knobKindName(jitkc::desc::Knob::Kind kind)
{
    switch(kind)
    {
    case jitkc::desc::Knob::Kind::INT:
        return "int";
    case jitkc::desc::Knob::Kind::ENUM:
        return "enum";
    case jitkc::desc::Knob::Kind::BOOL:
        return "bool";
    }
    return "bool";
}

const char* knobRoleName(jitkc::desc::Knob::Role role)
{
    switch(role)
    {
    case jitkc::desc::Knob::Role::TUNING:
        return "tuning";
    case jitkc::desc::Knob::Role::SEMANTIC:
        return "semantic";
    case jitkc::desc::Knob::Role::BUCKET:
        return "bucket";
    }
    return "bucket";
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
        {
            f.push_back(e.text());
        }
        json pj = {{"name", p.name}, {"type", p.typeTemplate}, {"facts", f}, {"doc", p.doc}};
        if(p.hostOnly)
        {
            pj["host_only"] = true;
        }
        if(p.tensor)
        {
            json dims = json::array();
            json strides = json::array();
            for(const auto& e : p.tensor->dims)
            {
                dims.push_back(e.text());
            }
            for(const auto& e : p.tensor->strides)
            {
                strides.push_back(e.text());
            }
            pj["tensor"] = {{"dims", dims}};
            if(!strides.empty())
            {
                pj["tensor"]["strides"] = strides;
            }
        }
        if(p.isStruct())
        {
            json fields = json::array();
            for(const auto& fd : p.fields)
            {
                fields.push_back({{"name", fd.name}, {"type", fd.typeTemplate}, {"doc", fd.doc}});
            }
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
        kj["type"] = knobKindName(k.kind);
        kj["role"] = knobRoleName(k.role);
        json vals = json::array();
        for(const auto& v : k.enumerate())
        {
            if(auto* i = std::get_if<int64_t>(&v))
            {
                vals.push_back(*i);
            }
            else if(auto* b = std::get_if<bool>(&v))
            {
                vals.push_back(*b);
            }
            else
            {
                vals.push_back(std::get<std::string>(v));
            }
        }
        kj["values"] = vals;
        if(k.def)
        {
            kj["default"] = json::parse(jitkc::desc::knobsJson({{"d", *k.def}}))["d"];
        }
        knobs.push_back(kj);
    }
    j["knobs"] = knobs;
    json c = json::array();
    for(const auto& e : d.constraints)
    {
        c.push_back(e.text());
    }
    j["constraints"] = c;
    json a = json::array();
    for(const auto& e : d.applicability)
    {
        a.push_back(e.text());
    }
    j["applicability"] = a;
    json lets = json::array();
    for(const auto& l : d.lets)
    {
        json lj = {{"name", l.name}, {"expr", l.expr.text()}};
        if(!l.kernelType.empty())
        {
            lj["kernel"] = l.kernelType;
        }
        lets.push_back(std::move(lj));
    }
    j["let"] = lets;
    if(d.op)
    {
        json bind = json::object();
        for(const auto& [n, e] : d.op->bind)
        {
            bind[n] = e.text();
        }
        json req = json::array();
        for(const auto& e : d.op->require)
        {
            req.push_back(e.text());
        }
        j["op"] = {{"name", d.op->name}, {"bind", bind}, {"require", req}};
    }
    return j.dump(2);
}

// Environment for runtime expressions: params (ints only), knobs, target facts.
jitkc::desc::Expr::Env argEnv(const jitkc::Artifact& a, const jitkcArgs_t* args)
{
    const jitkc::desc::Expr::Env base
        = [&a, args](const std::string& n) -> std::optional<jitkc::desc::Val> {
        if(args)
        {
            if(const auto it = args->values.find(n);
               it != args->values.end() && it->second.kind == jitkcArgs_t::V::INT)
            {
                return jitkc::desc::Val(it->second.i);
            }
        }
        if(const auto it = a.knobs.find(n); it != a.knobs.end())
        {
            return it->second;
        }
        if(n.starts_with("target."))
        {
            return jitkc::desc::targetFact(a.target, n.substr(7));
        }
        return std::nullopt;
    };
    return a.letExprs ? jitkc::desc::withParsedLets(base, a.letExprs)
                      : jitkc::desc::withLetTexts(base, a.lets);
}

// Args are looked up before lets and knobs, so an integer arg that is not a param but names a let
// or a knob would replace that value in every expression that reads it: a caller that binds a fixed
// set of names (a provider's problem values) would silently change a descriptor's launch geometry or
// applicability. The message refusing @p name.
std::string shadowMessage(const std::string& name)
{
    return "arg '" + name
           + "' is not a param of the kernel but names one of its lets or knobs, which it would "
             "replace in every expression: rename the let or knob, or do not pass '"
           + name + "'";
}

// True when @p args holds an integer named @p name.
bool hasIntArg(const jitkcArgs_t* args, const std::string& name)
{
    const auto it = args->values.find(name);
    return it != args->values.end() && it->second.kind == jitkcArgs_t::V::INT;
}

// Empty, or why @p args are refused for descriptor @p d (no param shares a name with a let or a
// knob: the descriptor loader refuses that).
std::string shadowingArg(const jitkcArgs_t* args, const jitkc::desc::Descriptor& d)
{
    if(args == nullptr || args->values.empty())
    {
        return {};
    }
    for(const auto& l : d.lets)
    {
        if(hasIntArg(args, l.name))
        {
            return shadowMessage(l.name);
        }
    }
    for(const auto& k : d.knobs)
    {
        if(hasIntArg(args, k.name))
        {
            return shadowMessage(k.name);
        }
    }
    return {};
}

// Empty, or why @p args are refused for artifact @p a: an arg naming one of the lets or knobs it
// carries that is not also one of its params.
std::string shadowingArg(const jitkcArgs_t* args, const jitkc::Artifact& a)
{
    if(args == nullptr || args->values.empty())
    {
        return {};
    }
    const auto isParam = [&a](const std::string& n) {
        return std::ranges::any_of(a.args, [&n](const jitkc::ArgInfo& p) {
            return p.name == n || std::ranges::any_of(p.fields, [&n](const jitkc::ArgField& f) {
                       return f.name == n;
                   });
        });
    };
    if(a.lets)
    {
        for(const auto& [n, text] : *a.lets)
        {
            if(hasIntArg(args, n) && !isParam(n))
            {
                return shadowMessage(n);
            }
        }
    }
    for(const auto& [n, v] : a.knobs)
    {
        if(hasIntArg(args, n) && !isParam(n))
        {
            return shadowMessage(n);
        }
    }
    return {};
}

// The kernel-side environment for a knob assignment and runtime values: integer args, knobs,
// target facts, then the descriptor's lets.
jitkc::desc::Expr::Env kernelEnv(const jitkc::desc::Descriptor& d,
                                 const jitkc::desc::KnobValues& knobs,
                                 const std::string& target,
                                 const jitkcArgs_t* args)
{
    return d.withLets(
        [&knobs, target, args](const std::string& n) -> std::optional<jitkc::desc::Val> {
            if(args)
            {
                if(const auto it = args->values.find(n);
                   it != args->values.end() && it->second.kind == jitkcArgs_t::V::INT)
                {
                    return jitkc::desc::Val(it->second.i);
                }
            }
            if(const auto it = knobs.find(n); it != knobs.end())
            {
                return it->second;
            }
            if(n.starts_with("target."))
            {
                return jitkc::desc::targetFact(target, n.substr(7));
            }
            return std::nullopt;
        });
}

json valJson(const jitkc::desc::Val& v)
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
    {
        return valJson(*v);
    }
    for(const std::string& n : e.names())
    {
        if(!env(n))
        {
            return json(nullptr);
        }
    }
    err = what + " '" + e.text() + "': " + why;
    return std::nullopt;
}

std::optional<int64_t>
    evalInt(const std::string& text, const jitkc::desc::Expr::Env& env, std::string& err)
{
    const auto e = jitkc::desc::parseCached(text, err);
    if(!e)
    {
        return std::nullopt;
    }
    auto v = e->eval(env, err);
    if(!v)
    {
        return std::nullopt;
    }
    if(auto* i = std::get_if<int64_t>(&*v))
    {
        return *i;
    }
    err = "'" + text + "' is not an integer";
    return std::nullopt;
}

// The value of a let marked for the kernel (ArgInfo::let): its expression over the arguments, knobs,
// target facts and other lets, which must fit the argument's integer type. "" on success.
std::string letArgValue(const jitkc::Artifact& a,
                        const jitkc::ArgInfo& p,
                        const jitkc::desc::Expr::Env& env,
                        int64_t& out)
{
    // env resolves the let by name (argEnv: the artifact's lets, parsed once, each evaluated once)
    const auto v = env(p.name);
    if(!v || !std::holds_alternative<int64_t>(*v))
    {
        std::string text;
        if(a.lets)
        {
            for(const auto& [n, t] : *a.lets)
            {
                if(n == p.name)
                {
                    text = t;
                }
            }
        }
        std::string err;
        if(text.empty())
        {
            return "kernel let '" + p.name + "' has no expression in the artifact metadata";
        }
        (void)evalInt(text, env, err); // the diagnostic of the failing expression
        return "kernel let '" + p.name + "' = '" + text
               + "': " + (err.empty() ? "not an integer" : err);
    }
    const int64_t x = std::get<int64_t>(*v);
    const unsigned bits = jitkc::ir::scalarBits(p.type.scalar);
    if(bits < 64)
    {
        const int64_t hi = (int64_t{1} << (bits - 1)) - 1;
        if(x > hi || x < -hi - 1)
        {
            return "kernel let '" + p.name + "' = " + std::to_string(x) + " does not fit its "
                   + p.type.str() + " argument";
        }
    }
    out = x;
    return {};
}

// Empty when the boolean expression e holds in env, else why not.
std::string
    checkExpr(const jitkc::desc::Expr& e, const jitkc::desc::Expr::Env& env, const char* what)
{
    std::string err;
    auto v = e.eval(env, err);
    if(!v)
    {
        return std::string(what) + " '" + e.text() + "': " + err;
    }
    if(!std::holds_alternative<bool>(*v))
    {
        return std::string(what) + " '" + e.text() + "' is not boolean";
    }
    if(!std::get<bool>(*v))
    {
        return std::string(what) + " does not hold: " + e.text();
    }
    return {};
}

std::string checkBool(const std::string& text, const jitkc::desc::Expr::Env& env, const char* what)
{
    std::string err;
    const auto e = jitkc::desc::parseCached(text, err);
    if(!e)
    {
        return std::string(what) + " '" + text + "': " + err;
    }
    return checkExpr(*e, env, what);
}

// Reads a descriptor or kernel file: regular files only (not /dev/zero, a FIFO or a directory)
// and at most `limit` bytes (its size limit, core/input_limits.h), so a bad path cannot hang the caller or
// exhaust its memory. tooLarge: the file's size when it is over the limit (0 otherwise).
std::string
    readFile(const std::filesystem::path& path, bool& ok, uint64_t limit, uint64_t& tooLarge)
{
    std::error_code ec;
    tooLarge = 0;
    ok = std::filesystem::is_regular_file(path, ec) && !ec;
    if(!ok)
    {
        return {};
    }
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if(ec)
    {
        ok = false;
        return {};
    }
    if(size > limit)
    {
        ok = false;
        tooLarge = size;
        return {};
    }
    const std::ifstream f(path, std::ios::binary);
    ok = static_cast<bool>(f);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

jitkcStatus_t loadKernel(const std::string& descJson,
                         const std::string& rawKernelText,
                         jitkcKernel_t** out,
                         jitkcDiag_t** diag)
{
    // A CRLF kernel file reads as its LF form (core/line_endings.h): the same parse, key and code.
    const std::string kernelText = jitkc::withLfLineEndings(rawKernelText);
    auto k = std::make_unique<jitkcKernel_t>();
    if(const auto e = jitkc::desc::parseDescriptor(descJson, k->desc); !e.empty())
    {
        return fail(diag, JITKC_STATUS_PARSE_ERROR, e);
    }
    if(const auto e = jitkc::desc::parseKernelFile(kernelText, k->file); !e.empty())
    {
        return fail(diag, JITKC_STATUS_PARSE_ERROR, k->desc.kernelFile + ": " + e);
    }
    if(const auto it = k->file.header.find("kernel");
       it != k->file.header.end() && it->second != k->desc.name)
    {
        return fail(diag,
                    JITKC_STATUS_PARSE_ERROR,
                    k->desc.kernelFile + ": 'kernel: " + it->second
                        + "' does not match descriptor name '" + k->desc.name + "'");
    }
    k->kernelText = kernelText;
    k->schema = schemaJson(k->desc);
    *out = k.release();
    return JITKC_STATUS_SUCCESS;
}

} // namespace

// Empty when the launch fits one dispatch, else why not: at least one workgroup and one thread along
// each axis (a zero extent would launch nothing, or fail at the launch), at most 1024 threads a
// workgroup (every AMDGPU target's limit; IR verification holds compiled kernels to it), at most
// 2^32 - 1 workgroups and, workgroups x threads, 2^32 - 1 work items along an axis (the dispatch
// packet's 32-bit grid size in work items; hipModuleLaunchKernel refuses a larger product). An
// extent that names a value absent from the environment is skipped.
template <class Evaluable>
static std::string dispatchFitError(const jitkc::desc::Launch& launch,
                                    const jitkc::desc::Expr::Env& env,
                                    const Evaluable& evaluable)
{
    constexpr int64_t MAX_ITEMS = 0xffffffffll;
    constexpr int64_t MAX_WORKGROUP_THREADS = 1024;
    std::array<std::optional<int64_t>, 3> threads;
    for(size_t i = 0; i < 3; ++i)
    {
        std::string err;
        if(evaluable(launch.workgroup[i]))
        {
            threads[i] = evalInt(launch.workgroup[i].text(), env, err);
            if(threads[i] && *threads[i] < 1)
            {
                return "launch: workgroup[" + std::to_string(i) + "] '" + launch.workgroup[i].text()
                       + "' = " + std::to_string(*threads[i])
                       + " threads; every axis needs at least 1";
            }
        }
        if(evaluable(launch.grid[i]))
        {
            const auto g = evalInt(launch.grid[i].text(), env, err);
            if(g && *g < 1)
            {
                return "launch: grid[" + std::to_string(i) + "] '" + launch.grid[i].text()
                       + "' = " + std::to_string(*g)
                       + " workgroups; every axis needs at least 1 (an empty problem launches "
                         "nothing)";
            }
        }
    }
    if(threads[0] && threads[1] && threads[2])
    {
        const int64_t x = *threads[0];
        const int64_t y = *threads[1];
        const int64_t z = *threads[2];
        if(x > MAX_WORKGROUP_THREADS || y > MAX_WORKGROUP_THREADS || z > MAX_WORKGROUP_THREADS
           || x * y > MAX_WORKGROUP_THREADS || x * y * z > MAX_WORKGROUP_THREADS)
        {
            return "launch: workgroup " + std::to_string(x) + " x " + std::to_string(y) + " x "
                   + std::to_string(z) + " passes the " + std::to_string(MAX_WORKGROUP_THREADS)
                   + "-thread limit of a workgroup";
        }
    }
    for(size_t i = 0; i < 3; ++i)
    {
        if(!evaluable(launch.grid[i]) || !evaluable(launch.workgroup[i]))
        {
            continue;
        }
        std::string err;
        const auto g = evalInt(launch.grid[i].text(), env, err);
        const auto w = evalInt(launch.workgroup[i].text(), env, err);
        if(!g || !w)
        {
            continue; // the launch reports malformed dimensions
        }
        if(*g > MAX_ITEMS || *g > MAX_ITEMS / *w)
        {
            return "launch: grid[" + std::to_string(i) + "] '" + launch.grid[i].text()
                   + "' = " + std::to_string(*g) + " workgroups of " + std::to_string(*w)
                   + " threads pass one dispatch's 2^32 - 1 work items";
        }
    }
    return {};
}

extern "C" {

int jitkcApiVersion(void)
{
    return JITKC_API_VERSION;
}
const char* jitkcBuildId(void)
{
    return jitkc::buildId();
}

const char* jitkcTargetFactsJson(const char* target)
{
    if(target == nullptr)
    {
        return nullptr;
    }
    const jitkc::desc::TargetInfo* t = jitkc::desc::findTarget(target);
    if(t == nullptr)
    {
        return nullptr;
    }
    // One immutable string per table row, built on first use.
    static std::mutex s_mu;
    static std::map<std::string, std::string> s_cache;
    const std::lock_guard<std::mutex> lock(s_mu);
    std::string& s = s_cache[t->name];
    if(s.empty())
    {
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
                 {"min_llvm", t->minLlvm},
                 {"vgpr_file", t->vgprFile},
                 {"vgpr_granule", t->vgprGranule},
                 {"max_waves", t->maxWaves},
                 {"agpr", t->agpr},
                 {"sgpr_full_occupancy", t->sgprFullOccupancy},
                 {"has_packed_fp32", t->packedFp32}}
                .dump();
    }
    return s.c_str();
}

const char* jitkcStatusString(jitkcStatus_t s)
{
    switch(s)
    {
    case JITKC_STATUS_SUCCESS:
        return "ok";
    case JITKC_STATUS_INVALID_ARGUMENT:
        return "invalid argument";
    case JITKC_STATUS_PARSE_ERROR:
        return "parse error";
    case JITKC_STATUS_UNSUPPORTED:
        return "unsupported";
    case JITKC_STATUS_GENERATE_ERROR:
        return "kernel generation failed";
    case JITKC_STATUS_COMPILE_ERROR:
        return "compile failed";
    case JITKC_STATUS_IO_ERROR:
        return "i/o error";
    case JITKC_STATUS_INTERNAL_ERROR:
        return "internal error";
    case JITKC_STATUS_WORKER_ERROR:
        return "compile worker failed";
    case JITKC_STATUS_RUNTIME_ERROR:
        return "GPU runtime error";
    }
    return "unknown";
}

const char* jitkcDiagMessage(const jitkcDiag_t* d)
{
    return (d != nullptr) ? d->msg.c_str() : "";
}
void jitkcDiagDestroy(jitkcDiag_t* d)
{
    delete d;
}
jitkcFailure_t jitkcDiagFailure(const jitkcDiag_t* d)
{
    return (d != nullptr) ? d->failure : JITKC_FAILURE_NONE;
}
int jitkcDiagCached(const jitkcDiag_t* d)
{
    return (d != nullptr) && d->cached ? 1 : 0;
}
const char* jitkcFailureString(jitkcFailure_t f)
{
    return jitkc::worker::failureName(static_cast<jitkc::worker::Failure>(f));
}

void jitkcSetLogCallback(jitkcLogFn_t fn, void* user)
{
    jitkc::worker::setLogCallback(fn, user);
}
void jitkcNegativeCacheClear(void)
{
    jitkc::worker::negativeCacheClear();
}
void jitkcArtifactCacheClear(void)
{
    jitkc::worker::artifactCacheClear();
}

jitkcStatus_t jitkcContextCreate(const jitkcContextOptions_t* opts, jitkcContext_t** out)
{
    return jitkc::api::contextCreate(opts, nullptr, out);
}

} // extern "C"

namespace jitkc::api
{

const Artifact& artifactOf(const jitkcArtifact_t* a)
{
    return a->a;
}
const desc::Descriptor& descriptorOf(const jitkcKernel_t* k)
{
    return k->desc;
}
jitkcArtifact_t* wrapArtifact(Artifact a)
{
    return new jitkcArtifact_t{.a = std::move(a)};
}

jitkcStatus_t contextCreate(const jitkcContextOptions_t* opts,
                            std::shared_ptr<const worker::LocalCompiler> local,
                            jitkcContext_t** out)
{
    if(out == nullptr)
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        auto c = std::make_unique<jitkcContext_t>();
        const auto has
            = [&](size_t offset, size_t size) { return opts && opts->structSize >= offset + size; };
        if(has(offsetof(jitkcContextOptions_t, stdDir), sizeof(const char*))
           && (opts->stdDir != nullptr))
        {
            c->stdDir = opts->stdDir;
        }
        if(has(offsetof(jitkcContextOptions_t, modulePathCount), sizeof(size_t))
           && (opts->modulePaths != nullptr))
        {
            for(size_t i = 0; i < opts->modulePathCount; ++i)
            {
                if(opts->modulePaths[i] != nullptr)
                {
                    c->modulePaths.emplace_back(opts->modulePaths[i]);
                }
            }
        }
        jitkc::worker::Config wc;
        wc.local = std::move(local);
        if(has(offsetof(jitkcContextOptions_t, workerPoolSize), sizeof(uint32_t))
           && (opts->workerPoolSize != 0u))
        {
            wc.poolSize = opts->workerPoolSize;
        }
        if(has(offsetof(jitkcContextOptions_t, workerDeadlineMs), sizeof(uint32_t))
           && (opts->workerDeadlineMs != 0u))
        {
            wc.deadlineMs = opts->workerDeadlineMs;
        }
        if(has(offsetof(jitkcContextOptions_t, workerMemoryCapBytes), sizeof(uint64_t))
           && (opts->workerMemoryCapBytes != 0u))
        {
            wc.memoryCapBytes = opts->workerMemoryCapBytes;
        }
        if(has(offsetof(jitkcContextOptions_t, workerPath), sizeof(const char*))
           && (opts->workerPath != nullptr))
        {
            wc.workerPath = opts->workerPath;
        }
        c->pool = jitkc::worker::sharedPool(jitkc::worker::withEnvironment(wc));
        *out = c.release();
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception&)
    {
        return JITKC_STATUS_INTERNAL_ERROR;
    }
}

} // namespace jitkc::api

extern "C" {

void jitkcContextDestroy(jitkcContext_t* ctx)
{
    delete ctx;
}

const char* jitkcContextWorkerStatsJson(jitkcContext_t* ctx)
{
    if(ctx == nullptr)
    {
        return "";
    }
    try
    {
        jitkc::worker::Stats s = ctx->pool->stats();
        const json j = {{"local", ctx->pool->config().local != nullptr},
                        {"pool_size", ctx->pool->config().poolSize},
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
        const std::lock_guard<std::mutex> l(ctx->statsMutex);
        ctx->statsJson = j.dump();
        return ctx->statsJson.c_str();
    }
    catch(const std::exception&)
    {
        return "";
    }
}

jitkcStatus_t
    jitkcContextJitAvailable(jitkcContext_t* ctx, const char** workerPath, jitkcDiag_t** diag)
{
    if(ctx == nullptr)
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        std::string exe;
        std::string err;
        if(!ctx->pool->probe(exe, err))
        {
            std::string searched;
            for(const auto& p : jitkc::worker::workerCandidates(ctx->pool->config()))
            {
                searched += (searched.empty() ? "" : ", ") + jitkc::worker::proc::pathToUtf8(p);
            }
            const jitkcStatus_t st = fail(diag,
                                          JITKC_STATUS_WORKER_ERROR,
                                          "JIT unavailable: no compile worker could be started ("
                                              + err + "); searched, in order: " + searched);
            if((diag != nullptr) && (*diag != nullptr))
            {
                (*diag)->failure = JITKC_FAILURE_SPAWN;
            }
            return st;
        }
        const std::lock_guard<std::mutex> l(ctx->statsMutex);
        ctx->workerExe = exe;
        if(workerPath != nullptr)
        {
            *workerPath = ctx->workerExe.c_str();
        }
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcKernelLoadFile(jitkcContext_t* ctx,
                                  const char* descriptorPath,
                                  jitkcKernel_t** out,
                                  jitkcDiag_t** diag)
{
    if((ctx == nullptr) || (descriptorPath == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        // Paths in and out of the C API are UTF-8 (jitkc.h *Conventions*).
        namespace proc = jitkc::worker::proc;
        const std::filesystem::path descPath = proc::pathFromUtf8(descriptorPath);
        std::string limitErr;
        const jitkc::InputLimits limits = jitkc::inputLimits(limitErr);
        if(!limitErr.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, limitErr);
        }
        bool ok = false;
        uint64_t tooLarge = 0;
        const std::string dj = readFile(descPath, ok, limits.descriptor, tooLarge);
        if(tooLarge != 0)
        {
            return fail(diag,
                        JITKC_STATUS_INVALID_ARGUMENT,
                        jitkc::inputLimitDiagnostic("descriptor",
                                                    std::string("descriptor ") + descriptorPath,
                                                    tooLarge,
                                                    limits.descriptor));
        }
        if(!ok)
        {
            return fail(diag,
                        JITKC_STATUS_IO_ERROR,
                        std::string("cannot read ") + descriptorPath
                            + " (missing or not a regular file)");
        }
        jitkc::desc::Descriptor probe;
        if(const auto e = jitkc::desc::parseDescriptor(dj, probe); !e.empty())
        {
            return fail(diag, JITKC_STATUS_PARSE_ERROR, std::string(descriptorPath) + ": " + e);
        }
        // The kernel file sits next to its descriptor: a relative path that stays below it.
        const std::filesystem::path rel = proc::pathFromUtf8(probe.kernelFile);
        if(probe.kernelFile.empty() || rel.is_absolute() || rel.has_root_name()
           || std::ranges::any_of(rel, [](const std::filesystem::path& c) { return c == ".."; }))
        {
            return fail(diag,
                        JITKC_STATUS_PARSE_ERROR,
                        std::string(descriptorPath) + ": \"kernel\": '" + probe.kernelFile
                            + "' must be a relative path inside the descriptor's directory");
        }
        const auto kpath = descPath.parent_path() / rel;
        const std::string kt = readFile(kpath, ok, limits.kernel, tooLarge);
        if(tooLarge != 0)
        {
            return fail(
                diag,
                JITKC_STATUS_INVALID_ARGUMENT,
                jitkc::inputLimitDiagnostic(
                    "kernel", "kernel file " + proc::pathToUtf8(kpath), tooLarge, limits.kernel));
        }
        if(!ok)
        {
            return fail(diag,
                        JITKC_STATUS_IO_ERROR,
                        "cannot read kernel file " + proc::pathToUtf8(kpath)
                            + " (missing or not a regular file)");
        }
        const jitkcStatus_t st = loadKernel(dj, kt, out, diag);
        if(st == JITKC_STATUS_SUCCESS)
        {
            std::error_code ec;
            std::filesystem::path parent = descPath.parent_path();
            if(parent.empty())
            {
                parent = ".";
            }
            const auto dir = std::filesystem::absolute(parent, ec);
            (*out)->baseDir = proc::pathToUtf8(ec ? parent : dir);
        }
        return st;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcKernelLoad(jitkcContext_t* ctx,
                              const char* descriptorJson,
                              const char* kernelText,
                              jitkcKernel_t** out,
                              jitkcDiag_t** diag)
{
    if((ctx == nullptr) || (descriptorJson == nullptr) || (kernelText == nullptr)
       || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        std::string limitErr;
        const jitkc::InputLimits limits = jitkc::inputLimits(limitErr);
        if(!limitErr.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, limitErr);
        }
        if(const size_t n = std::strlen(descriptorJson); n > limits.descriptor)
        {
            return fail(diag,
                        JITKC_STATUS_INVALID_ARGUMENT,
                        jitkc::inputLimitDiagnostic(
                            "descriptor", "the descriptor JSON", n, limits.descriptor));
        }
        if(const size_t n = std::strlen(kernelText); n > limits.kernel)
        {
            return fail(diag,
                        JITKC_STATUS_INVALID_ARGUMENT,
                        jitkc::inputLimitDiagnostic("kernel", "the kernel text", n, limits.kernel));
        }
        return loadKernel(descriptorJson, kernelText, out, diag);
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

void jitkcKernelDestroy(jitkcKernel_t* k)
{
    delete k;
}
const char* jitkcKernelName(const jitkcKernel_t* k)
{
    return (k != nullptr) ? k->desc.name.c_str() : "";
}
// Module search for kernel `k` in context `ctx`: the context's std directory; the descriptor's
// module_paths (relative to the descriptor), then the context's roots; and the module bundle
// beside the descriptor (jitkc_modules/), searched last. Every path stays UTF-8 (resolveModules
// decodes them). Returns a diagnostic or empty.
static std::string
    moduleSearch(const jitkcContext_t* ctx, const jitkcKernel_t* k, jitkc::ModuleSearch& out)
{
    namespace proc = jitkc::worker::proc;
    out = jitkc::ModuleSearch{};
    out.stdDir = ctx->stdDir;
    const std::filesystem::path base = proc::pathFromUtf8(k->baseDir);
    for(const std::string& p : k->desc.modulePaths)
    {
        std::filesystem::path mp = proc::pathFromUtf8(p);
        if(mp.is_relative())
        {
            if(k->baseDir.empty())
            {
                return "descriptor module_paths entry '" + p
                       + "' is relative, but the kernel was loaded from memory: load it with "
                         "jitkcKernelLoadFile "
                         "or pass the directory as a context module path";
            }
            mp = base / mp;
        }
        out.roots.push_back(proc::pathToUtf8(mp.lexically_normal()));
    }
    for(const std::string& p : ctx->modulePaths)
    {
        out.roots.push_back(p);
    }
    if(!k->baseDir.empty())
    {
        out.bundleDir = proc::pathToUtf8((base / jitkc::MODULE_BUNDLE_DIR).lexically_normal());
    }
    return {};
}

const char* jitkcKernelSchemaJson(const jitkcKernel_t* k)
{
    return (k != nullptr) ? k->schema.c_str() : "";
}

jitkcStatus_t jitkcKernelModulesJson(jitkcContext_t* ctx,
                                     const jitkcKernel_t* k,
                                     const char** out,
                                     jitkcDiag_t** diag)
{
    if((ctx == nullptr) || (k == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        jitkc::ModuleSearch search;
        if(const std::string e = moduleSearch(ctx, k, search); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        jitkc::ModuleSet set;
        if(const std::string e = jitkc::resolveModules(k->file.code, search, set); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        json mods = json::array();
        json missing = json::array();
        for(const auto& [name, m] : set.found)
        {
            mods.push_back({{"name", name},
                            {"path", m.path},
                            {"bundle_path", m.chunk},
                            {"digest", jitkc::moduleDigest(m.text)}});
        }
        for(const auto& [name, where] : set.missing)
        {
            missing.push_back({{"name", name}, {"searched", where}});
        }
        *out = k->keep(jitkcKernel_t::Text::MODULES,
                       json{{"modules", mods},
                            {"missing", missing},
                            {"std_version", set.usesStd() ? json(set.stdVersion) : json(nullptr)}}
                           .dump());
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcKnobsCreate(const jitkcKernel_t* k, jitkcKnobs_t** out)
{
    if((k == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    *out = new jitkcKnobs_t{.kernel = k, .values = {}};
    return JITKC_STATUS_SUCCESS;
}
void jitkcKnobsDestroy(jitkcKnobs_t* kn)
{
    delete kn;
}

static jitkcStatus_t
    setKnob(jitkcKnobs_t* kn, const char* name, const jitkc::desc::Val& v, jitkcDiag_t** diag)
{
    if((kn == nullptr) || (name == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    const jitkc::desc::Knob* k = kn->kernel->desc.knob(name);
    if(k == nullptr)
    {
        return fail(
            diag, JITKC_STATUS_INVALID_ARGUMENT, std::string("unknown knob '") + name + "'");
    }
    if(const auto e = k->checkValue(v); !e.empty())
    {
        return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
    }
    kn->values[name] = v;
    return JITKC_STATUS_SUCCESS;
}

jitkcStatus_t jitkcKnobsSetInt(jitkcKnobs_t* kn, const char* name, int64_t v, jitkcDiag_t** diag)
{
    return setKnob(kn, name, jitkc::desc::Val(v), diag);
}
jitkcStatus_t jitkcKnobsSetBool(jitkcKnobs_t* kn, const char* name, int v, jitkcDiag_t** diag)
{
    return setKnob(kn, name, jitkc::desc::Val(v != 0), diag);
}
jitkcStatus_t
    jitkcKnobsSetEnum(jitkcKnobs_t* kn, const char* name, const char* v, jitkcDiag_t** diag)
{
    return setKnob(kn, name, jitkc::desc::Val(std::string((v != nullptr) ? v : "")), diag);
}
jitkcStatus_t jitkcKnobsSetJson(jitkcKnobs_t* kn, const char* text, jitkcDiag_t** diag)
{
    if((kn == nullptr) || (text == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    {
        std::string limitErr;
        const jitkc::InputLimits limits = jitkc::inputLimits(limitErr);
        if(!limitErr.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, limitErr);
        }
        if(const size_t n = std::strlen(text); n > limits.knobs)
        {
            return fail(diag,
                        JITKC_STATUS_INVALID_ARGUMENT,
                        jitkc::inputLimitDiagnostic("knobs", "the knob JSON", n, limits.knobs));
        }
    }
    if(const auto err = jitkc::jsonNestingError(text, "knobs JSON"); !err.empty())
    {
        return fail(diag, JITKC_STATUS_PARSE_ERROR, err);
    }
    json j;
    try
    {
        j = json::parse(text);
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_PARSE_ERROR, std::string("knobs JSON: ") + e.what());
    }
    if(!j.is_object())
    {
        return fail(diag, JITKC_STATUS_PARSE_ERROR, "knobs JSON must be an object");
    }
    for(auto& [name, v] : j.items())
    {
        jitkc::desc::Val val;
        if(v.is_boolean())
        {
            val = v.get<bool>();
        }
        else if(v.is_number_integer())
        {
            val = v.get<int64_t>();
        }
        else if(v.is_string())
        {
            val = v.get<std::string>();
        }
        else
        {
            return fail(diag,
                        JITKC_STATUS_INVALID_ARGUMENT,
                        "knob '" + name + "' must be int, bool or string");
        }
        if(const jitkcStatus_t s = setKnob(kn, name.c_str(), val, diag); s != JITKC_STATUS_SUCCESS)
        {
            return s;
        }
    }
    return JITKC_STATUS_SUCCESS;
}

jitkcStatus_t jitkcCheck(const jitkcKernel_t* k,
                         const jitkcKnobs_t* kn,
                         const char* target,
                         jitkcDiag_t** diag)
{
    if((k == nullptr) || (target == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    jitkc::desc::KnobValues resolved;
    if(const auto e = jitkc::desc::resolveKnobs(
           k->desc, (kn != nullptr) ? kn->values : jitkc::desc::KnobValues{}, target, resolved);
       !e.empty())
    {
        return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
    }
    return JITKC_STATUS_SUCCESS;
}

// The compile request jitkcCompile (and jitkcCompileKey) builds. Returns a diagnostic or empty.
static std::string compileRequest(const jitkcContext_t* ctx,
                                  const jitkcKernel_t* k,
                                  const jitkcKnobs_t* kn,
                                  const char* target,
                                  const jitkcCompileOptions_t* opts,
                                  jitkc::CompileRequest& req)
{
    req.descriptor = &k->desc;
    req.kernelFile = &k->file;
    req.kernelText = k->kernelText;
    if(kn != nullptr)
    {
        req.knobs = kn->values;
    }
    req.target = target;
    if(std::string e = moduleSearch(ctx, k, req.modules); !e.empty())
    {
        return e;
    }
    const uint32_t emit
        = ((opts != nullptr)
           && opts->structSize >= offsetof(jitkcCompileOptions_t, emit) + sizeof(uint32_t))
              ? opts->emit
              : 0;
    if((opts != nullptr)
       && opts->structSize >= offsetof(jitkcCompileOptions_t, fusionJson) + sizeof(const char*)
       && (opts->fusionJson != nullptr))
    {
        std::string limitErr;
        const jitkc::InputLimits limits = jitkc::inputLimits(limitErr);
        if(!limitErr.empty())
        {
            return limitErr;
        }
        if(const size_t n = std::strlen(opts->fusionJson); n > limits.fusion)
        {
            return jitkc::inputLimitDiagnostic("fusion", "the fusion request", n, limits.fusion);
        }
        req.fusionJson = opts->fusionJson;
    }
    req.emitBir = ((emit & JITKC_EMIT_BIR) != 0u);
    req.emitLlvm = ((emit & JITKC_EMIT_LLVM) != 0u);
    req.emitIsa = ((emit & JITKC_EMIT_ISA) != 0u);
    const uint32_t flags
        = ((opts != nullptr)
           && opts->structSize >= offsetof(jitkcCompileOptions_t, flags) + sizeof(uint32_t))
              ? opts->flags
              : 0;
    if((flags & ~static_cast<uint32_t>(JITKC_COMPILE_DEBUG_LINES)) != 0u)
    {
        return "jitkcCompileOptions_t.flags: unknown bits (flags " + std::to_string(flags) + ")";
    }
    req.debugLines = ((flags & JITKC_COMPILE_DEBUG_LINES) != 0u)
                     || jitkc::debugLinesRequested(jitkc::isSecureExecution());
    return {};
}

jitkcStatus_t jitkcCompileKey(jitkcContext_t* ctx,
                              const jitkcKernel_t* k,
                              const jitkcKnobs_t* kn,
                              const char* target,
                              const jitkcCompileOptions_t* opts,
                              char* key,
                              size_t cap,
                              jitkcDiag_t** diag)
{
    if((ctx == nullptr) || (k == nullptr) || (target == nullptr) || (key == nullptr)
       || cap < JITKC_KEY_BYTES)
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        jitkc::CompileRequest req;
        if(const std::string e = compileRequest(ctx, k, kn, target, opts, req); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        std::string kv;
        const jitkc::worker::Outcome o = ctx->pool->key(req, kv);
        if(o.stage != jitkc::Stage::OK)
        {
            if(diag != nullptr)
            {
                *diag = new jitkcDiag_t{.msg = o.diag, .failure = failureOf(o), .cached = false};
            }
            return stageStatus(o.stage);
        }
        if(kv.size() + 1 > cap)
        {
            return fail(
                diag, JITKC_STATUS_INTERNAL_ERROR, "content key longer than JITKC_KEY_BYTES");
        }
        std::memcpy(key, kv.c_str(), kv.size() + 1);
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

} // extern "C"

jitkcStatus_t jitkc::api::frontEnd(jitkcContext_t* ctx,
                                   const jitkcKernel_t* k,
                                   const jitkcKnobs_t* kn,
                                   const char* target,
                                   std::string& bir,
                                   jitkcDiag_t** diag,
                                   const jitkcCompileOptions_t* opts,
                                   bool locations)
{
    if((ctx == nullptr) || (k == nullptr) || (target == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    if(!ctx->pool->config().local)
    {
        return fail(diag,
                    JITKC_STATUS_INVALID_ARGUMENT,
                    "front-end-only compiles need a context with a LocalCompiler");
    }
    try
    {
        jitkc::CompileRequest req;
        if(const std::string e = compileRequest(ctx, k, kn, target, opts, req); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        req.emitBir = req.emitLlvm = req.emitIsa = false;
        req.birOnly = true;
        req.birLocations = locations;
        jitkc::Artifact art;
        const jitkc::worker::Outcome o = ctx->pool->compile(req, art);
        if(o.stage != jitkc::Stage::OK)
        {
            if(diag != nullptr)
            {
                *diag = new jitkcDiag_t{
                    .msg = o.diag, .failure = failureOf(o), .cached = o.fromNegativeCache};
            }
            return stageStatus(o.stage);
        }
        bir = std::move(art.bir);
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

extern "C" {

jitkcStatus_t jitkcCompile(jitkcContext_t* ctx,
                           const jitkcKernel_t* k,
                           const jitkcKnobs_t* kn,
                           const char* target,
                           const jitkcCompileOptions_t* opts,
                           jitkcArtifact_t** out,
                           jitkcDiag_t** diag)
{
    if((ctx == nullptr) || (k == nullptr) || (target == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        jitkc::CompileRequest req;
        if(const std::string e = compileRequest(ctx, k, kn, target, opts, req); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        auto a = std::make_unique<jitkcArtifact_t>();
        const jitkc::worker::Outcome o = ctx->pool->compile(req, a->a);
        if(o.stage != jitkc::Stage::OK)
        {
            if(diag != nullptr)
            {
                *diag = new jitkcDiag_t{
                    .msg = o.diag, .failure = failureOf(o), .cached = o.fromNegativeCache};
            }
            return stageStatus(o.stage);
        }
        // Compile warnings (resource report: spills, jitkc.var storage above the register file) are in
        // the metadata; each goes to the log callback once per jitkcCompile that returns them.
        if(a->a.metadataJson.find("\"warnings\"") != std::string::npos)
        {
            auto md = nlohmann::json::parse(a->a.metadataJson, nullptr, false);
            if(md.is_object() && md.contains("warnings") && md["warnings"].is_array())
            {
                for(const auto& w : md["warnings"])
                {
                    if(w.is_string())
                    {
                        jitkc::worker::log(jitkc::worker::LOG_WARN,
                                           "kernel " + k->desc.name + " on " + req.target + ": "
                                               + w.get<std::string>());
                    }
                }
            }
        }
        *out = a.release();
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

void jitkcArtifactDestroy(jitkcArtifact_t* a)
{
    delete a;
}

jitkcStatus_t jitkcArtifactCodeObject(const jitkcArtifact_t* a, const void** bytes, size_t* size)
{
    if((a == nullptr) || (bytes == nullptr) || (size == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    *bytes = a->a.codeObject.data();
    *size = a->a.codeObject.size();
    return JITKC_STATUS_SUCCESS;
}
const char* jitkcArtifactSymbol(const jitkcArtifact_t* a)
{
    return (a != nullptr) ? a->a.symbol.c_str() : "";
}
const char* jitkcArtifactMetadataJson(const jitkcArtifact_t* a)
{
    return (a != nullptr) ? a->a.metadataJson.c_str() : "";
}
const char* jitkcArtifactKey(const jitkcArtifact_t* a)
{
    return (a != nullptr) ? a->a.key.c_str() : "";
}
const char* jitkcArtifactText(const jitkcArtifact_t* a, const char* what)
{
    if((a == nullptr) || (what == nullptr))
    {
        return nullptr;
    }
    const std::string* s = nullptr;
    if(std::strcmp(what, "bir") == 0)
    {
        s = &a->a.bir;
    }
    else if(std::strcmp(what, "llvm") == 0)
    {
        s = &a->a.llvm;
    }
    else if(std::strcmp(what, "isa") == 0)
    {
        s = &a->a.isa;
    }
    return ((s != nullptr) && !s->empty()) ? s->c_str() : nullptr;
}

jitkcStatus_t jitkcArtifactLoad(const void* codeObject,
                                size_t size,
                                const char* metadataJson,
                                jitkcArtifact_t** out,
                                jitkcDiag_t** diag)
{
    if((codeObject == nullptr) || (metadataJson == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        auto a = std::make_unique<jitkcArtifact_t>();
        if(const auto e = jitkc::artifactFromMetadata(metadataJson, a->a); !e.empty())
        {
            return fail(diag, JITKC_STATUS_PARSE_ERROR, e);
        }
        const auto* p = static_cast<const uint8_t*>(codeObject);
        a->a.codeObject.assign(p, p + size);
        // The metadata's digest (code_object.fnv1a64, written by every compile) pairs it with the bytes it
        // describes: a damaged or swapped code object is refused here, not launched with the wrong layout.
        // An integrity check, not authentication. Metadata without one (hand-written) loads unchecked.
        if(!a->a.codeObjectDigest.empty()
           && jitkc::codeObjectDigest(a->a.codeObject) != a->a.codeObjectDigest)
        {
            return fail(diag,
                        JITKC_STATUS_INVALID_ARGUMENT,
                        "artifact: the code object's FNV-1a digest "
                            + jitkc::codeObjectDigest(a->a.codeObject)
                            + " does not match the metadata's code_object.fnv1a64 "
                            + a->a.codeObjectDigest + " (" + std::to_string(size)
                            + " bytes): the code object is not the one the metadata describes");
        }
        *out = a.release();
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcArgsCreate(jitkcArgs_t** out)
{
    if(out == nullptr)
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    *out = new jitkcArgs_t{};
    return JITKC_STATUS_SUCCESS;
}
void jitkcArgsDestroy(jitkcArgs_t* a)
{
    delete a;
}
jitkcStatus_t jitkcArgsSetPtr(jitkcArgs_t* a, const char* name, const void* p)
{
    if((a == nullptr) || (name == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    a->values[name] = {.kind = jitkcArgs_t::V::PTR, .p = p, .i = 0, .f = 0.0};
    return JITKC_STATUS_SUCCESS;
}
jitkcStatus_t jitkcArgsSetInt(jitkcArgs_t* a, const char* name, int64_t v)
{
    if((a == nullptr) || (name == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    a->values[name] = {.kind = jitkcArgs_t::V::INT, .p = nullptr, .i = v, .f = 0.0};
    return JITKC_STATUS_SUCCESS;
}
jitkcStatus_t jitkcArgsSetFloat(jitkcArgs_t* a, const char* name, double v)
{
    if((a == nullptr) || (name == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    a->values[name] = {.kind = jitkcArgs_t::V::FLOAT, .p = nullptr, .i = 0, .f = v};
    return JITKC_STATUS_SUCCESS;
}

// Empty when the integer value of `name` fits its scalar integer param type (as a signed or an unsigned
// value of that width), else why not. A wider value would be cut to its low bits in the kernarg segment:
// an element offset or extent past 2^31 bound to an i32 param would silently address the wrong memory.
static std::string
    integerFitError(const std::string& name, const jitkc::ir::Type& type, const jitkcArgs_t& args)
{
    if(type.isPointer() || type.isVoid() || type.isFloatElem())
    {
        return {};
    }
    const auto it = args.values.find(name);
    if(it == args.values.end() || it->second.kind != jitkcArgs_t::V::INT)
    {
        return {};
    }
    const uint32_t bits = jitkc::ir::scalarBits(type.scalar);
    if(bits >= 64)
    {
        return {};
    }
    // Kernel integers are signed (jkl's arithmetic and comparisons, nsw by default): a value past the
    // type's signed maximum would read as negative. An i1 takes 0 and 1.
    const int64_t v = it->second.i;
    const int64_t lo = bits == 1 ? 0 : -(int64_t(1) << (bits - 1));
    const int64_t hi = bits == 1 ? 1 : (int64_t(1) << (bits - 1)) - 1;
    if(v >= lo && v <= hi)
    {
        return {};
    }
    return "param '" + name + "' = " + std::to_string(v) + " does not fit its type "
           + jitkc::ir::scalarName(type.scalar) + " (declare it i64)";
}

jitkcStatus_t
    jitkcArtifactCheckArgs(const jitkcArtifact_t* art, const jitkcArgs_t* args, jitkcDiag_t** diag)
{
    if((art == nullptr) || (args == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        if(const auto e = shadowingArg(args, art->a); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        const auto env = argEnv(art->a, args);
        for(const jitkc::ArgInfo& p : art->a.args)
        {
            if(p.let)
            {
                int64_t v = 0;
                if(const auto e = letArgValue(art->a, p, env, v); !e.empty())
                {
                    return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
                }
                continue;
            }
            for(const jitkc::ArgField& f : p.fields)
            {
                if(!args->values.contains(f.name))
                {
                    return fail(diag,
                                JITKC_STATUS_INVALID_ARGUMENT,
                                "missing value for field '" + f.name + "' of param '" + p.name
                                    + "'");
                }
            }
            if(p.fields.empty() && (!args->values.contains(p.name)))
            {
                return fail(diag,
                            JITKC_STATUS_INVALID_ARGUMENT,
                            "missing value for param '" + p.name + "'");
            }
            if(const auto e = integerFitError(p.name, p.type, *args);
               p.fields.empty() && !e.empty())
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
            }
            for(const jitkc::ArgField& f : p.fields)
            {
                if(const auto e = integerFitError(f.name, f.type, *args); !e.empty())
                {
                    return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
                }
            }
            for(const std::string& f : p.facts)
            {
                if(const auto e = checkBool(f, env, ("param '" + p.name + "' fact").c_str());
                   !e.empty())
                {
                    return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
                }
            }
        }
        for(const std::string& a : art->a.applicability)
        {
            if(const auto e = checkBool(a, env, "applicability"); !e.empty())
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
            }
        }
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcKernelCheckArgs(const jitkcKernel_t* k,
                                   const jitkcKnobs_t* kn,
                                   const char* target,
                                   const jitkcArgs_t* args,
                                   jitkcDiag_t** diag)
{
    if((k == nullptr) || (target == nullptr) || (args == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        jitkc::desc::KnobValues resolved;
        if(const auto e = jitkc::desc::resolveKnobs(
               k->desc, (kn != nullptr) ? kn->values : jitkc::desc::KnobValues{}, target, resolved);
           !e.empty())
        {
            return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
        }
        if(const auto e = shadowingArg(args, k->desc); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        jitkc::desc::Expr::Env env = kernelEnv(k->desc, resolved, target, args);
        auto evaluable = [&](const jitkc::desc::Expr& e) {
            for(const std::string& n : e.names())
            {
                if(!env(n))
                {
                    return false;
                }
            }
            return true;
        };
        const auto check = [&](const jitkc::desc::Expr& e, const std::string& what) -> std::string {
            if(!evaluable(e))
            {
                return {};
            }
            return checkExpr(e, env, what.c_str());
        };
        for(const auto& p : k->desc.params)
        {
            for(const auto& f : p.facts)
            {
                if(const auto e = check(f, "param '" + p.name + "' fact"); !e.empty())
                {
                    return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
                }
            }
        }
        for(const auto& a : k->desc.applicability)
        {
            if(const auto e = check(a, "applicability"); !e.empty())
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
            }
        }
        if(const auto e = dispatchFitError(k->desc.launch, env, evaluable); !e.empty())
        {
            return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
        }
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcKernelResolveJson(const jitkcKernel_t* k,
                                     const jitkcKnobs_t* kn,
                                     const char* target,
                                     const jitkcArgs_t* args,
                                     const char** out,
                                     jitkcDiag_t** diag)
{
    if((k == nullptr) || (target == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        jitkc::desc::KnobValues resolved;
        if(const auto e = jitkc::desc::resolveKnobs(
               k->desc, (kn != nullptr) ? kn->values : jitkc::desc::KnobValues{}, target, resolved);
           !e.empty())
        {
            return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
        }
        if(const auto e = shadowingArg(args, k->desc); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        const auto env = kernelEnv(k->desc, resolved, target, args);
        std::string err;
        json lets = json::object();
        for(const auto& l : k->desc.lets)
        {
            auto v = evalOrNull(l.expr, env, "let '" + l.name + "'", err);
            if(!v)
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, err);
            }
            lets[l.name] = *v;
        }
        json tensors = json::object();
        for(const auto& p : k->desc.params)
        {
            if(!p.tensor)
            {
                continue;
            }
            json dims = json::array();
            json strides = json::array();
            for(const auto& e : p.tensor->dims)
            {
                auto v = evalOrNull(e, env, "param '" + p.name + "' tensor dim", err);
                if(!v)
                {
                    return fail(diag, JITKC_STATUS_UNSUPPORTED, err);
                }
                dims.push_back(*v);
            }
            if(!p.tensor->strides.empty())
            {
                for(const auto& e : p.tensor->strides)
                {
                    auto v = evalOrNull(e, env, "param '" + p.name + "' tensor stride", err);
                    if(!v)
                    {
                        return fail(diag, JITKC_STATUS_UNSUPPORTED, err);
                    }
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
                    {
                        run = next;
                    }
                    else
                    {
                        run.reset();
                    }
                }
                for(size_t i = rev.size(); i-- > 0;)
                {
                    strides.push_back(rev[i]);
                }
            }
            tensors[p.name] = {{"dims", dims}, {"strides", strides}};
        }
        *out = k->keep(jitkcKernel_t::Text::RESOLVE,
                       json{{"let", lets}, {"tensors", tensors}}.dump());
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcKernelBindJson(const jitkcKernel_t* k,
                                  const jitkcKnobs_t* kn,
                                  const char* target,
                                  const char* problemJson,
                                  const char** out,
                                  jitkcDiag_t** diag)
{
    if((k == nullptr) || (target == nullptr) || (problemJson == nullptr) || (out == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    if(!k->desc.op)
    {
        return fail(diag,
                    JITKC_STATUS_INVALID_ARGUMENT,
                    "descriptor '" + k->desc.name + "' names no operation (op)");
    }
    try
    {
        if(const auto err = jitkc::jsonNestingError(problemJson, "problem"); !err.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, err);
        }
        json prob;
        try
        {
            prob = json::parse(problemJson);
        }
        catch(const std::exception& e)
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, std::string("problem: ") + e.what());
        }
        if(!prob.is_object())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, "problem: expected a JSON object");
        }
        if(jitkc::desc::findTarget(target) == nullptr)
        {
            return fail(
                diag, JITKC_STATUS_INVALID_ARGUMENT, jitkc::desc::unknownTargetError(target));
        }
        jitkc::desc::KnobValues resolved;
        if(kn != nullptr)
        {
            if(const auto e = jitkc::desc::resolveKnobs(k->desc, kn->values, target, resolved);
               !e.empty())
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, e);
            }
        }
        const std::string tgt = target;
        const jitkc::desc::Expr::Env env
            = [&](const std::string& n) -> std::optional<jitkc::desc::Val> {
            if(const auto it = prob.find(n); it != prob.end())
            {
                if(it->is_boolean())
                {
                    return jitkc::desc::Val(it->get<bool>());
                }
                if(it->is_number_integer())
                {
                    return jitkc::desc::Val(it->get<int64_t>());
                }
                if(it->is_string())
                {
                    return jitkc::desc::Val(it->get<std::string>());
                }
                return std::nullopt;
            }
            if(const auto it = resolved.find(n); it != resolved.end())
            {
                return it->second;
            }
            if(n.starts_with("target."))
            {
                return jitkc::desc::targetFact(tgt, n.substr(7));
            }
            return std::nullopt;
        };
        const auto floatRole = [&](const jitkc::desc::Expr& e) -> std::string {
            for(const std::string& n : e.names())
            {
                if(const auto it = prob.find(n); it != prob.end() && it->is_number_float())
                {
                    return n;
                }
            }
            return {};
        };
        json values = json::object();
        std::string err;
        for(const auto& [name, e] : k->desc.op->bind)
        {
            const std::string& text = e.text();
            const jitkc::desc::ParamDecl* param = nullptr;
            for(const auto& p : k->desc.params)
            {
                if(p.name == name)
                {
                    param = &p;
                }
            }
            if((param != nullptr) && param->typeTemplate.starts_with("ptr<"))
            {
                // a tensor role: its bare name, or an expression giving the name
                if(e.names().size() == 1 && e.names()[0] == text)
                {
                    values[name] = text;
                    continue;
                }
                auto v = evalOrNull(e, env, "op.bind '" + name + "'", err);
                if(!v)
                {
                    return fail(diag, JITKC_STATUS_UNSUPPORTED, err);
                }
                if(!v->is_null() && !v->is_string())
                {
                    return fail(diag,
                                JITKC_STATUS_UNSUPPORTED,
                                std::string("op.bind '")
                                    .append(name)
                                    .append("' = '")
                                    .append(text)
                                    .append("' is a pointer; it must give a tensor role's name"));
                }
                values[name] = *v;
                continue;
            }
            const bool bare = e.names().size() == 1 && e.names()[0] == text;
            if(bare && prob.contains(text))
            {
                values[name] = prob[text];
                continue;
            }
            if(const auto f = floatRole(e); !f.empty())
            {
                return fail(
                    diag,
                    JITKC_STATUS_INVALID_ARGUMENT,
                    std::string("op.bind '")
                        .append(name)
                        .append("' = '")
                        .append(text)
                        .append("' reads role '")
                        .append(f)
                        .append("', which is not an integer; only a bare name binds a float"));
            }
            auto v = evalOrNull(e, env, "op.bind '" + name + "'", err);
            if(!v)
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, err);
            }
            values[name] = *v;
        }
        // A param or field absent from bind takes the role of its own name.
        const auto implicit = [&](const std::string& n, bool pointer) {
            if(values.contains(n))
            {
                return;
            }
            if(pointer)
            {
                values[n] = n;
            }
            else if(prob.contains(n))
            {
                values[n] = prob[n];
            }
        };
        for(const auto& p : k->desc.params)
        {
            if(p.isStruct())
            {
                for(const auto& f : p.fields)
                {
                    implicit(f.name, false);
                }
                continue;
            }
            implicit(p.name, p.typeTemplate.starts_with("ptr<"));
        }
        for(const auto& r : k->desc.op->require)
        {
            if(const auto f = floatRole(r); !f.empty())
            {
                return fail(diag,
                            JITKC_STATUS_INVALID_ARGUMENT,
                            "op.require '" + r.text() + "' reads role '" + f
                                + "', which is not an integer");
            }
            auto v = evalOrNull(r, env, "op.require", err);
            if(!v)
            {
                return fail(diag, JITKC_STATUS_UNSUPPORTED, err);
            }
            if(v->is_null())
            {
                continue;
            }
            if(!v->is_boolean())
            {
                return fail(
                    diag, JITKC_STATUS_UNSUPPORTED, "op.require '" + r.text() + "' is not boolean");
            }
            if(!v->get<bool>())
            {
                return fail(diag,
                            JITKC_STATUS_UNSUPPORTED,
                            k->desc.name + " computes " + k->desc.op->name
                                + " only when: " + r.text());
            }
        }
        *out = k->keep(jitkcKernel_t::Text::BIND,
                       json{{"op", k->desc.op->name}, {"values", values}}.dump());
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcArtifactArgOffsets(const jitkcArtifact_t* art,
                                      uint32_t* offsets,
                                      size_t cap,
                                      size_t* count)
{
    if((art == nullptr) || (count == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    *count = art->a.args.size();
    if(offsets == nullptr)
    {
        return JITKC_STATUS_SUCCESS;
    }
    if(cap < art->a.args.size())
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    for(size_t i = 0; i < art->a.args.size(); ++i)
    {
        offsets[i] = art->a.args[i].offset;
    }
    return JITKC_STATUS_SUCCESS;
}

static jitkcStatus_t packKernargs(const jitkc::Artifact& a,
                                  const jitkcArgs_t* args,
                                  void* buf,
                                  size_t cap,
                                  size_t* size,
                                  jitkcDiag_t** diag);

jitkcStatus_t jitkcArtifactPackKernargs(const jitkcArtifact_t* art,
                                        const jitkcArgs_t* args,
                                        void* buf,
                                        size_t cap,
                                        size_t* size,
                                        jitkcDiag_t** diag)
{
    if((art == nullptr) || (args == nullptr) || (size == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        return packKernargs(art->a, args, buf, cap, size, diag);
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

static jitkcStatus_t packKernargs(const jitkc::Artifact& a,
                                  const jitkcArgs_t* args,
                                  void* buf,
                                  size_t cap,
                                  size_t* size,
                                  jitkcDiag_t** diag)
{
    size_t need = a.kernargSize;
    for(const jitkc::ArgInfo& p : a.args)
    {
        need = std::max<size_t>(need, p.offset + p.size);
    }
    *size = need;
    if(buf == nullptr)
    {
        return JITKC_STATUS_SUCCESS;
    }
    if(cap < need)
    {
        return fail(diag,
                    JITKC_STATUS_INVALID_ARGUMENT,
                    "kernarg buffer too small: need " + std::to_string(need));
    }
    std::memset(buf, 0, need);
    auto* base = static_cast<uint8_t*>(buf);
    // Writes one value of type `type` named `name` at dst; empty string on success.
    const auto put = [&](const std::string& name,
                         const jitkc::ir::Type& type,
                         uint32_t size,
                         uint8_t* dst) -> std::string {
        const auto it = args->values.find(name);
        if(it == args->values.end())
        {
            return "missing value for param '" + name + "'";
        }
        const jitkcArgs_t::V& v = it->second;
        if(type.isPointer())
        {
            if(v.kind != jitkcArgs_t::V::PTR)
            {
                return "param '" + name + "' needs a pointer";
            }
            std::memcpy(dst, static_cast<const void*>(&v.p), sizeof(void*));
            return {};
        }
        using jitkc::ir::Scalar;
        Scalar s = type.scalar;
        if(type.isFloatElem())
        {
            double d = v.kind == jitkcArgs_t::V::FLOAT ? v.f : static_cast<double>(v.i);
            if(s == Scalar::F32)
            {
                auto f = static_cast<float>(d);
                std::memcpy(dst, &f, 4);
            }
            else if(s == Scalar::F64)
            {
                std::memcpy(dst, &d, 8);
            }
            else
            {
                // f16 / bf16 by-value params: round-to-nearest-even from f32 bits.
                auto f = static_cast<float>(d);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                uint16_t h;
                if(s == Scalar::BF16)
                {
                    h = static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                }
                else
                {
                    h = jitkc::floatToHalfBits(f);
                }
                std::memcpy(dst, &h, 2);
            }
        }
        else
        {
            if(v.kind != jitkcArgs_t::V::INT)
            {
                return "param '" + name + "' needs an integer";
            }
            if(auto e = integerFitError(name, type, *args); !e.empty())
            {
                return e;
            }
            int64_t i = v.i;
            std::memcpy(dst, &i, std::min<size_t>(size, 8));
        }
        return {};
    };
    const auto env = argEnv(a, args);
    for(const jitkc::ArgInfo& p : a.args)
    {
        if(p.let)
        {
            int64_t v = 0;
            if(const auto e = letArgValue(a, p, env, v); !e.empty())
            {
                return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
            }
            std::memcpy(base + p.offset, &v, std::min<size_t>(p.size, 8));
            continue;
        }
        if(p.fields.empty())
        {
            if(const auto e = put(p.name, p.type, p.size, base + p.offset); !e.empty())
            {
                return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
            }
            continue;
        }
        for(const jitkc::ArgField& f : p.fields)
        {
            if(const auto e = put(f.name,
                                  f.type,
                                  jitkc::ir::scalarBits(f.type.scalar) / 8,
                                  base + p.offset + f.offset);
               !e.empty())
            {
                return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
            }
        }
    }
    return JITKC_STATUS_SUCCESS;
}

jitkcStatus_t jitkcArtifactLaunchDims(const jitkcArtifact_t* art,
                                      const jitkcArgs_t* args,
                                      uint32_t grid[3],
                                      uint32_t block[3],
                                      uint32_t* dynamicLds,
                                      jitkcDiag_t** diag)
{
    if((art == nullptr) || (grid == nullptr) || (block == nullptr))
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        if(const auto e = shadowingArg(args, art->a); !e.empty())
        {
            return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, e);
        }
        const auto env = argEnv(art->a, args);
        for(int i = 0; i < 3; ++i)
        {
            std::string err;
            auto g = evalInt(art->a.grid[i], env, err);
            if(!g || *g < 1)
            {
                return fail(diag,
                            JITKC_STATUS_INVALID_ARGUMENT,
                            "grid[" + std::to_string(i) + "] '" + art->a.grid[i]
                                + "': " + (err.empty() ? "must be >= 1" : err));
            }
            if(*g > 0xffffffffll)
            {
                return fail(diag,
                            JITKC_STATUS_UNSUPPORTED,
                            "grid[" + std::to_string(i) + "] '" + art->a.grid[i]
                                + "' = " + std::to_string(*g)
                                + " workgroups does not fit the 32-bit grid size");
            }
            if(*g * int64_t(art->a.workgroup[i]) > 0xffffffffll)
            {
                return fail(diag,
                            JITKC_STATUS_UNSUPPORTED,
                            "grid[" + std::to_string(i) + "] '" + art->a.grid[i]
                                + "' = " + std::to_string(*g) + " workgroups of "
                                + std::to_string(art->a.workgroup[i])
                                + " threads pass one dispatch's 2^32 - 1 work items");
            }
            grid[i] = static_cast<uint32_t>(*g);
            block[i] = art->a.workgroup[i];
        }
        if(dynamicLds != nullptr)
        {
            std::string err;
            auto l = evalInt(art->a.dynamicLds, env, err);
            if(!l)
            {
                return fail(diag, JITKC_STATUS_INVALID_ARGUMENT, "dynamic_lds: " + err);
            }
            if(*l < 0 || *l > (int64_t(1) << 32) - 1)
            {
                return fail(diag,
                            JITKC_STATUS_INVALID_ARGUMENT,
                            "dynamic_lds '" + art->a.dynamicLds + "' = " + std::to_string(*l)
                                + " is out of range");
            }
            *dynamicLds = static_cast<uint32_t>(*l);
            // Static + dynamic LDS must fit the target; a launch over the limit fails in the
            // driver with an opaque error, so reject it here with the numbers.
            if(const auto* t = jitkc::desc::findTarget(art->a.target);
               (t != nullptr) && int64_t(art->a.staticLds) + *l > t->ldsBytes)
            {
                return fail(diag,
                            JITKC_STATUS_UNSUPPORTED,
                            "resource limit: LDS: " + std::to_string(art->a.staticLds)
                                + " bytes static + " + std::to_string(*l)
                                + " bytes dynamic exceeds the " + std::to_string(t->ldsBytes)
                                + " bytes a workgroup may use on " + art->a.target);
            }
        }
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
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
// Never destroyed (a launch may run during exit), emptied when the library unloads (core/immortal.h). The HIP
// modules stay loaded: the HIP runtime owns them, and may itself be gone by then.
jitkc::Immortal<ModuleCache> gModuleCache;
ModuleCache& moduleCache()
{
    return gModuleCache.get();
}
void releaseModuleCache()
{
    if(ModuleCache* c = gModuleCache.created())
    {
        const std::lock_guard<std::mutex> g(c->m);
        c->functions.clear();
    }
}
const jitkc::ReleaseAtUnload RELEASE_MODULE_CACHE(&releaseModuleCache);

std::string moduleKey(const jitkc::Artifact& a, int device)
{
    return jitkc::codeObjectDigest(a.codeObject) + ":" + std::to_string(a.codeObject.size()) + ":"
           + a.symbol + ":" + std::to_string(device);
}

// The artifact's function on `device` (the calling thread's current device), loading the module when this
// (code object, device) has none yet. A load during stream capture is refused with the advice to prepare.
jitkcStatus_t functionFor(const jitkcArtifact_t* art,
                          const jitkc::hip::Api& hip,
                          int device,
                          void* captureStream,
                          void** fn,
                          jitkcDiag_t** diag)
{
    {
        const std::lock_guard<std::mutex> g(art->launchMutex);
        for(const auto& [d, f] : art->functions)
        {
            if(d == device)
            {
                *fn = f;
                return JITKC_STATUS_SUCCESS;
            }
        }
    }
    const std::string key = moduleKey(art->a, device);
    ModuleCache& cache = moduleCache();
    const std::lock_guard<std::mutex> g(cache.m);
    auto it = cache.functions.find(key);
    if(it == cache.functions.end())
    {
        if((captureStream != nullptr) && (hip.streamIsCapturing != nullptr))
        {
            int status = 0;
            if(hip.streamIsCapturing(captureStream, &status) == 0 && status != 0)
            {
                return fail(diag,
                            JITKC_STATUS_RUNTIME_ERROR,
                            "jitkcLaunch: the stream is capturing and " + art->a.symbol
                                + " is not loaded on device " + std::to_string(device)
                                + " (a module load is not allowed during capture): call "
                                  "jitkcArtifactPrepare(artifact, "
                                + std::to_string(device) + ") before the capture");
            }
        }
        void* module = nullptr;
        if(const int e = hip.moduleLoadData(&module, art->a.codeObject.data()); e != 0)
        {
            return fail(diag,
                        JITKC_STATUS_RUNTIME_ERROR,
                        "hipModuleLoadData on device " + std::to_string(device)
                            + " (code object for " + art->a.target
                            + "): " + jitkc::hip::describe(hip, e));
        }
        void* f = nullptr;
        if(const int e = hip.moduleGetFunction(&f, module, art->a.symbol.c_str()); e != 0)
        {
            return fail(diag,
                        JITKC_STATUS_RUNTIME_ERROR,
                        "hipModuleGetFunction(" + art->a.symbol
                            + "): " + jitkc::hip::describe(hip, e));
        }
        it = cache.functions.emplace(key, f).first;
    }
    *fn = it->second;
    const std::lock_guard<std::mutex> ga(art->launchMutex);
    art->functions.emplace_back(device, *fn);
    return JITKC_STATUS_SUCCESS;
}

} // namespace

extern "C" {

jitkcStatus_t jitkcArtifactPrepare(const jitkcArtifact_t* art, int device, jitkcDiag_t** diag)
{
    if((art == nullptr) || art->a.codeObject.empty() || device < 0)
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        std::string err;
        const jitkc::hip::Api* hip = jitkc::hip::api(err);
        if(hip == nullptr)
        {
            return fail(diag, JITKC_STATUS_RUNTIME_ERROR, err);
        }
        int cur = 0;
        if(const int e = hip->getDevice(&cur); e != 0)
        {
            return fail(
                diag, JITKC_STATUS_RUNTIME_ERROR, "hipGetDevice: " + jitkc::hip::describe(*hip, e));
        }
        if(cur != device)
        {
            if(const int e = hip->setDevice(device); e != 0)
            {
                return fail(diag,
                            JITKC_STATUS_RUNTIME_ERROR,
                            "hipSetDevice(" + std::to_string(device)
                                + "): " + jitkc::hip::describe(*hip, e));
            }
        }
        void* fn = nullptr;
        const jitkcStatus_t s = functionFor(art, *hip, device, nullptr, &fn, diag);
        if(cur != device)
        {
            hip->setDevice(cur);
        }
        return s;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

jitkcStatus_t jitkcLaunch(const jitkcArtifact_t* art,
                          const jitkcArgs_t* args,
                          void* stream,
                          jitkcDiag_t** diag)
{
    if((art == nullptr) || art->a.codeObject.empty())
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    try
    {
        if(args == nullptr)
        {
            return JITKC_STATUS_INVALID_ARGUMENT;
        }
        // What the argument check and the geometry read of these args: a launch with the same
        // values as the last one that passed reuses its verdict and geometry.
        std::vector<std::pair<std::string, std::pair<int, int64_t>>> checkKey;
        checkKey.reserve(args->values.size());
        for(const auto& [name, v] : args->values)
        {
            checkKey.emplace_back(
                name,
                std::make_pair(static_cast<int>(v.kind), v.kind == jitkcArgs_t::V::INT ? v.i : 0));
        }
        uint32_t grid[3];
        uint32_t block[3];
        uint32_t lds = 0;
        bool known = false;
        {
            const std::lock_guard<std::mutex> lock(art->checkedMutex);
            if(art->checkedValid && art->checkedArgs == checkKey)
            {
                std::ranges::copy(art->checkedGrid, grid);
                std::ranges::copy(art->checkedBlock, block);
                lds = art->checkedLds;
                known = true;
            }
        }
        if(!known)
        {
            if(const jitkcStatus_t s = jitkcArtifactCheckArgs(art, args, diag);
               s != JITKC_STATUS_SUCCESS)
            {
                return s;
            }
            if(const jitkcStatus_t s = jitkcArtifactLaunchDims(art, args, grid, block, &lds, diag);
               s != JITKC_STATUS_SUCCESS)
            {
                return s;
            }
            const std::lock_guard<std::mutex> lock(art->checkedMutex);
            art->checkedArgs = std::move(checkKey);
            std::copy(grid, grid + 3, art->checkedGrid.begin());
            std::copy(block, block + 3, art->checkedBlock.begin());
            art->checkedLds = lds;
            art->checkedValid = true;
        }
        // Kernel arguments: a small buffer on the stack, a heap one past it. hipModuleLaunchKernel copies them
        // at the enqueue (and a graph capture records them by value).
        size_t size = 0;
        if(const jitkcStatus_t s = jitkcArtifactPackKernargs(art, args, nullptr, 0, &size, diag);
           s != JITKC_STATUS_SUCCESS)
        {
            return s;
        }
        alignas(16) unsigned char small[1024];
        std::vector<unsigned char> big;
        unsigned char* buf = small;
        if(size > sizeof(small))
        {
            big.resize(size);
            buf = big.data();
        }
        if(const jitkcStatus_t s = jitkcArtifactPackKernargs(art, args, buf, size, &size, diag);
           s != JITKC_STATUS_SUCCESS)
        {
            return s;
        }
        std::string err;
        const jitkc::hip::Api* hip = jitkc::hip::api(err);
        if(hip == nullptr)
        {
            return fail(diag, JITKC_STATUS_RUNTIME_ERROR, err);
        }
        int device = 0;
        if(const int e = hip->getDevice(&device); e != 0)
        {
            return fail(
                diag, JITKC_STATUS_RUNTIME_ERROR, "hipGetDevice: " + jitkc::hip::describe(*hip, e));
        }
        void* fn = nullptr;
        if(const jitkcStatus_t s = functionFor(art, *hip, device, stream, &fn, diag);
           s != JITKC_STATUS_SUCCESS)
        {
            return s;
        }
        void* extra[] = {jitkc::hip::PARAM_BUFFER_POINTER,
                         buf,
                         jitkc::hip::PARAM_BUFFER_SIZE,
                         &size,
                         jitkc::hip::PARAM_END};
        if(const int e = hip->moduleLaunchKernel(fn,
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
        {
            return fail(diag,
                        JITKC_STATUS_RUNTIME_ERROR,
                        "hipModuleLaunchKernel(" + art->a.symbol + ", grid "
                            + std::to_string(grid[0]) + "x" + std::to_string(grid[1]) + "x"
                            + std::to_string(grid[2]) + ", workgroup " + std::to_string(block[0])
                            + "x" + std::to_string(block[1]) + "x" + std::to_string(block[2]) + ", "
                            + std::to_string(lds) + " B dynamic LDS) on device "
                            + std::to_string(device) + ": " + jitkc::hip::describe(*hip, e));
        }
        return JITKC_STATUS_SUCCESS;
    }
    catch(const std::exception& e)
    {
        return fail(diag, JITKC_STATUS_INTERNAL_ERROR, e.what());
    }
}

} // extern "C"
