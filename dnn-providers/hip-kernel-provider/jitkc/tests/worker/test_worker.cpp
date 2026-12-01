// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Compile-worker tests. CPU only; every compile goes through the C API.
//
//   jitkc_test_worker faults      <kernels-dir>   every fault class: host survives, class + diagnostic,
//                                                log line, negative cache, next compile on a new worker
//   jitkc_test_worker gating      <kernels-dir>   production worker / unarmed test worker refuse faults
//   jitkc_test_worker equivalence <kernels-dir> [targets...]   worker == in-process (the LocalCompiler), byte for byte
//   jitkc_test_worker concurrency <kernels-dir> [threads] [rounds]   pool of 2, many threads, no leaks
//   jitkc_test_worker unavailable <kernels-dir>   missing worker: "JIT unavailable" (spawn), one log line, never in-process
//   jitkc_test_worker hostdeath   <kernels-dir>   SIGKILL (Windows: TerminateProcess) the host mid-compile: the worker exits
//   jitkc_test_worker fds         <kernels-dir>   the worker inherits stdio (stdin /dev/null, stdout = stderr) + the channel only
//                                                (Windows: no inheritable host handle reaches it)
//   jitkc_test_worker junk        <kernels-dir>   junk on the worker's stdout (startup and mid-compile): every result intact
//   jitkc_test_worker env         <kernels-dir>   the worker's environment: essentials + JITKC_* (+ JITKC_WORKER_ENV_PASS) only (Linux)
//   jitkc_test_worker cache       <kernels-dir>   the in-process artifact cache: hits, clear, emit bypass
//   jitkc_test_worker shared      <kernels-dir>   contexts with the same settings share one pool
//   jitkc_test_worker overhead    <kernels-dir>   start latency, round-trip overhead
//   jitkc_test_worker all         <kernels-dir>
//
//   jitkc_test_worker inprocess   <kernels-dir> <jobs.json> <out-dir>   (internal) in-process side of a comparison
//
// Links jitkc_compiler statically: the fault hook (worker::setThreadTestFault) is internal, and the
// in-process side of the equivalence and overhead tests is the compiler library's LocalCompiler.
// Portable: process handling goes through test_platform.h (POSIX and Windows branches).
#include "api_internal.h"
#include "codegen/backend.h"
#include "codegen/toolchain.h"
#include "core/local_compiler.h"
#include "jitkc/jitkc.h"
#include "worker/client.h"
#include "worker/process.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "test_platform.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace tp = jitkc_test_platform;
using Clock = std::chrono::steady_clock;
using json = nlohmann::json;

namespace
{

int gFailures = 0;
#define CHECK(cond, ...)                                                  \
    do                                                                    \
    {                                                                     \
        if(!(cond))                                                       \
        {                                                                 \
            ++gFailures;                                                  \
            std::printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                     \
            std::printf("\n");                                            \
        }                                                                 \
    } while(0)

std::string gKernels;
fs::path gBuildDir;

// ---- log capture -----------------------------------------------------------------------------

std::mutex gLogMutex;
std::vector<std::string> gLog;
void logSink(int level, const char* msg, void*)
{
    std::lock_guard<std::mutex> l(gLogMutex);
    gLog.push_back(std::to_string(level) + " " + msg);
}
std::vector<std::string> takeLog()
{
    std::lock_guard<std::mutex> l(gLogMutex);
    std::vector<std::string> v;
    v.swap(gLog);
    return v;
}

// ---- helpers -----------------------------------------------------------------------------------

std::string readText(const fs::path& p)
{
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

struct CtxOpts
{
    bool local = false; // compile in this process (the LocalCompiler jitkc uses), not in a worker
    std::string workerPath;
    uint32_t pool = 0, deadlineMs = 0;
    uint64_t memoryCap = 0;
};

jitkc_context* makeCtx(const CtxOpts& o)
{
    jitkc_context_options co{};
    co.struct_size = sizeof(co);
    co.worker_pool_size = o.pool;
    co.worker_deadline_ms = o.deadlineMs;
    co.worker_memory_cap_bytes = o.memoryCap;
    co.worker_path = o.workerPath.empty() ? nullptr : o.workerPath.c_str();
    jitkc_context* c = nullptr;
    if((o.local ? jitkc::api::contextCreate(&co, jitkc::localCompiler(), &c)
                : jitkc_context_create(&co, &c))
       != JITKC_OK)
    {
        std::printf("jitkc_context_create failed\n");
        std::exit(2);
    }
    return c;
}

json stats(jitkc_context* c)
{
    return json::parse(jitkc_context_worker_stats_json(c));
}

struct Res
{
    jitkc_status st = JITKC_OK;
    std::vector<uint8_t> co;
    std::string key, md, diag, texts; // texts: emitted BIR + LLVM + ISA
    jitkc_failure failure = JITKC_FAILURE_NONE;
    bool cached = false;
    double ms = 0;
};

// Compiles a descriptor file (or, with `extra`, its text plus a trailing Lua comment: same kernel,
// another content key).
Res compileDesc(jitkc_context* ctx,
                const std::string& desc,
                const std::string& target,
                const std::string& extra = "",
                const std::string& knobsJson = "",
                uint32_t emit = 0)
{
    Res r;
    jitkc_kernel* k = nullptr;
    jitkc_diag* d = nullptr;
    if(extra.empty())
        r.st = jitkc_kernel_load_file(ctx, desc.c_str(), &k, &d);
    else
    {
        std::string dj = readText(desc);
        json dd = json::parse(dj);
        std::string kt = readText(fs::path(desc).parent_path() / dd["kernel"].get<std::string>())
                         + "\n-- " + extra + "\n";
        r.st = jitkc_kernel_load(ctx, dj.c_str(), kt.c_str(), &k, &d);
    }
    if(r.st != JITKC_OK)
    {
        r.diag = d ? jitkc_diag_message(d) : "";
        jitkc_diag_destroy(d);
        return r;
    }
    jitkc_knobs* kn = nullptr;
    jitkc_knobs_create(k, &kn);
    if(!knobsJson.empty())
        jitkc_knobs_set_json(kn, knobsJson.c_str(), nullptr);
    jitkc_compile_options opts{sizeof(opts), emit, nullptr};
    jitkc_artifact* a = nullptr;
    const auto t0 = Clock::now();
    r.st = jitkc_compile(ctx, k, kn, target.c_str(), &opts, &a, &d);
    r.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if(r.st == JITKC_OK)
    {
        const void* p = nullptr;
        size_t n = 0;
        jitkc_artifact_code_object(a, &p, &n);
        r.co.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        r.key = jitkc_artifact_key(a);
        r.md = jitkc_artifact_metadata_json(a);
        for(const char* w : {"bir", "llvm", "isa"})
            if(const char* t = jitkc_artifact_text(a, w))
                r.texts += std::string(w) + ":" + t + "\n";
        jitkc_artifact_destroy(a);
    }
    else
    {
        r.diag = d ? jitkc_diag_message(d) : "";
        r.failure = jitkc_diag_failure(d);
        r.cached = jitkc_diag_cached(d) != 0;
        jitkc_diag_destroy(d);
    }
    jitkc_knobs_destroy(kn);
    jitkc_kernel_destroy(k);
    return r;
}

std::vector<std::string> descriptors(const std::string& dir)
{
    std::vector<std::string> out;
    for(const auto& e : fs::recursive_directory_iterator(dir))
        if(e.is_regular_file() && e.path().string().size() > 10
           && e.path().string().ends_with(".jitkcd.json"))
            out.push_back(e.path().string());
    std::sort(out.begin(), out.end());
    return out;
}

std::string desc(const char* rel)
{
    return gKernels + "/" + rel;
}

// ---- faults ----------------------------------------------------------------------------------

struct FaultCase
{
    const char* name;
    jitkc_status status;
    jitkc_failure failure;
    const char* diagHas;
};

int testFaults()
{
    std::printf("== faults\n");
    tp::setEnv("JITKC_WORKER_TEST_FAULTS", "1");
    jitkc_set_log_callback(logSink, nullptr);
    CtxOpts o;
    o.workerPath = (gBuildDir / tp::exeName("jitkc-worker-testfaults")).string();
    o.pool = 1;
    o.deadlineMs = 4000;
    o.memoryCap = 1ull << 30;
    jitkc_context* ctx = makeCtx(o);
    const std::string va = desc("vadd/vadd.jitkcd.json"), rms = desc("rownorm/rownorm.jitkcd.json");

    // Warm: one worker up and healthy.
    Res warm = compileDesc(ctx, va, "gfx1151");
    CHECK(warm.st == JITKC_OK, "warm-up compile: %s", warm.diag.c_str());

#if defined(_WIN32)
    // How the host words a crash (src/worker/process.cpp): an NTSTATUS exception code; abort() exits with 3.
    const char* const kSegv = "exception 0xc0000005";
    const char* const kAbort = "exit code 3";
#else
    const char* const kSegv = "signal 11";
    const char* const kAbort = "signal 6";
#endif
    const FaultCase cases[] = {
        {"segv", JITKC_ERROR_WORKER, JITKC_FAILURE_CRASH, kSegv},
        {"segv-unrecovered", JITKC_ERROR_WORKER, JITKC_FAILURE_CRASH, kSegv},
        {"abort", JITKC_ERROR_WORKER, JITKC_FAILURE_ABORT, kAbort},
        {"abort-unrecovered", JITKC_ERROR_WORKER, JITKC_FAILURE_ABORT, kAbort},
        {"hang", JITKC_ERROR_WORKER, JITKC_FAILURE_TIMEOUT, "no result within 4000 ms"},
        {"memory", JITKC_ERROR_WORKER, JITKC_FAILURE_MEMORY, "out of memory"},
        {"llvm-fatal",
         JITKC_ERROR_COMPILE,
         JITKC_FAILURE_LLVM_FATAL,
         "LLVM rejected the kernel with a fatal error: Cannot select"},
        {"lld-fatal",
         JITKC_ERROR_COMPILE,
         JITKC_FAILURE_LLD,
         "section header table goes past the end of the file"},
        {"exit", JITKC_ERROR_WORKER, JITKC_FAILURE_CRASH, "exit code 1"},
        {"bad-magic", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "bad frame magic"},
        {"oversize", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "exceeds the bound"},
        {"truncated", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "truncated"},
        {"bad-field", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "exceeds the 1 bytes left"},
        {"bad-checksum", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "checksum mismatch"},
        {"wrong-key", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "is not the request's key"},
        {"deep-json", JITKC_ERROR_WORKER, JITKC_FAILURE_PROTOCOL, "nests deeper than 64 levels"},
    };
    std::printf("  %-18s %-8s %-11s %-6s %-7s %-9s %s\n",
                "fault",
                "ms",
                "class",
                "logged",
                "neg$",
                "next-ok",
                "diagnostic");
    for(const FaultCase& c : cases)
    {
        jitkc::worker::TestFault f;
        if(!jitkc::worker::parseTestFault(c.name, f))
        {
            CHECK(false, "unknown fault %s", c.name);
            continue;
        }
        takeLog();
        json before = stats(ctx);
        std::vector<uint64_t> pidsBefore = before["pids"].get<std::vector<uint64_t>>();

        jitkc::worker::setThreadTestFault(f);
        Res r = compileDesc(ctx, va, "gfx1151", std::string("fault ") + c.name);
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::None);
        CHECK(r.st == c.status,
              "%s: status %d (%s), want %d",
              c.name,
              r.st,
              jitkc_status_string(r.st),
              c.status);
        CHECK(r.failure == c.failure,
              "%s: class %s, want %s",
              c.name,
              jitkc_failure_string(r.failure),
              jitkc_failure_string(c.failure));
        CHECK(r.diag.find(c.diagHas) != std::string::npos,
              "%s: diagnostic lacks '%s': %s",
              c.name,
              c.diagHas,
              r.diag.c_str());
        CHECK(!r.cached, "%s: first failure claims to be cached", c.name);

        // Logged, once, with the class.
        std::vector<std::string> lines = takeLog();
        int classLines = 0;
        for(const std::string& l : lines)
            if(l.find(std::string(" ") + jitkc_failure_string(c.failure) + ":") != std::string::npos
               && l[0] == '1')
                ++classLines;
        CHECK(classLines == 1,
              "%s: %d warning lines naming the class (log has %zu lines)",
              c.name,
              classLines,
              lines.size());

        // Negative cache: the same key fails again at once, without a request to a worker.
        json mid = stats(ctx);
        Res again = compileDesc(ctx, va, "gfx1151", std::string("fault ") + c.name);
        json after = stats(ctx);
        CHECK(again.st == c.status && again.failure == c.failure && again.cached
                  && again.diag == r.diag,
              "%s: negative cache: status %d class %s cached %d",
              c.name,
              again.st,
              jitkc_failure_string(again.failure),
              again.cached);
        CHECK(
            after["requests"] == mid["requests"], "%s: negative-cache hit sent a request", c.name);

        // The next compile succeeds, on a new worker.
        Res next = compileDesc(ctx, rms, "gfx1151", std::string("after ") + c.name);
        json end = stats(ctx);
        std::vector<uint64_t> pidsAfter = end["pids"].get<std::vector<uint64_t>>();
        bool restarted = end["spawns"].get<uint64_t>() == before["spawns"].get<uint64_t>() + 1
                         && pidsAfter.size() == 1
                         && (pidsBefore.empty() || pidsAfter[0] != pidsBefore[0]);
        CHECK(next.st == JITKC_OK, "%s: next compile: %s", c.name, next.diag.c_str());
        CHECK(restarted,
              "%s: worker not replaced (spawns %s -> %s)",
              c.name,
              before["spawns"].dump().c_str(),
              end["spawns"].dump().c_str());
        for(uint64_t p : pidsBefore)
            CHECK(tp::processGone(p),
                  "%s: old worker %llu still alive",
                  c.name,
                  static_cast<unsigned long long>(p));
        std::string d1 = r.diag.substr(0, r.diag.find('\n'));
        std::printf("  %-18s %-8.0f %-11s %-6s %-7s %-9s %.110s\n",
                    c.name,
                    r.ms,
                    jitkc_failure_string(r.failure),
                    classLines == 1 ? "yes" : "NO",
                    again.cached ? "yes" : "NO",
                    next.st == JITKC_OK && restarted ? "yes" : "NO",
                    d1.c_str());
    }
    jitkc_context_destroy(ctx);
    CHECK(tp::childProcesses().empty(), "worker processes left after the context was destroyed");
    jitkc_set_log_callback(nullptr, nullptr);
    tp::unsetEnv("JITKC_WORKER_TEST_FAULTS");
    return 0;
}

// The production worker, and the test worker without the env var, refuse fault requests.
int testGating()
{
    std::printf("== gating\n");
    jitkc_set_log_callback(logSink, nullptr);
    const std::string va = desc("vadd/vadd.jitkcd.json");
    for(int i = 0; i < 2; ++i)
    {
        CtxOpts o;
        o.workerPath
            = (gBuildDir / tp::exeName(i == 0 ? "jitkc-worker" : "jitkc-worker-testfaults"))
                  .string();
        tp::unsetEnv("JITKC_WORKER_TEST_FAULTS");
        jitkc_context* ctx = makeCtx(o);
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::Segv);
        Res r = compileDesc(ctx, va, "gfx1151", "gating " + std::to_string(i));
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::None);
        CHECK(r.st == JITKC_ERROR_WORKER && r.failure == JITKC_FAILURE_PROTOCOL
                  && r.diag.find("does not take fault-injection requests") != std::string::npos,
              "%s: %d %s %s",
              o.workerPath.c_str(),
              r.st,
              jitkc_failure_string(r.failure),
              r.diag.c_str());
        std::printf("  %-22s fault request -> %s: %s\n",
                    fs::path(o.workerPath).filename().string().c_str(),
                    jitkc_failure_string(r.failure),
                    r.diag.c_str());
        Res ok = compileDesc(ctx, va, "gfx1151");
        CHECK(ok.st == JITKC_OK, "after refusal: %s", ok.diag.c_str());
        jitkc_context_destroy(ctx);
    }
    takeLog();
    jitkc_set_log_callback(nullptr, nullptr);
    return 0;
}

// ---- in-process reference results --------------------------------------------------------------

struct Job
{
    std::string desc, target, extra;
    uint32_t emit = 0;
};

json resJson(const Res& r)
{
    return {{"st", static_cast<int>(r.st)},
            {"key", r.key},
            {"md", r.md},
            {"diag", r.diag},
            {"texts", r.texts},
            {"failure", static_cast<int>(r.failure)},
            {"cached", r.cached}};
}

Res resFrom(const json& j, const fs::path& co)
{
    Res r;
    r.st = static_cast<jitkc_status>(j["st"].get<int>());
    r.key = j["key"].get<std::string>();
    r.md = j["md"].get<std::string>();
    r.diag = j["diag"].get<std::string>();
    r.texts = j["texts"].get<std::string>();
    r.failure = static_cast<jitkc_failure>(j["failure"].get<int>());
    r.cached = j["cached"].get<bool>();
    std::string bytes = readText(co);
    r.co.assign(bytes.begin(), bytes.end());
    return r;
}

// `jitkc_test_worker inprocess`: compiles jobs.json's jobs in order in this process and writes
// out-dir/results.json (+ <i>.co). Stops after a compile that applied LLVM options, as the compile worker
// exits after one: the parent starts a new process for the remaining jobs.
int inProcessChild(const std::string& jobsPath, const fs::path& outDir)
{
    json jobs = json::parse(readText(jobsPath)), results = json::array();
    jitkc_context* ip = makeCtx({true});
    for(const json& j : jobs)
    {
        jitkc_negative_cache_clear();
        Res r = compileDesc(ip,
                            j["desc"].get<std::string>(),
                            j["target"].get<std::string>(),
                            j["extra"].get<std::string>(),
                            "",
                            j["emit"].get<uint32_t>());
        std::ofstream(outDir / (std::to_string(results.size()) + ".co"), std::ios::binary)
            .write(reinterpret_cast<const char*>(r.co.data()),
                   static_cast<std::streamsize>(r.co.size()));
        results.push_back(resJson(r));
        if(!jitkc::codegen::backend::optionsRefusal().empty())
            break;
    }
    jitkc_context_destroy(ip);
    std::ofstream(outDir / "results.json") << results.dump();
    return 0;
}

// The in-process (LocalCompiler) results of `jobs`, in order, each compile after a negative-cache clear.
// An in-process compile refuses to start while LLVM options an earlier compile applied (jitkc.llvm_option)
// may still be in effect. When comgr runs on this process's LLVM, every link resets them and one process
// does every job. When comgr carries its own copy of LLVM (Windows; Linux SDKs whose comgr links LLVM
// statically), nothing resets them: the jobs run in child processes (`inprocess`), each of which ends after
// a compile that applied options.
std::vector<Res> inProcessResults(const std::vector<Job>& jobs)
{
    std::vector<Res> out;
    if(jitkc::codegen::toolchain::comgrSharesLlvm())
    {
        jitkc_context* ip = makeCtx({true});
        for(const Job& j : jobs)
        {
            jitkc_negative_cache_clear();
            out.push_back(compileDesc(ip, j.desc, j.target, j.extra, "", j.emit));
        }
        jitkc_context_destroy(ip);
        return out;
    }
    const fs::path dir
        = fs::temp_directory_path()
          / ("jitkc-test-inprocess-" + std::to_string(Clock::now().time_since_epoch().count()));
    int children = 0;
    while(out.size() < jobs.size())
    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        json js = json::array();
        for(size_t i = out.size(); i < jobs.size(); ++i)
            js.push_back({{"desc", jobs[i].desc},
                          {"target", jobs[i].target},
                          {"extra", jobs[i].extra},
                          {"emit", jobs[i].emit}});
        std::ofstream(dir / "jobs.json") << js.dump();
        std::string cmd = "\"" + tp::selfExe().string() + "\" inprocess \"" + gKernels + "\" \""
                          + (dir / "jobs.json").string() + "\" \"" + dir.string() + "\"";
#if defined(_WIN32)
        cmd = "\"" + cmd + "\""; // cmd.exe strips one pair of outer quotes
#endif
        ++children;
        int rc = std::system(cmd.c_str());
        json rs = fs::exists(dir / "results.json") ? json::parse(readText(dir / "results.json"))
                                                   : json::array();
        CHECK(
            rc == 0 && !rs.empty(), "in-process child failed (rc %d, %zu results)", rc, rs.size());
        if(rc != 0 || rs.empty())
            break;
        for(size_t i = 0; i < rs.size(); ++i)
            out.push_back(resFrom(rs[i], dir / (std::to_string(i) + ".co")));
    }
    fs::remove_all(dir);
    std::printf(
        "  in-process side: %zu compiles in %d child process(es) (comgr has its own LLVM)\n",
        out.size(),
        children);
    return out;
}

// ---- equivalence -------------------------------------------------------------------------------

int testEquivalence(const std::vector<std::string>& targets)
{
    std::printf("== equivalence (%zu targets)\n", targets.size());
    // The in-process side first (every object, then the emitted texts on the first target).
    std::vector<Job> jobs;
    for(const std::string& d : descriptors(gKernels))
        for(const std::string& t : targets)
            jobs.push_back({d, t, "", 0});
    const size_t nObjects = jobs.size();
    for(const std::string& d : descriptors(gKernels))
        jobs.push_back({d, targets[0], "", JITKC_EMIT_BIR | JITKC_EMIT_LLVM | JITKC_EMIT_ISA});
    const std::vector<Res> local = inProcessResults(jobs);
    if(local.size() != jobs.size())
        return 0;
    CtxOpts wo;
    wo.pool = 1;
    jitkc_context* wk = makeCtx(wo);
    int objects = 0, declines = 0, bad = 0;
    std::map<std::string, int> perTarget;
    size_t next = 0;
    for(const std::string& d : descriptors(gKernels))
        for(const std::string& t : targets)
        {
            const Res& a = local[next++];
            jitkc_negative_cache_clear();
            Res b = compileDesc(wk, d, t);
            bool same = a.st == b.st && a.co == b.co && a.key == b.key && a.md == b.md
                        && a.diag == b.diag;
            if(!same)
            {
                ++bad;
                std::printf("  DIFF %s %s: status %d/%d bytes %zu/%zu key %s/%s\n    in-process: "
                            "%.200s\n    worker:     %.200s\n",
                            fs::path(d).filename().string().c_str(),
                            t.c_str(),
                            a.st,
                            b.st,
                            a.co.size(),
                            b.co.size(),
                            a.key.c_str(),
                            b.key.c_str(),
                            a.diag.c_str(),
                            b.diag.c_str());
            }
            else if(a.st == JITKC_OK)
            {
                ++objects;
                ++perTarget[t];
            }
            else
                ++declines;
        }
    // Emitted text too (BIR, optimized LLVM IR, ISA), on the first target.
    int texts = 0, textDiffs = 0;
    next = nObjects;
    for(const std::string& d : descriptors(gKernels))
    {
        const Res& a = local[next++];
        jitkc_negative_cache_clear();
        Res b = compileDesc(
            wk, d, targets[0], "", "", JITKC_EMIT_BIR | JITKC_EMIT_LLVM | JITKC_EMIT_ISA);
        if(a.st != b.st || a.texts != b.texts || a.co != b.co)
        {
            ++textDiffs;
            std::printf(
                "  TEXT DIFF %s %s\n", fs::path(d).filename().string().c_str(), targets[0].c_str());
        }
        else if(a.st == JITKC_OK)
            ++texts;
    }
    std::printf("  emitted BIR + LLVM + ISA on %s: %d identical, %d differences\n",
                targets[0].c_str(),
                texts,
                textDiffs);
    CHECK(textDiffs == 0, "%d emitted-text differences", textDiffs);
    json s = stats(wk);
    jitkc_context_destroy(wk);
    std::printf("  %d code objects byte-identical (", objects);
    for(const auto& [t, n] : perTarget)
        std::printf("%s %d; ", t.c_str(), n);
    std::printf("), %d declines identical (status + diagnostic), %d differences; worker requests "
                "%s, spawns %s (retired after LLVM options %s)\n",
                declines,
                bad,
                s["requests"].dump().c_str(),
                s["spawns"].dump().c_str(),
                s["retired"].dump().c_str());
    CHECK(bad == 0, "%d worker/in-process differences", bad);
    // A worker exits by design after a compile that set LLVM options (jitkc.llvm_option); no other restart.
    // (A worker retired by the last compile is not replaced, hence <=.)
    CHECK(s["spawns"].get<uint64_t>() <= 1 + s["retired"].get<uint64_t>(),
          "the worker restarted during equivalence (%s spawns, %s retired)",
          s["spawns"].dump().c_str(),
          s["retired"].dump().c_str());
    return 0;
}

// ---- concurrency -------------------------------------------------------------------------------

int testConcurrency(int threads, int rounds)
{
    std::printf("== concurrency (%d threads x %d rounds, pool 2)\n", threads, rounds);
    std::vector<Job> jobs;
    for(const std::string& d : descriptors(gKernels))
    {
        // The long-compile kernel dominates the run time; one target keeps it short.
        jobs.push_back({d, "gfx1151", "", 0});
        if(d.find("unrolled") == std::string::npos)
            jobs.push_back({d, "gfx942", "", 0});
    }
    jobs.push_back({desc("vadd/vadd.jitkcd.json"),
                    "gfx1151",
                    "x\nerror('boom')",
                    0}); // fails in Lua: Generate
    const std::vector<Res> want = inProcessResults(jobs);
    if(want.size() != jobs.size())
        return 0;
    jitkc_negative_cache_clear();

    CtxOpts wo;
    wo.pool = 2;
    jitkc_context* wk = makeCtx(wo);
    std::atomic<int> mismatches{0}, done{0};
    std::atomic<size_t> maxPids{0};
    std::atomic<bool> stop{false};
    std::thread monitor([&] {
        while(!stop)
        {
            size_t n = tp::childProcesses().size();
            size_t cur = maxPids.load();
            while(n > cur && !maxPids.compare_exchange_weak(cur, n))
            {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    const auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for(int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for(int r = 0; r < rounds; ++r)
                for(size_t j = 0; j < jobs.size(); ++j)
                {
                    size_t i = (j + static_cast<size_t>(t) * 7 + static_cast<size_t>(r) * 3)
                               % jobs.size();
                    if((j + static_cast<size_t>(t)) % 2 == 0)
                        jitkc_artifact_cache_clear(); // mostly worker compiles; the rest race the cache
                    Res got = compileDesc(wk, jobs[i].desc, jobs[i].target, jobs[i].extra);
                    const Res& w = want[i];
                    if(got.st != w.st || got.co != w.co || got.key != w.key || got.md != w.md
                       || got.diag != w.diag)
                    {
                        ++mismatches;
                        std::printf("  MISMATCH %s %s: %d vs %d %s\n",
                                    fs::path(jobs[i].desc).filename().string().c_str(),
                                    jobs[i].target.c_str(),
                                    got.st,
                                    w.st,
                                    got.diag.c_str());
                    }
                    ++done;
                }
        });
    for(auto& th : pool)
        th.join();
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    json s = stats(wk);
    jitkc_context_destroy(wk);
    stop = true;
    monitor.join();
    // Children are reaped by jitkc_context_destroy; nothing may be left, zombies included.
    std::vector<uint64_t> left = tp::childProcesses();
    std::printf("  %d compiles in %.1f s, %d mismatches; spawns %s, requests %s, negative hits %s, "
                "max live children %zu, "
                "children after destroy %zu\n",
                done.load(),
                sec,
                mismatches.load(),
                s["spawns"].dump().c_str(),
                s["requests"].dump().c_str(),
                s["negative_hits"].dump().c_str(),
                maxPids.load(),
                left.size());
    CHECK(mismatches == 0, "%d mismatches", mismatches.load());
    // Beyond the pool's two, only workers retired after a compile that set LLVM options are replaced (one
    // retired near the end may not be).
    CHECK(s["spawns"].get<uint64_t>() <= 2 + s["retired"].get<uint64_t>(),
          "pool of 2 spawned %s workers (%s retired)",
          s["spawns"].dump().c_str(),
          s["retired"].dump().c_str());
    CHECK(maxPids.load() <= 2, "%zu live workers at once", maxPids.load());
    CHECK(left.empty(), "%zu child processes leaked", left.size());
    return 0;
}

// Contexts with the same settings share one pool: four contexts, four threads, at most two workers.
int testShared()
{
    std::printf("== shared pool\n");
    std::vector<jitkc_context*> ctxs;
    for(int i = 0; i < 4; ++i)
        ctxs.push_back(makeCtx({}));
    std::atomic<size_t> maxChildren{0};
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    for(int i = 0; i < 4; ++i)
        ts.emplace_back([&, i] {
            for(const char* d : {"rownorm/rownorm.jitkcd.json",
                                 "vadd/vadd.jitkcd.json",
                                 "rowsoftmax/rowsoftmax.jitkcd.json"})
            {
                // Emitted BIR: past the in-process artifact cache, so every call is a worker request.
                Res r = compileDesc(ctxs[i], desc(d), "gfx1151", "", "", JITKC_EMIT_BIR);
                bad += r.st != JITKC_OK;
                size_t n = tp::childProcesses().size(), cur = maxChildren.load();
                while(n > cur && !maxChildren.compare_exchange_weak(cur, n))
                {
                }
            }
        });
    for(auto& t : ts)
        t.join();
    json s = stats(ctxs[0]);
    std::printf("  4 contexts x 3 compiles: %d failures, spawns %s, requests %s (one pool), max "
                "live workers %zu\n",
                bad.load(),
                s["spawns"].dump().c_str(),
                s["requests"].dump().c_str(),
                maxChildren.load());
    CHECK(bad == 0 && s["requests"] == 12 && s["spawns"].get<int>() <= 2 && maxChildren.load() <= 2,
          "shared pool");
    for(jitkc_context* c : ctxs)
        jitkc_context_destroy(c);
    CHECK(tp::childProcesses().empty(), "workers left after the last context");
    return 0;
}

// ---- no worker: JIT unavailable ----------------------------------------------------------------

int testUnavailable()
{
    std::printf("== unavailable\n");
    jitkc_set_log_callback(logSink, nullptr);
    takeLog();
    tp::setEnv("JITKC_WORKER_PATH", "/nonexistent");
    const std::string va = desc("vadd/vadd.jitkcd.json"), rms = desc("rownorm/rownorm.jitkcd.json");
    jitkc_context* w = makeCtx({});
    Res r1 = compileDesc(w, va, "gfx1151");
    Res r2 = compileDesc(w, rms, "gfx1151");
    for(const Res* r : {&r1, &r2})
        CHECK(r->st == JITKC_ERROR_WORKER && r->failure == JITKC_FAILURE_SPAWN
                  && r->diag.find("JIT unavailable") != std::string::npos,
              "no worker: %d %s: %s",
              r->st,
              jitkc_failure_string(r->failure),
              r->diag.c_str());
    std::printf("  no worker: %s / %s: %s\n",
                jitkc_status_string(r1.st),
                jitkc_failure_string(r1.failure),
                r1.diag.c_str());
    json s = stats(w);
    CHECK(s["requests"] == 0 && s["spawn_failures"] == 2, "stats: %s", s.dump().c_str());
    std::vector<std::string> lines = takeLog();
    CHECK(lines.size() == 1, "%zu log lines, want 1 (once per pool)", lines.size());
    for(const std::string& l : lines)
        std::printf("  log: %s\n", l.c_str());
    jitkc_context_destroy(w);
    // Pre-codegen errors need no worker and keep their own diagnostics.
    jitkc_context* w2 = makeCtx({});
    Res r3 = compileDesc(w2, va, "gfx9999");
    CHECK(r3.st == JITKC_ERROR_UNSUPPORTED,
          "unknown target without a worker: %d %s",
          r3.st,
          r3.diag.c_str());
    jitkc_context_destroy(w2);
    takeLog();
    tp::unsetEnv("JITKC_WORKER_PATH");
    jitkc_set_log_callback(nullptr, nullptr);
    return 0;
}

// ---- in-process artifact cache ------------------------------------------------------------------

int testCache()
{
    std::printf("== cache\n");
    jitkc_artifact_cache_clear();
    jitkc_negative_cache_clear();
    const std::string rms = desc("rownorm/rownorm.jitkcd.json");
    jitkc_context* a = makeCtx({});
    Res r1 = compileDesc(a, rms, "gfx1151");
    Res r2 = compileDesc(a, rms, "gfx1151");
    json s1 = stats(a);
    jitkc_context* b = makeCtx({}); // another context, same process: the cache is process-wide
    Res r3 = compileDesc(b, rms, "gfx1151");
    Res r4 = compileDesc(
        b, rms, "gfx1151", "", "", JITKC_EMIT_ISA); // emitted text: compiled, not cached
    json s2 = stats(b);
    jitkc_artifact_cache_clear();
    Res r5 = compileDesc(b, rms, "gfx1151");
    json s3 = stats(b);
    std::printf("  context a: %s requests, %s cache hits (%.2f ms miss, %.2f ms hit); context b: "
                "%s hits; emit ISA -> request; "
                "after clear: %s requests\n",
                s1["requests"].dump().c_str(),
                s1["cache_hits"].dump().c_str(),
                r1.ms,
                r2.ms,
                s2["cache_hits"].dump().c_str(),
                s3["requests"].dump().c_str());
    for(const Res* r : {&r1, &r2, &r3, &r4, &r5})
        CHECK(r->st == JITKC_OK && r->co == r1.co && r->key == r1.key,
              "compile: %s",
              r->diag.c_str());
    CHECK(r2.md == r1.md && r3.md == r1.md && r5.md == r1.md, "cached metadata differs");
    CHECK(s1["requests"] == 1 && s1["cache_hits"] == 1, "context a: %s", s1.dump().c_str());
    CHECK(s2["cache_hits"] == 2 && s2["requests"] == 2, "context b: %s", s2.dump().c_str());
    CHECK(s3["requests"] == 3, "after clear: %s", s3.dump().c_str());
    jitkc_context_destroy(a);
    jitkc_context_destroy(b);
    return 0;
}

// ---- host death ------------------------------------------------------------------------------

// Child mode: compile (hang fault or a large real kernel) and report the worker pid on stdout.
int hostDeathChild(const std::string& mode)
{
    tp::setEnv("JITKC_WORKER_TEST_FAULTS", "1");
    CtxOpts o;
    o.workerPath = (gBuildDir / tp::exeName("jitkc-worker-testfaults")).string();
    o.pool = 1;
    jitkc_context* ctx = makeCtx(o);
    std::thread reporter([ctx] {
        for(;;)
        {
            json s = stats(ctx);
            if(!s["pids"].empty())
            {
                std::printf("WORKER %llu\n",
                            static_cast<unsigned long long>(s["pids"][0].get<uint64_t>()));
                std::fflush(stdout);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    if(mode == "hang")
    {
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::Hang);
        compileDesc(ctx, desc("vadd/vadd.jitkcd.json"), "gfx1151", "hostdeath");
    }
    else
        for(int i = 0; i < 1000; ++i) // real compiles, distinct keys, until killed
            // A long compile that sets no LLVM options, so the worker stays (a compile that sets options retires its worker).
            compileDesc(ctx,
                        desc("unrolled/unrolled.jitkcd.json"),
                        "gfx11-generic",
                        "hostdeath " + std::to_string(i),
                        R"({"steps":4096})");
    reporter.join();
    return 0;
}

int testHostDeath()
{
    std::printf("== hostdeath\n");
    for(const char* mode : {"hang", "real"})
    {
        tp::SelfChild host;
        std::string err;
        const bool started = host.start({"hostdeath-child", gKernels, mode}, err);
        CHECK(started, "spawn host child: %s", err.c_str());
        if(!started)
            return 1;
        std::string line = host.readLine();
        unsigned long long worker = 0;
        CHECK(std::sscanf(line.c_str(), "WORKER %llu", &worker) == 1,
              "child said '%s'",
              line.c_str());
        // Let the compile get going, then kill the host the hard way.
        std::this_thread::sleep_for(std::chrono::milliseconds(mode[0] == 'h' ? 300 : 600));
        CHECK(!tp::processGone(worker), "%s: worker gone before the host was killed", mode);
        const auto t0 = Clock::now();
        host.killAndReap();
        bool gone = false;
        while(Clock::now() - t0 < std::chrono::seconds(10))
        {
            if(tp::processGone(worker))
            {
                gone = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
#if defined(_WIN32)
        const char* how = "TerminateProcess";
#else
        const char* how = "SIGKILL";
#endif
        std::printf("  %-4s: host %llu killed (%s) mid-compile; worker %llu %s after %.1f ms\n",
                    mode,
                    static_cast<unsigned long long>(host.pid()),
                    how,
                    worker,
                    gone ? "exited" : "STILL ALIVE",
                    ms);
        CHECK(gone, "%s: worker %llu outlived its host", mode, worker);
        if(!gone)
            tp::killProcess(worker);
    }
    return 0;
}

// ---- fd inheritance ----------------------------------------------------------------------------

int testFds()
{
#if defined(_WIN32)
    std::printf("== fds\n");
    tp::LeakProbe probe; // opened before the worker starts
    jitkc_context* ctx = makeCtx({});
    Res r = compileDesc(ctx, desc("vadd/vadd.jitkcd.json"), "gfx1151");
    CHECK(r.st == JITKC_OK, "compile: %s", r.diag.c_str());
    json s = stats(ctx);
    std::string list;
    bool clean = false;
    CHECK(!s["pids"].empty(), "no worker running");
    if(!s["pids"].empty())
        clean = probe.workerClean(s["pids"][0].get<uint64_t>(), list);
    std::printf("  host leaked %s; worker: %s\n", probe.describe().c_str(), list.c_str());
    CHECK(clean, "worker holds descriptors / handles beyond stdio + lifeline: %s", list.c_str());
    jitkc_context_destroy(ctx);
    return 0;
#else
    std::printf("== fds\n");
    int leak = ::open("/dev/null", O_RDONLY); // deliberately without O_CLOEXEC
    int leak2 = ::dup(2);
    int leakSock[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, leakSock) == 0,
          "socketpair"); // inheritable sockets too
    jitkc_context* ctx = makeCtx({});
    Res r = compileDesc(ctx, desc("vadd/vadd.jitkcd.json"), "gfx1151");
    CHECK(r.st == JITKC_OK, "compile: %s", r.diag.c_str());
    json s = stats(ctx);
    std::map<int, std::string> fds;
    std::string list, cmdline;
    if(!s["pids"].empty())
    {
        const std::string proc = "/proc/" + std::to_string(s["pids"][0].get<uint64_t>());
        for(const auto& e : fs::directory_iterator(proc + "/fd"))
        {
            int fd = std::atoi(e.path().filename().c_str());
            std::error_code ec;
            fds[fd] = fs::read_symlink(e.path(), ec).string();
            list += std::to_string(fd) + "->" + fds[fd] + " ";
        }
        cmdline = readText(proc + "/cmdline");
        std::replace(cmdline.begin(), cmdline.end(), '\0', ' ');
    }
    std::error_code ec;
    const std::string hostErr = fs::read_symlink("/proc/self/fd/2", ec).string();
    std::printf("  host leaked fds %d, %d, %d, %d without O_CLOEXEC; worker fds: %s\n  worker "
                "command line: %s\n",
                leak,
                leak2,
                leakSock[0],
                leakSock[1],
                list.c_str(),
                cmdline.c_str());
    // Exactly stdio and the channel: stdin the null device, stdout and stderr the host's stderr, and
    // one socket, fd 3, named on the command line. No host descriptor, leaked or not, reaches it.
    std::set<int> numbers;
    int sockets = 0;
    for(const auto& [fd, target] : fds)
    {
        numbers.insert(fd);
        sockets += target.rfind("socket:", 0) == 0;
    }
    CHECK((numbers == std::set<int>{0, 1, 2, 3}),
          "worker holds fds beyond stdio + channel: %s",
          list.c_str());
    CHECK(fds[0] == "/dev/null", "worker stdin is %s, not /dev/null", fds[0].c_str());
    CHECK(fds[1] == hostErr && fds[2] == hostErr,
          "worker stdout %s / stderr %s, want the host's stderr %s",
          fds[1].c_str(),
          fds[2].c_str(),
          hostErr.c_str());
    CHECK(fds[3].rfind("socket:", 0) == 0 && sockets == 1,
          "worker fd 3 is %s; %d sockets (want the channel only)",
          fds[3].c_str(),
          sockets);
    CHECK(cmdline.find("--channel=3") != std::string::npos,
          "the channel is not named on the command line: %s",
          cmdline.c_str());
    jitkc_context_destroy(ctx);
    ::close(leak);
    ::close(leak2);
    ::close(leakSock[0]);
    ::close(leakSock[1]);
    return 0;
#endif
}

// ---- stray stdout ------------------------------------------------------------------------------

// A worker that writes junk to stdout (stdio text and raw bytes that look like a frame header), at
// startup and inside every compile, still answers every request intact on the same worker: stdout is
// not the channel.
int testJunk()
{
    std::printf("== junk\n");
    tp::setEnv("JITKC_WORKER_TEST_FAULTS", "1");
    tp::setEnv("JITKC_WORKER_TEST_STDOUT_JUNK", "1");
    CtxOpts o;
    o.workerPath = (gBuildDir / tp::exeName("jitkc-worker-testfaults")).string();
    o.pool = 1;
    o.deadlineMs = 60000;
    jitkc_context* ctx = makeCtx(o);
    const char* kernels[] = {"vadd/vadd.jitkcd.json",
                             "rownorm/rownorm.jitkcd.json",
                             "gemm_blocks/gemm_blocks.jitkcd.json"};
    int ok = 0;
    for(const char* k : kernels)
    {
        // The reference: the same request without the fault (a compile through the same worker).
        Res want = compileDesc(ctx, desc(k), "gfx1151", "junk");
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::StdoutJunk);
        Res got = compileDesc(
            ctx, desc(k), "gfx1151", "junk"); // a fault request bypasses the artifact cache
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::None);
        const bool same = want.st == JITKC_OK && got.st == JITKC_OK && got.co == want.co
                          && got.key == want.key && got.md == want.md;
        CHECK(same,
              "%s: junk on stdout changed the result: status %d/%d, %zu/%zu bytes: %s",
              k,
              want.st,
              got.st,
              want.co.size(),
              got.co.size(),
              got.diag.c_str());
        ok += same;
    }
    json s = stats(ctx);
    std::printf("  %d of %zu compiles identical with junk on the worker's stdout; spawns %s, "
                "requests %s, failures %s\n",
                ok,
                sizeof(kernels) / sizeof(kernels[0]),
                s["spawns"].dump().c_str(),
                s["requests"].dump().c_str(),
                s["failures"].dump().c_str());
    CHECK(s["spawns"] == 1 && s["failures"] == 0 && s["requests"] == 6,
          "worker replaced or failed: %s",
          s.dump().c_str());
    jitkc_context_destroy(ctx);
    tp::unsetEnv("JITKC_WORKER_TEST_STDOUT_JUNK");
    tp::unsetEnv("JITKC_WORKER_TEST_FAULTS");
    return 0;
}

// ---- environment -------------------------------------------------------------------------------

#if !defined(_WIN32)
std::map<std::string, std::string> workerEnv(jitkc_context* ctx)
{
    std::map<std::string, std::string> env;
    json s = stats(ctx);
    if(s["pids"].empty())
        return env;
    std::string raw
        = readText("/proc/" + std::to_string(s["pids"][0].get<uint64_t>()) + "/environ");
    size_t start = 0;
    while(start < raw.size())
    {
        size_t end = raw.find('\0', start);
        if(end == std::string::npos)
            end = raw.size();
        std::string e = raw.substr(start, end - start);
        size_t eq = e.find('=');
        if(eq != std::string::npos)
            env[e.substr(0, eq)] = e.substr(eq + 1);
        start = end + 1;
    }
    return env;
}

// The worker gets a controlled environment: essentials and JITKC_* pass, the rest (LD_LIBRARY_PATH,
// LD_PRELOAD, anything else) does not, unless JITKC_WORKER_ENV_PASS names it.
int testEnv()
{
    std::printf("== env\n");
    ::setenv("JITKC_TEST_ENV_MARK", "kept", 1);
    ::setenv("JITKC_TEST_SECRET_OTHER", "x", 1);
    ::setenv("SOME_HOST_SETTING", "host-only", 1);
    ::setenv("LD_LIBRARY_PATH", "/nonexistent/jitkc-test-lib", 1);
    ::setenv("AMD_COMGR_SAVE_TEMPS", "1", 1);
    const std::string va = desc("vadd/vadd.jitkcd.json");
    for(int pass = 0; pass < 2; ++pass)
    {
        if(pass == 1)
            ::setenv("JITKC_WORKER_ENV_PASS", "SOME_HOST_SETTING", 1);
        jitkc_context* ctx = makeCtx({});
        Res r = compileDesc(ctx, va, "gfx1151", "env " + std::to_string(pass), "", JITKC_EMIT_BIR);
        CHECK(r.st == JITKC_OK, "compile: %s", r.diag.c_str());
        std::map<std::string, std::string> env = workerEnv(ctx);
        std::string names;
        for(const auto& [n, v] : env)
            names += n + " ";
        std::printf("  %s: worker environment: %s\n",
                    pass ? "JITKC_WORKER_ENV_PASS=SOME_HOST_SETTING" : "default",
                    names.c_str());
        CHECK(!env.empty(), "no worker environment read");
        CHECK(env["JITKC_TEST_ENV_MARK"] == "kept", "JITKC_* not passed");
        // No PATH on POSIX: the worker starts no programs, and comgr's link would search it on every link.
        CHECK(!env.count("PATH"), "PATH reached the worker");
        CHECK(env["AMD_COMGR_CACHE"] == "0", "AMD_COMGR_CACHE is not 0 in the worker");
        CHECK(!env.count("LD_LIBRARY_PATH"), "LD_LIBRARY_PATH reached the worker");
        CHECK(!env.count("AMD_COMGR_SAVE_TEMPS"), "AMD_COMGR_* reached the worker");
        CHECK(env.count("SOME_HOST_SETTING") == (pass == 1 ? 1u : 0u),
              "SOME_HOST_SETTING %s the worker",
              pass ? "did not reach" : "reached");
        for(const auto& [n, v] : env)
        {
            const bool essential
                = n == "PATH" || n == "HOME" || n == "TMPDIR" || n == "TMP" || n == "TEMP"
                  || n == "LANG" || n == "LANGUAGE" || n == "TZ" || n == "USER" || n == "LOGNAME"
                  || n == "ROCM_PATH" || n == "HIP_PATH" || n.rfind("LC_", 0) == 0
                  || n.rfind("JITKC_", 0) == 0 || (pass == 1 && n == "SOME_HOST_SETTING")
                  || n == "AMD_COMGR_CACHE";
            CHECK(essential, "unexpected variable in the worker environment: %s", n.c_str());
        }
        jitkc_context_destroy(ctx);
    }
    for(const char* v : {"JITKC_TEST_ENV_MARK",
                         "JITKC_TEST_SECRET_OTHER",
                         "SOME_HOST_SETTING",
                         "LD_LIBRARY_PATH",
                         "AMD_COMGR_SAVE_TEMPS",
                         "JITKC_WORKER_ENV_PASS"})
        ::unsetenv(v);
    return 0;
}
#else
int testEnv()
{
    std::printf("== env\n  skipped: Linux-only (reads the worker's /proc/<pid>/environ)\n");
    return 0;
}
#endif

// ---- overhead --------------------------------------------------------------------------------

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

int testOverhead()
{
    std::printf("== overhead (medians)\n");
    const std::string va = desc("vadd/vadd.jitkcd.json");
    // Worker start: spawn -> hello, a fresh pool each time.
    std::vector<double> starts, firstCompile;
    for(int i = 0; i < 9; ++i)
    {
        jitkc_context* c = makeCtx({});
        Res r = compileDesc(c, va, "gfx1151");
        starts.push_back(stats(c)["last_startup_us"].get<double>() / 1000.0);
        firstCompile.push_back(r.ms);
        jitkc_context_destroy(c);
    }
    std::printf("  worker start (spawn -> hello): %.1f ms (min %.1f, max %.1f); first vadd through "
                "a fresh pool: %.1f ms\n",
                median(starts),
                *std::min_element(starts.begin(), starts.end()),
                *std::max_element(starts.begin(), starts.end()),
                median(firstCompile));

    struct K
    {
        const char* label;
        std::string desc, target, knobs;
        int reps;
    };
    const K ks[] = {{"rownorm gfx1151", desc("rownorm/rownorm.jitkcd.json"), "gfx1151", "", 9},
                    {"unrolled steps=4096 gfx11-generic",
                     desc("unrolled/unrolled.jitkcd.json"),
                     "gfx11-generic",
                     R"({"steps":4096})",
                     5}};
    jitkc_context* ip = makeCtx({true});
    CtxOpts wo;
    wo.pool = 1;
    jitkc_context* wk = makeCtx(wo);
    compileDesc(wk, va, "gfx1151"); // worker up
    for(const K& k : ks)
    {
        // Alternate the modes so load changes hit both; the artifact cache is cleared, so every call compiles.
        std::vector<double> tip, twk, tin;
        for(int i = 0; i < k.reps; ++i)
        {
            Res a = compileDesc(ip, k.desc, k.target, "", k.knobs);
            json s0 = stats(wk);
            jitkc_artifact_cache_clear();
            Res b = compileDesc(wk, k.desc, k.target, "", k.knobs);
            json s1 = stats(wk);
            CHECK(a.st == JITKC_OK && b.st == JITKC_OK && a.co == b.co,
                  "%s: %s / %s",
                  k.label,
                  a.diag.c_str(),
                  b.diag.c_str());
            tip.push_back(a.ms);
            twk.push_back(b.ms);
            tin.push_back((s1["worker_us"].get<double>() - s0["worker_us"].get<double>()) / 1000.0);
        }
        std::printf("  %-40s in-process %.2f ms | worker round trip %.2f ms (compile inside the "
                    "worker %.2f ms) | overhead %+.2f ms "
                    "(%+.1f%%), transport %.2f ms\n",
                    k.label,
                    median(tip),
                    median(twk),
                    median(tin),
                    median(twk) - median(tip),
                    100.0 * (median(twk) - median(tip)) / median(tip),
                    median(twk) - median(tin));
    }
    jitkc_context_destroy(wk);
    jitkc_context_destroy(ip);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 3)
    {
        std::fprintf(stderr,
                     "usage: jitkc_test_worker "
                     "{faults|gating|equivalence|concurrency|unavailable|hostdeath|fds|junk|env|"
                     "cache|shared|overhead|all} "
                     "<kernels-dir> [args]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    gKernels = argv[2];
    gBuildDir = tp::selfExe().parent_path();
    // The tests choose their worker settings themselves.
    for(const char* v : {"JITKC_WORKER_PATH",
                         "JITKC_WORKER_POOL",
                         "JITKC_WORKER_DEADLINE_MS",
                         "JITKC_WORKER_MEMORY_MB"})
        tp::unsetEnv(v);
    if(cmd == "inprocess" && argc == 5)
        return inProcessChild(argv[3], argv[4]);
    if(cmd == "hostdeath-child")
        return hostDeathChild(argc > 3 ? argv[3] : "hang");
    const bool all = cmd == "all";
    if(all || cmd == "faults")
        testFaults();
    if(all || cmd == "gating")
        testGating();
    if(all || cmd == "unavailable")
        testUnavailable();
    if(all || cmd == "fds")
        testFds();
    if(all || cmd == "junk")
        testJunk();
    if(all || cmd == "env")
        testEnv();
    if(all || cmd == "cache")
        testCache();
    if(all || cmd == "shared")
        testShared();
    if(all || cmd == "hostdeath")
        testHostDeath();
    if(all || cmd == "equivalence")
    {
        std::vector<std::string> targets;
        for(int i = 3; i < argc; ++i)
            targets.push_back(argv[i]);
        if(targets.empty())
            targets = {"gfx1151", "gfx11-generic", "gfx942", "gfx950"};
        testEquivalence(targets);
    }
    if(all || cmd == "concurrency")
        testConcurrency(argc > 3 && !all ? std::atoi(argv[3]) : 8,
                        argc > 4 && !all ? std::atoi(argv[4]) : 2);
    if(all || cmd == "overhead")
        testOverhead();
    std::printf("%s: %d failure(s)\n", cmd.c_str(), gFailures);
    return gFailures == 0 ? 0 : 1;
}
