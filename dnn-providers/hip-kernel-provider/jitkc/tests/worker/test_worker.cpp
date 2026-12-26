// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Compile-worker tests. CPU only; every compile goes through the C API.
//
//   jitkc_test_worker api_checks  <kernels-dir>   C API checks on a compiled artifact (digest on load)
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
//   jitkc_test_worker secure_env  <kernels-dir>   environment inputs: ignored in secure execution, limit overrides bounded
//   jitkc_test_worker cache       <kernels-dir>   the in-process artifact cache: hits, clear, emit bypass
//   jitkc_test_worker shared      <kernels-dir>   contexts with the same settings share one pool
//   jitkc_test_worker dll_dirs    <kernels-dir>   Windows DLL directory resolution: priority, relocated installs, no CWD leak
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
#include "core/compiler.h"
#include "core/env.h"
#include "core/input_limits.h"
#include "core/intrinsics.h"
#include "core/local_compiler.h"
#include "core/sanitizers.h"
#include "core/secure_env.h"
#include "desc/knob_space.h"
#include "jitkc/jitkc.h"
#include "runtime/hip_runtime.h"
#include "worker/client.h"
#include "worker/process.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "test_platform.h"

#if !defined(_WIN32)
#include <csignal>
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
        const bool checkPassed = static_cast<bool>(cond);                 \
        if(!checkPassed)                                                  \
        {                                                                 \
            ++gFailures;                                                  \
            std::printf("  FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                     \
            std::printf("\n");                                            \
        }                                                                 \
    } while(0)

std::string gKernels;
fs::path gBuildDir;
// The workers the suite starts: jitkc-worker (JITKC_WORKER_PATH when the suite starts, which run() then clears) and
// jitkc-worker-testfaults (JITKC_WORKER_TESTFAULTS_PATH); each defaults to this executable's directory. A host build
// may put jitkc-worker beside its own library, not beside this program.
std::string gWorker;
std::string gFaultsWorker;

// ---- log capture -----------------------------------------------------------------------------

std::mutex gLogMutex;
std::vector<std::string> gLog;
void logSink(int level, const char* msg, void* /*user*/)
{
    const std::lock_guard<std::mutex> l(gLogMutex);
    gLog.push_back(std::to_string(level) + " " + msg);
}
std::vector<std::string> takeLog()
{
    const std::lock_guard<std::mutex> l(gLogMutex);
    std::vector<std::string> v;
    v.swap(gLog);
    return v;
}

// ---- helpers -----------------------------------------------------------------------------------

std::string readText(const fs::path& p)
{
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

struct CtxOpts
{
    bool local = false; // compile in this process (the LocalCompiler jitkc uses), not in a worker
    std::string workerPath;
    uint32_t pool = 0, deadlineMs = 0;
    uint64_t memoryCap = 0;
    std::string stdDir; // UTF-8; empty = the embedded std
};

jitkcContext_t* makeCtx(const CtxOpts& o)
{
    jitkcContextOptions_t co{};
    co.structSize = sizeof(co);
    co.workerPoolSize = o.pool;
    co.workerDeadlineMs = o.deadlineMs;
    co.workerMemoryCapBytes = o.memoryCap;
    // A worker context without a path of its own uses this build's jitkc-worker; the environment
    // (JITKC_WORKER_PATH, as testUnavailable sets it) still overrides it.
    const std::string& path = (o.workerPath.empty() && !o.local) ? gWorker : o.workerPath;
    co.workerPath = path.empty() ? nullptr : path.c_str();
    co.stdDir = o.stdDir.empty() ? nullptr : o.stdDir.c_str();
    jitkcContext_t* c = nullptr;
    if((o.local ? jitkc::api::contextCreate(&co, jitkc::localCompiler(), &c)
                : jitkcContextCreate(&co, &c))
       != JITKC_STATUS_SUCCESS)
    {
        std::printf("jitkcContextCreate failed\n");
        std::exit(2);
    }
    return c;
}

json stats(jitkcContext_t* c)
{
    return json::parse(jitkcContextWorkerStatsJson(c));
}

struct Res
{
    jitkcStatus_t st = JITKC_STATUS_SUCCESS;
    std::vector<uint8_t> co;
    std::string key, md, diag, texts; // texts: emitted BIR + LLVM + ISA
    jitkcFailure_t failure = JITKC_FAILURE_NONE;
    bool cached = false;
    double ms = 0;
};

// Compiles a descriptor file (or, with `extra`, its text plus a trailing jkl comment: same kernel,
// another content key).
Res compileDesc(jitkcContext_t* ctx,
                const std::string& desc,
                const std::string& target,
                const std::string& extra = "",
                const std::string& knobsJson = "",
                uint32_t emit = 0)
{
    Res r;
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* d = nullptr;
    if(extra.empty())
    {
        r.st = jitkcKernelLoadFile(ctx, desc.c_str(), &k, &d);
    }
    else
    {
        const std::string dj = readText(desc);
        json dd = json::parse(dj);
        const std::string kt
            = readText(fs::path(desc).parent_path() / dd["kernel"].get<std::string>()) + "\n-- "
              + extra + "\n";
        r.st = jitkcKernelLoad(ctx, dj.c_str(), kt.c_str(), &k, &d);
    }
    if(r.st != JITKC_STATUS_SUCCESS)
    {
        r.diag = (d != nullptr) ? jitkcDiagMessage(d) : "";
        jitkcDiagDestroy(d);
        return r;
    }
    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(k, &kn);
    if(!knobsJson.empty())
    {
        if(jitkcKnobsSetJson(kn, knobsJson.c_str(), nullptr) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "FAIL: knobs %s rejected\n", knobsJson.c_str());
            std::exit(1);
        }
    }
    const jitkcCompileOptions_t opts{
        .structSize = sizeof(opts), .emit = emit, .fusionJson = nullptr};
    jitkcArtifact_t* a = nullptr;
    const auto t0 = Clock::now();
    r.st = jitkcCompile(ctx, k, kn, target.c_str(), &opts, &a, &d);
    r.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if(r.st == JITKC_STATUS_SUCCESS)
    {
        const void* p = nullptr;
        size_t n = 0;
        jitkcArtifactCodeObject(a, &p, &n);
        r.co.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        r.key = jitkcArtifactKey(a);
        r.md = jitkcArtifactMetadataJson(a);
        for(const char* w : {"bir", "llvm", "isa"})
        {
            if(const char* t = jitkcArtifactText(a, w))
            {
                r.texts += std::string(w) + ":" + t + "\n";
            }
        }
        jitkcArtifactDestroy(a);
    }
    else
    {
        r.diag = (d != nullptr) ? jitkcDiagMessage(d) : "";
        r.failure = jitkcDiagFailure(d);
        r.cached = jitkcDiagCached(d) != 0;
        jitkcDiagDestroy(d);
    }
    jitkcKnobsDestroy(kn);
    jitkcKernelDestroy(k);
    return r;
}

std::vector<std::string> descriptors(const std::string& dir)
{
    std::vector<std::string> out;
    for(const auto& e : fs::recursive_directory_iterator(dir))
    {
        if(e.is_regular_file() && e.path().string().size() > 10
           && e.path().string().ends_with(".jitkcd.json"))
        {
            out.push_back(e.path().string());
        }
    }
    std::ranges::sort(out);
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
    jitkcStatus_t status;
    jitkcFailure_t failure;
    const char* diagHas;
};

int testFaults()
{
    std::printf("== faults\n");
    tp::setEnv("JITKC_WORKER_TEST_FAULTS", "1");
    jitkcSetLogCallback(logSink, nullptr);
    CtxOpts o;
    o.workerPath = gFaultsWorker;
    o.pool = 1;
    o.deadlineMs = 4000;
    o.memoryCap = 1ull << 30;
    jitkcContext_t* ctx = makeCtx(o);
    const std::string va = desc("vadd/vadd.jitkcd.json");
    const std::string rms = desc("rownorm/rownorm.jitkcd.json");

    // Warm: one worker up and healthy.
    const Res warm = compileDesc(ctx, va, "gfx1151");
    CHECK(warm.st == JITKC_STATUS_SUCCESS, "warm-up compile: %s", warm.diag.c_str());

#if defined(_WIN32)
    // How the host words a crash (src/worker/process.cpp): an NTSTATUS exception code. abort() exits with
    // 3 under the runtime's default handler, and traps (STATUS_BREAKPOINT) under LLVM's.
    const char* const kSegv = "exception 0xc0000005";
    const char* const kAbort = "exception 0x80000003";
    const char* const kAbortUnrecovered = "exit code 3";
#else
    const char* const kSegv = "signal 11";
    const char* const kAbort = "signal 6";
    const char* const kAbortUnrecovered = kAbort;
#endif
    const auto cases = std::to_array<FaultCase>({
        {.name = "segv",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_CRASH,
         .diagHas = kSegv},
        {.name = "segv-unrecovered",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_CRASH,
         .diagHas = kSegv},
        {.name = "abort",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_ABORT,
         .diagHas = kAbort},
        {.name = "abort-unrecovered",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_ABORT,
         .diagHas = kAbortUnrecovered},
        {.name = "hang",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_TIMEOUT,
         .diagHas = "no result within 4000 ms"},
        {.name = "memory",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_MEMORY,
         // the phase that was growing, the sizes, and the request (kb/policy/memory.md)
         .diagHas = jitkc::SANITIZER_BUILD
                        ? "ran out of memory under the worker's memory limit in phase worker: "
                          "request (peak RSS"
                        : "ran out of memory under the worker's 1024 MiB cap in phase worker: "
                          "request (peak RSS"},
        // Memory runs out again while replying: the worker sends the reply it encoded when the request
        // arrived, then exits with 86.
        {.name = "memory-unrecovered",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_MEMORY,
         .diagHas = "and again while reporting it"},
        {.name = "llvm-fatal",
         .status = JITKC_STATUS_COMPILE_ERROR,
         .failure = JITKC_FAILURE_LLVM_FATAL,
         .diagHas = "LLVM rejected the kernel with a fatal error: Cannot select"},
        {.name = "lld-fatal",
         .status = JITKC_STATUS_COMPILE_ERROR,
         .failure = JITKC_FAILURE_LLD,
         .diagHas = "section header table goes past the end of the file"},
        {.name = "exit",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_CRASH,
         .diagHas = "exit code 1"},
        {.name = "bad-magic",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "bad frame magic"},
        {.name = "oversize",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "exceeds the bound"},
        {.name = "truncated",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "truncated"},
        {.name = "bad-field",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "exceeds the 1 bytes left"},
        {.name = "bad-checksum",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "checksum mismatch"},
        {.name = "wrong-key",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "is not the request's key"},
        {.name = "deep-json",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_PROTOCOL,
         .diagHas = "nests deeper than 64 levels"},
        // The worker's own exit after a failure: a crash on every OS (never the code abort() exits with on
        // Windows, 3).
        {.name = "quit",
         .status = JITKC_STATUS_WORKER_ERROR,
         .failure = JITKC_FAILURE_CRASH,
         .diagHas = "exit code 70"},
    });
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
        const Res r = compileDesc(ctx, va, "gfx1151", std::string("fault ") + c.name);
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::NONE);
        CHECK(r.st == c.status,
              "%s: status %d (%s), want %d",
              c.name,
              r.st,
              jitkcStatusString(r.st),
              c.status);
        CHECK(r.failure == c.failure,
              "%s: class %s, want %s",
              c.name,
              jitkcFailureString(r.failure),
              jitkcFailureString(c.failure));
        CHECK(r.diag.find(c.diagHas) != std::string::npos,
              "%s: diagnostic lacks '%s': %s",
              c.name,
              c.diagHas,
              r.diag.c_str());
        CHECK(!r.cached, "%s: first failure claims to be cached", c.name);

        // Logged, once, with the class.
        const std::vector<std::string> lines = takeLog();
        int classLines = 0;
        for(const std::string& l : lines)
        {
            if(l.find(std::string(" ") + jitkcFailureString(c.failure) + ":") != std::string::npos
               && l[0] == '1')
            {
                ++classLines;
            }
        }
        CHECK(classLines == 1,
              "%s: %d warning lines naming the class (log has %zu lines)",
              c.name,
              classLines,
              lines.size());

        // Negative cache: the same key fails again at once, without a request to a worker.
        json mid = stats(ctx);
        const Res again = compileDesc(ctx, va, "gfx1151", std::string("fault ") + c.name);
        json after = stats(ctx);
        CHECK(again.st == c.status && again.failure == c.failure && again.cached
                  && again.diag == r.diag,
              "%s: negative cache: status %d class %s cached %d",
              c.name,
              again.st,
              jitkcFailureString(again.failure),
              again.cached);
        CHECK(
            after["requests"] == mid["requests"], "%s: negative-cache hit sent a request", c.name);

        // The next compile succeeds, on a new worker.
        const Res next = compileDesc(ctx, rms, "gfx1151", std::string("after ") + c.name);
        json end = stats(ctx);
        std::vector<uint64_t> pidsAfter = end["pids"].get<std::vector<uint64_t>>();
        const bool restarted = end["spawns"].get<uint64_t>() == before["spawns"].get<uint64_t>() + 1
                               && pidsAfter.size() == 1
                               && (pidsBefore.empty() || pidsAfter[0] != pidsBefore[0]);
        CHECK(next.st == JITKC_STATUS_SUCCESS, "%s: next compile: %s", c.name, next.diag.c_str());
        CHECK(restarted,
              "%s: worker not replaced (spawns %s -> %s)",
              c.name,
              before["spawns"].dump().c_str(),
              end["spawns"].dump().c_str());
        for(const uint64_t p : pidsBefore)
        {
            CHECK(tp::processGone(p),
                  "%s: old worker %llu still alive",
                  c.name,
                  static_cast<unsigned long long>(p));
        }
        const std::string d1 = r.diag.substr(0, r.diag.find('\n'));
        std::printf("  %-18s %-8.0f %-11s %-6s %-7s %-9s %.110s\n",
                    c.name,
                    r.ms,
                    jitkcFailureString(r.failure),
                    classLines == 1 ? "yes" : "NO",
                    again.cached ? "yes" : "NO",
                    next.st == JITKC_STATUS_SUCCESS && restarted ? "yes" : "NO",
                    d1.c_str());
    }
#if !defined(_WIN32)
    // A host whose SIGCHLD is SIG_IGN cannot read a worker's exit status (the kernel reaps the worker,
    // waitpid fails with ECHILD): the out-of-memory class comes from the worker's reply, not exit code 86.
    {
        struct sigaction ignore
        {
        };
        struct sigaction saved
        {
        };
        ignore.sa_handler = SIG_IGN;
        sigemptyset(&ignore.sa_mask);
        ::sigaction(SIGCHLD, &ignore, &saved);
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::MEMORY_UNRECOVERED);
        const Res r = compileDesc(ctx, va, "gfx1151", "fault memory-unrecovered, SIGCHLD ignored");
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::NONE);
        ::sigaction(SIGCHLD, &saved, nullptr);
        CHECK(r.failure == JITKC_FAILURE_MEMORY,
              "SIGCHLD ignored: class %s, want memory: %s",
              jitkcFailureString(r.failure),
              r.diag.c_str());
        std::printf("  %-18s %-8.0f %-11s (SIGCHLD ignored)\n",
                    "memory-unrecovered",
                    r.ms,
                    jitkcFailureString(r.failure));
    }
#endif
    jitkcContextDestroy(ctx);
    CHECK(tp::childProcesses().empty(), "worker processes left after the context was destroyed");
    jitkcSetLogCallback(nullptr, nullptr);
    tp::unsetEnv("JITKC_WORKER_TEST_FAULTS");
    return 0;
}

// The production worker, and the test worker without the env var, refuse fault requests.
int testGating()
{
    std::printf("== gating\n");
    jitkcSetLogCallback(logSink, nullptr);
    const std::string va = desc("vadd/vadd.jitkcd.json");
    for(int i = 0; i < 2; ++i)
    {
        CtxOpts o;
        o.workerPath = i == 0 ? gWorker : gFaultsWorker;
        tp::unsetEnv("JITKC_WORKER_TEST_FAULTS");
        jitkcContext_t* ctx = makeCtx(o);
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::SEGV);
        const Res r = compileDesc(ctx, va, "gfx1151", "gating " + std::to_string(i));
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::NONE);
        CHECK(r.st == JITKC_STATUS_WORKER_ERROR && r.failure == JITKC_FAILURE_PROTOCOL
                  && r.diag.find("does not take fault-injection requests") != std::string::npos,
              "%s: %d %s %s",
              o.workerPath.c_str(),
              r.st,
              jitkcFailureString(r.failure),
              r.diag.c_str());
        std::printf("  %-22s fault request -> %s: %s\n",
                    fs::path(o.workerPath).filename().string().c_str(),
                    jitkcFailureString(r.failure),
                    r.diag.c_str());
        const Res ok = compileDesc(ctx, va, "gfx1151");
        CHECK(ok.st == JITKC_STATUS_SUCCESS, "after refusal: %s", ok.diag.c_str());
        jitkcContextDestroy(ctx);
    }
    takeLog();
    jitkcSetLogCallback(nullptr, nullptr);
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
    r.st = static_cast<jitkcStatus_t>(j["st"].get<int>());
    r.key = j["key"].get<std::string>();
    r.md = j["md"].get<std::string>();
    r.diag = j["diag"].get<std::string>();
    r.texts = j["texts"].get<std::string>();
    r.failure = static_cast<jitkcFailure_t>(j["failure"].get<int>());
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
    const json jobs = json::parse(readText(jobsPath));
    json results = json::array();
    jitkcContext_t* ip = makeCtx({.local = true});
    for(const json& j : jobs)
    {
        jitkcNegativeCacheClear();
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
        {
            break;
        }
    }
    jitkcContextDestroy(ip);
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
        jitkcContext_t* ip = makeCtx({.local = true});
        for(const Job& j : jobs)
        {
            jitkcNegativeCacheClear();
            out.push_back(compileDesc(ip, j.desc, j.target, j.extra, "", j.emit));
        }
        jitkcContextDestroy(ip);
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
        {
            js.push_back({{"desc", jobs[i].desc},
                          {"target", jobs[i].target},
                          {"extra", jobs[i].extra},
                          {"emit", jobs[i].emit}});
        }
        std::ofstream(dir / "jobs.json") << js.dump();
        const std::string run = "\"" + tp::selfExe().string() + "\" inprocess \"" + gKernels
                                + "\" \"" + (dir / "jobs.json").string() + "\" \"" + dir.string()
                                + "\"";
#if defined(_WIN32)
        const std::string cmd = "\"" + run + "\""; // cmd.exe strips one pair of outer quotes
#else
        const std::string& cmd = run;
#endif
        ++children;
        const int rc = std::system(cmd.c_str());
        json rs = fs::exists(dir / "results.json") ? json::parse(readText(dir / "results.json"))
                                                   : json::array();
        CHECK(
            rc == 0 && !rs.empty(), "in-process child failed (rc %d, %zu results)", rc, rs.size());
        if(rc != 0 || rs.empty())
        {
            break;
        }
        for(size_t i = 0; i < rs.size(); ++i)
        {
            out.push_back(resFrom(rs[i], dir / (std::to_string(i) + ".co")));
        }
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
    {
        for(const std::string& t : targets)
        {
            jobs.push_back({.desc = d, .target = t, .extra = "", .emit = 0});
        }
    }
    const size_t nObjects = jobs.size();
    for(const std::string& d : descriptors(gKernels))
    {
        jobs.push_back({.desc = d,
                        .target = targets[0],
                        .extra = "",
                        .emit = JITKC_EMIT_BIR | JITKC_EMIT_LLVM | JITKC_EMIT_ISA});
    }
    const std::vector<Res> local = inProcessResults(jobs);
    if(local.size() != jobs.size())
    {
        return 0;
    }
    CtxOpts wo;
    wo.pool = 1;
    jitkcContext_t* wk = makeCtx(wo);
    int objects = 0;
    int declines = 0;
    int bad = 0;
    std::map<std::string, int> perTarget;
    size_t next = 0;
    for(const std::string& d : descriptors(gKernels))
    {
        for(const std::string& t : targets)
        {
            const Res& a = local[next++];
            jitkcNegativeCacheClear();
            const Res b = compileDesc(wk, d, t);
            const bool same = a.st == b.st && a.co == b.co && a.key == b.key && a.md == b.md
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
            else if(a.st == JITKC_STATUS_SUCCESS)
            {
                ++objects;
                ++perTarget[t];
            }
            else
            {
                ++declines;
            }
        }
    }
    // Emitted text too (BIR, optimized LLVM IR, ISA), on the first target.
    int texts = 0;
    int textDiffs = 0;
    next = nObjects;
    for(const std::string& d : descriptors(gKernels))
    {
        const Res& a = local[next++];
        jitkcNegativeCacheClear();
        const Res b = compileDesc(
            wk, d, targets[0], "", "", JITKC_EMIT_BIR | JITKC_EMIT_LLVM | JITKC_EMIT_ISA);
        if(a.st != b.st || a.texts != b.texts || a.co != b.co)
        {
            ++textDiffs;
            std::printf(
                "  TEXT DIFF %s %s\n", fs::path(d).filename().string().c_str(), targets[0].c_str());
        }
        else if(a.st == JITKC_STATUS_SUCCESS)
        {
            ++texts;
        }
    }
    std::printf("  emitted BIR + LLVM + ISA on %s: %d identical, %d differences\n",
                targets[0].c_str(),
                texts,
                textDiffs);
    CHECK(textDiffs == 0, "%d emitted-text differences", textDiffs);
    json s = stats(wk);
    jitkcContextDestroy(wk);
    std::printf("  %d code objects byte-identical (", objects);
    for(const auto& [t, n] : perTarget)
    {
        std::printf("%s %d; ", t.c_str(), n);
    }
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
        jobs.push_back({.desc = d, .target = "gfx1151", .extra = "", .emit = 0});
        if(d.find("unrolled") == std::string::npos)
        {
            jobs.push_back({.desc = d, .target = "gfx942", .extra = "", .emit = 0});
        }
    }
    jobs.push_back({.desc = desc("vadd/vadd.jitkcd.json"),
                    .target = "gfx1151",
                    .extra = "x\nerror('boom')",
                    .emit = 0}); // fails in jkl: Generate
    const std::vector<Res> want = inProcessResults(jobs);
    if(want.size() != jobs.size())
    {
        return 0;
    }
    jitkcNegativeCacheClear();

    CtxOpts wo;
    wo.pool = 2;
    jitkcContext_t* wk = makeCtx(wo);
    std::atomic<int> mismatches{0};
    std::atomic<int> done{0};
    std::atomic<size_t> maxPids{0};
    std::atomic<bool> stop{false};
    std::thread monitor([&] {
        while(!stop)
        {
            const size_t n = tp::childProcesses().size();
            size_t cur = maxPids.load();
            while(n > cur && !maxPids.compare_exchange_weak(cur, n))
            {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    const auto t0 = Clock::now();
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(std::max(threads, 0)));
    for(int t = 0; t < threads; ++t)
    {
        pool.emplace_back([&, t] {
            for(int r = 0; r < rounds; ++r)
            {
                for(size_t j = 0; j < jobs.size(); ++j)
                {
                    const size_t i = (j + static_cast<size_t>(t) * 7 + static_cast<size_t>(r) * 3)
                                     % jobs.size();
                    if((j + static_cast<size_t>(t)) % 2 == 0)
                    {
                        jitkcArtifactCacheClear(); // mostly worker compiles; the rest race the cache
                    }
                    const Res got = compileDesc(wk, jobs[i].desc, jobs[i].target, jobs[i].extra);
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
            }
        });
    }
    for(auto& th : pool)
    {
        th.join();
    }
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    json s = stats(wk);
    jitkcContextDestroy(wk);
    stop = true;
    monitor.join();
    // Children are reaped by jitkcContextDestroy; nothing may be left, zombies included.
    const std::vector<uint64_t> left = tp::childProcesses();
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
    std::vector<jitkcContext_t*> ctxs;
    ctxs.reserve(4);
    for(int i = 0; i < 4; ++i)
    {
        ctxs.push_back(makeCtx({}));
    }
    std::atomic<size_t> maxChildren{0};
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    ts.reserve(4);
    for(int i = 0; i < 4; ++i)
    {
        ts.emplace_back([&, i] {
            for(const char* d : {"rownorm/rownorm.jitkcd.json",
                                 "vadd/vadd.jitkcd.json",
                                 "rowsoftmax/rowsoftmax.jitkcd.json"})
            {
                // Emitted BIR: past the in-process artifact cache, so every call is a worker request.
                const Res r = compileDesc(ctxs[i], desc(d), "gfx1151", "", "", JITKC_EMIT_BIR);
                bad += r.st != JITKC_STATUS_SUCCESS;
                const size_t n = tp::childProcesses().size();
                size_t cur = maxChildren.load();
                while(n > cur && !maxChildren.compare_exchange_weak(cur, n))
                {
                }
            }
        });
    }
    for(auto& t : ts)
    {
        t.join();
    }
    json s = stats(ctxs[0]);
    std::printf("  4 contexts x 3 compiles: %d failures, spawns %s, requests %s (one pool), max "
                "live workers %zu\n",
                bad.load(),
                s["spawns"].dump().c_str(),
                s["requests"].dump().c_str(),
                maxChildren.load());
    CHECK(bad == 0 && s["requests"] == 12 && s["spawns"].get<int>() <= 2 && maxChildren.load() <= 2,
          "shared pool");
    for(jitkcContext_t* c : ctxs)
    {
        jitkcContextDestroy(c);
    }
    CHECK(tp::childProcesses().empty(), "workers left after the last context");
    return 0;
}

// ---- no worker: JIT unavailable ----------------------------------------------------------------

int testUnavailable()
{
    std::printf("== unavailable\n");
    jitkcSetLogCallback(logSink, nullptr);
    takeLog();
    tp::setEnv("JITKC_WORKER_PATH", "/nonexistent");
    const std::string va = desc("vadd/vadd.jitkcd.json");
    const std::string rms = desc("rownorm/rownorm.jitkcd.json");
    jitkcContext_t* w = makeCtx({});
    Res r1 = compileDesc(w, va, "gfx1151");
    Res r2 = compileDesc(w, rms, "gfx1151");
    for(const Res* r : {&r1, &r2})
    {
        CHECK(r->st == JITKC_STATUS_WORKER_ERROR && r->failure == JITKC_FAILURE_SPAWN
                  && r->diag.find("JIT unavailable") != std::string::npos,
              "no worker: %d %s: %s",
              r->st,
              jitkcFailureString(r->failure),
              r->diag.c_str());
    }
    std::printf("  no worker: %s / %s: %s\n",
                jitkcStatusString(r1.st),
                jitkcFailureString(r1.failure),
                r1.diag.c_str());
    json s = stats(w);
    CHECK(s["requests"] == 0 && s["spawn_failures"] == 2, "stats: %s", s.dump().c_str());
    const std::vector<std::string> lines = takeLog();
    CHECK(lines.size() == 1, "%zu log lines, want 1 (once per pool)", lines.size());
    for(const std::string& l : lines)
    {
        std::printf("  log: %s\n", l.c_str());
    }
    jitkcContextDestroy(w);
    // Pre-codegen errors need no worker and keep their own diagnostics.
    jitkcContext_t* w2 = makeCtx({});
    const Res r3 = compileDesc(w2, va, "gfx9999");
    CHECK(r3.st == JITKC_STATUS_UNSUPPORTED,
          "unknown target without a worker: %d %s",
          r3.st,
          r3.diag.c_str());
    jitkcContextDestroy(w2);
    // jitkcContextJitAvailable says so before any compile, naming what it searched.
    jitkcContext_t* w3 = makeCtx({});
    jitkcDiag_t* d = nullptr;
    const char* path = nullptr;
    const jitkcStatus_t st = jitkcContextJitAvailable(w3, &path, &d);
    const std::string msg = (d != nullptr) ? jitkcDiagMessage(d) : "";
    CHECK(st == JITKC_STATUS_WORKER_ERROR && (d != nullptr)
              && jitkcDiagFailure(d) == JITKC_FAILURE_SPAWN
              && msg.find("JIT unavailable") != std::string::npos
              && msg.find("/nonexistent") != std::string::npos,
          "JitAvailable without a worker: %d %s",
          st,
          msg.c_str());
    std::printf("  JitAvailable without a worker: %s\n", msg.c_str());
    jitkcDiagDestroy(d);
    jitkcContextDestroy(w3);
    takeLog();
    tp::unsetEnv("JITKC_WORKER_PATH");
    // Unset: the search finds the worker beside this test binary (the library code is linked into it).
    jitkcContext_t* w4 = makeCtx({});
    d = nullptr;
    path = nullptr;
    const jitkcStatus_t st4 = jitkcContextJitAvailable(w4, &path, &d);
    const std::string found = (path != nullptr) ? path : "";
    CHECK(st4 == JITKC_STATUS_SUCCESS && fs::path(found).filename() == tp::exeName("jitkc-worker")
              && fs::exists(found),
          "JitAvailable with the worker beside the binary: %d '%s' %s",
          st4,
          found.c_str(),
          (d != nullptr) ? jitkcDiagMessage(d) : "");
    std::printf("  JitAvailable: %s\n", found.c_str());
    jitkcDiagDestroy(d);
    jitkcContextDestroy(w4);
    jitkcSetLogCallback(nullptr, nullptr);
    return 0;
}

// ---- in-process artifact cache ------------------------------------------------------------------

int testCache()
{
    std::printf("== cache\n");
    jitkcArtifactCacheClear();
    jitkcNegativeCacheClear();
    const std::string rms = desc("rownorm/rownorm.jitkcd.json");
    jitkcContext_t* a = makeCtx({});
    Res r1 = compileDesc(a, rms, "gfx1151");
    Res r2 = compileDesc(a, rms, "gfx1151");
    json s1 = stats(a);
    jitkcContext_t* b = makeCtx({}); // another context, same process: the cache is process-wide
    Res r3 = compileDesc(b, rms, "gfx1151");
    Res r4 = compileDesc(
        b, rms, "gfx1151", "", "", JITKC_EMIT_ISA); // emitted text: compiled, not cached
    json s2 = stats(b);
    jitkcArtifactCacheClear();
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
    {
        CHECK(r->st == JITKC_STATUS_SUCCESS && r->co == r1.co && r->key == r1.key,
              "compile: %s",
              r->diag.c_str());
    }
    CHECK(r2.md == r1.md && r3.md == r1.md && r5.md == r1.md, "cached metadata differs");
    CHECK(s1["requests"] == 1 && s1["cache_hits"] == 1, "context a: %s", s1.dump().c_str());
    CHECK(s2["cache_hits"] == 2 && s2["requests"] == 2, "context b: %s", s2.dump().c_str());
    CHECK(s3["requests"] == 3, "after clear: %s", s3.dump().c_str());
    jitkcContextDestroy(a);
    jitkcContextDestroy(b);
    return 0;
}

// ---- C API checks that need a compiled artifact or a loaded kernel, no GPU ------------------------

// jitkcArtifactLoad refuses a code object whose digest is not the metadata's.
void checkArtifactDigest(const Res& r)
{
    const auto load
        = [&](const std::vector<uint8_t>& co, const std::string& md, std::string& diag) {
              jitkcArtifact_t* a = nullptr;
              jitkcDiag_t* d = nullptr;
              const jitkcStatus_t st = jitkcArtifactLoad(co.data(), co.size(), md.c_str(), &a, &d);
              diag = (d != nullptr) ? jitkcDiagMessage(d) : "";
              jitkcDiagDestroy(d);
              jitkcArtifactDestroy(a);
              return st;
          };
    std::string diag;
    CHECK(load(r.co, r.md, diag) == JITKC_STATUS_SUCCESS,
          "intact artifact must load: %s",
          diag.c_str());
    std::vector<uint8_t> tampered = r.co;
    tampered[tampered.size() / 2] ^= 0x01;
    CHECK(load(tampered, r.md, diag) == JITKC_STATUS_INVALID_ARGUMENT
              && diag.find("fnv1a64") != std::string::npos,
          "a code object with one flipped bit must be refused: %s",
          diag.c_str());
    const std::vector<uint8_t> shorter(r.co.begin(), r.co.end() - 1);
    CHECK(load(shorter, r.md, diag) == JITKC_STATUS_INVALID_ARGUMENT,
          "a truncated code object must be refused: %s",
          diag.c_str());
    // Hand-written metadata without a digest loads unchecked (the documented contract).
    json md = json::parse(r.md);
    md["code_object"].erase("fnv1a64");
    CHECK(load(tampered, md.dump(), diag) == JITKC_STATUS_SUCCESS,
          "metadata without a digest must load: %s",
          diag.c_str());
}

// jitkcKernel{Modules,Resolve,Bind}Json on one kernel from several threads: each thread's string stays
// intact while other threads call, and concurrent calls agree with a single-threaded call.
void checkKernelStringsThreadSafe(jitkcContext_t* ctx)
{
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc("rownorm/rownorm.jitkcd.json").c_str(), &k, &d)
       != JITKC_STATUS_SUCCESS)
    {
        CHECK(false, "load rownorm: %s", d != nullptr ? jitkcDiagMessage(d) : "");
        jitkcDiagDestroy(d);
        return;
    }
    const auto resolve = [&](int64_t rows) -> std::pair<const char*, std::string> {
        jitkcArgs_t* args = nullptr;
        jitkcArgsCreate(&args);
        jitkcArgsSetInt(args, "rows", rows);
        jitkcArgsSetInt(args, "cols", 64);
        const char* out = nullptr;
        const jitkcStatus_t st = jitkcKernelResolveJson(k, nullptr, "gfx1151", args, &out, nullptr);
        jitkcArgsDestroy(args);
        return {out, st == JITKC_STATUS_SUCCESS && out != nullptr ? out : ""};
    };
    const auto bind = [&](int64_t rows) -> std::string {
        const std::string problem = R"({"rows": )" + std::to_string(rows) + R"(, "cols": 64})";
        const char* out = nullptr;
        return jitkcKernelBindJson(k, nullptr, "gfx1151", problem.c_str(), &out, nullptr)
                           == JITKC_STATUS_SUCCESS
                       && out != nullptr
                   ? out
                   : "";
    };
    const auto modules = [&]() -> std::string {
        const char* out = nullptr;
        return jitkcKernelModulesJson(ctx, k, &out, nullptr) == JITKC_STATUS_SUCCESS
                       && out != nullptr
                   ? out
                   : "";
    };

    // 1. A string this thread holds survives another thread's call with another problem.
    const auto [mine, mineText] = resolve(4);
    CHECK(!mineText.empty(), "resolve failed");
    std::string otherText;
    std::thread([&] { otherText = resolve(5).second; }).join();
    CHECK(mine != nullptr && std::string(mine) == mineText && otherText != mineText,
          "another thread's jitkcKernelResolveJson changed this thread's string: %s",
          mine != nullptr ? mine : "(null)");

    // 2. Many threads at once, every function: each result equals the single-threaded one.
    std::map<int64_t, std::string> wantResolve;
    std::map<int64_t, std::string> wantBind;
    for(int64_t rows = 1; rows <= 8; ++rows)
    {
        wantResolve[rows] = resolve(rows).second;
        wantBind[rows] = bind(rows);
    }
    const std::string wantModules = modules();
    CHECK(!wantBind[1].empty() && !wantModules.empty(), "bind or modules failed");
    std::atomic<int> bad{0};
    std::vector<std::thread> threads;
    threads.reserve(8);
    for(int t = 0; t < 8; ++t)
    {
        threads.emplace_back([&, t] {
            for(int i = 0; i < 200; ++i)
            {
                const int64_t rows = 1 + (t + i) % 8;
                const auto [p, text] = resolve(rows);
                const std::string b = bind(rows);
                const std::string m = modules();
                // The resolve string is re-read after the other calls: they must not have touched it.
                if(text != wantResolve.at(rows) || std::string(p) != text || b != wantBind.at(rows)
                   || m != wantModules)
                {
                    ++bad;
                }
            }
        });
    }
    for(std::thread& th : threads)
    {
        th.join();
    }
    CHECK(
        bad == 0, "%d concurrent calls returned another thread's or a damaged string", bad.load());
    jitkcKernelDestroy(k);
}

// jitkcKernelCheckArgs declines a launch that cannot run: a zero or negative extent, a workgroup over 1024
// threads. Applicability is where a host learns it, not the launch.
void checkLaunchExtents(jitkcContext_t* ctx)
{
    const char* descJson
        = R"({"schema": "jitkc.descriptor/v0", "name": "extents", "kernel": "extents.jitkc",
        "params": [{"name": "n", "type": "i32"}],
        "knobs": [{"name": "wx", "type": "int", "values": [0, 64, 2048], "default": 64},
                  {"name": "wy", "type": "int", "values": [1, 32], "default": 1}],
        "launch": {"workgroup": ["wx", "wy"], "grid": ["n"]}})";
    const char* kernelText
        = "kernel: extents\nlanguage: jkl\ncode:\n  local i = jitkc.thread_id(0)\n";
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoad(ctx, descJson, kernelText, &k, &d) != JITKC_STATUS_SUCCESS)
    {
        CHECK(false, "load: %s", d != nullptr ? jitkcDiagMessage(d) : "");
        jitkcDiagDestroy(d);
        return;
    }
    const auto check = [&](const char* knobs, int64_t n, std::string& diag) {
        jitkcKnobs_t* kn = nullptr;
        jitkcKnobsCreate(k, &kn);
        jitkcKnobsSetJson(kn, knobs, nullptr);
        jitkcArgs_t* args = nullptr;
        jitkcArgsCreate(&args);
        jitkcArgsSetInt(args, "n", n);
        jitkcDiag_t* dd = nullptr;
        const jitkcStatus_t st = jitkcKernelCheckArgs(k, kn, "gfx1151", args, &dd);
        diag = dd != nullptr ? jitkcDiagMessage(dd) : "";
        jitkcDiagDestroy(dd);
        jitkcArgsDestroy(args);
        jitkcKnobsDestroy(kn);
        return st;
    };
    std::string diag;
    CHECK(check(R"({"wx": 64})", 4, diag) == JITKC_STATUS_SUCCESS,
          "a runnable launch: %s",
          diag.c_str());
    CHECK(check(R"({"wx": 64})", 0, diag) == JITKC_STATUS_UNSUPPORTED
              && diag.find("grid[0]") != std::string::npos,
          "a zero grid must decline: %s",
          diag.c_str());
    CHECK(check(R"({"wx": 64})", -3, diag) == JITKC_STATUS_UNSUPPORTED,
          "a negative grid must decline: %s",
          diag.c_str());
    CHECK(check(R"({"wx": 0})", 4, diag) == JITKC_STATUS_UNSUPPORTED
              && diag.find("workgroup[0]") != std::string::npos,
          "a zero workgroup must decline: %s",
          diag.c_str());
    CHECK(check(R"({"wx": 2048})", 4, diag) == JITKC_STATUS_UNSUPPORTED
              && diag.find("1024") != std::string::npos,
          "a 2048-thread axis must decline: %s",
          diag.c_str());
    CHECK(check(R"({"wx": 64, "wy": 32})", 4, diag) == JITKC_STATUS_UNSUPPORTED
              && diag.find("1024") != std::string::npos,
          "a 64 x 32 workgroup must decline: %s",
          diag.c_str());
    jitkcKernelDestroy(k);
}

// Artifact metadata is held to the workgroup product too.
void checkArtifactWorkgroupProduct(const Res& r)
{
    json md = json::parse(r.md);
    md["launch"]["workgroup"] = {64, 32, 1};
    md["code_object"].erase("fnv1a64");
    jitkcArtifact_t* a = nullptr;
    jitkcDiag_t* d = nullptr;
    const jitkcStatus_t st = jitkcArtifactLoad(r.co.data(), r.co.size(), md.dump().c_str(), &a, &d);
    const std::string diag = d != nullptr ? jitkcDiagMessage(d) : "";
    CHECK(st != JITKC_STATUS_SUCCESS && diag.find("1024") != std::string::npos,
          "metadata with a 64 x 32 workgroup must be refused: %s",
          diag.c_str());
    jitkcDiagDestroy(d);
    jitkcArtifactDestroy(a);
}

int testApiChecks()
{
    std::printf("== api_checks\n");
    jitkcContext_t* ctx = makeCtx({});
    checkKernelStringsThreadSafe(ctx);
    checkLaunchExtents(ctx);
    const Res r = compileDesc(ctx, desc("rownorm/rownorm.jitkcd.json"), "gfx1151");
    CHECK(r.st == JITKC_STATUS_SUCCESS, "compile: %s", r.diag.c_str());
    if(r.st == JITKC_STATUS_SUCCESS)
    {
        checkArtifactDigest(r);
        checkArtifactWorkgroupProduct(r);
    }
    jitkcContextDestroy(ctx);
    return 0;
}

// ---- host death ------------------------------------------------------------------------------

// Child mode: compile (hang fault or a large real kernel) and report the worker pid on stdout.
int hostDeathChild(const std::string& mode)
{
    tp::setEnv("JITKC_WORKER_TEST_FAULTS", "1");
    CtxOpts o;
    o.workerPath = gFaultsWorker;
    o.pool = 1;
    jitkcContext_t* ctx = makeCtx(o);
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
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::HANG);
        compileDesc(ctx, desc("vadd/vadd.jitkcd.json"), "gfx1151", "hostdeath");
    }
    else
    {
        for(int i = 0; i < 1000; ++i)
        { // real compiles, distinct keys, until killed
            // A long compile that sets no LLVM options, so the worker stays (a compile that sets options retires its worker).
            compileDesc(ctx,
                        desc("unrolled/unrolled.jitkcd.json"),
                        "gfx11-generic",
                        "hostdeath " + std::to_string(i),
                        R"({"steps":4096})");
        }
    }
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
        {
            return 1;
        }
        const std::string line = host.readLine();
        unsigned long long worker = 0;
        const std::string_view said(line);
        CHECK(said.starts_with("WORKER ")
                  && std::from_chars(said.data() + 7, said.data() + said.size(), worker).ec
                         == std::errc{},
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
        {
            tp::killProcess(worker);
        }
    }
    return 0;
}

// ---- fd inheritance ----------------------------------------------------------------------------

int testFds()
{
#if defined(_WIN32)
    std::printf("== fds\n");
    const tp::LeakProbe probe; // opened before the worker starts
    jitkcContext_t* ctx = makeCtx({});
    const Res r = compileDesc(ctx, desc("vadd/vadd.jitkcd.json"), "gfx1151");
    CHECK(r.st == JITKC_STATUS_SUCCESS, "compile: %s", r.diag.c_str());
    json s = stats(ctx);
    std::string list;
    bool clean = false;
    CHECK(!s["pids"].empty(), "no worker running");
    if(!s["pids"].empty())
    {
        clean = probe.workerClean(s["pids"][0].get<uint64_t>(), list);
    }
    std::printf("  host leaked %s; worker: %s\n", probe.describe().c_str(), list.c_str());
    CHECK(clean, "worker holds descriptors / handles beyond stdio + lifeline: %s", list.c_str());
    jitkcContextDestroy(ctx);
    return 0;
#else
    std::printf("== fds\n");
    const int leak = ::open("/dev/null", O_RDONLY); // deliberately without O_CLOEXEC
    const int leak2 = ::dup(2);
    std::array<int, 2> leakSock = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, leakSock.data()) == 0,
          "socketpair"); // inheritable sockets too
    jitkcContext_t* ctx = makeCtx({});
    const Res r = compileDesc(ctx, desc("vadd/vadd.jitkcd.json"), "gfx1151");
    CHECK(r.st == JITKC_STATUS_SUCCESS, "compile: %s", r.diag.c_str());
    json s = stats(ctx);
    std::map<int, std::string> fds;
    std::string list;
    std::string cmdline;
    if(!s["pids"].empty())
    {
        const std::string proc = "/proc/" + std::to_string(s["pids"][0].get<uint64_t>());
        for(const auto& e : fs::directory_iterator(proc + "/fd"))
        {
            const int fd = std::atoi(e.path().filename().c_str());
            std::error_code ec;
            fds[fd] = fs::read_symlink(e.path(), ec).string();
            list += std::to_string(fd) + "->" + fds[fd] + " ";
        }
        cmdline = readText(proc + "/cmdline");
        std::ranges::replace(cmdline, '\0', ' ');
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
        sockets += static_cast<int>(target.starts_with("socket:"));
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
    jitkcContextDestroy(ctx);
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
    o.workerPath = gFaultsWorker;
    o.pool = 1;
    o.deadlineMs = 60000;
    jitkcContext_t* ctx = makeCtx(o);
    const auto kernels = std::to_array<const char*>({"vadd/vadd.jitkcd.json",
                                                     "rownorm/rownorm.jitkcd.json",
                                                     "gemm_blocks/gemm_blocks.jitkcd.json"});
    int ok = 0;
    for(const char* k : kernels)
    {
        // The reference: the same request without the fault (a compile through the same worker).
        const Res want = compileDesc(ctx, desc(k), "gfx1151", "junk");
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::STDOUT_JUNK);
        const Res got = compileDesc(
            ctx, desc(k), "gfx1151", "junk"); // a fault request bypasses the artifact cache
        jitkc::worker::setThreadTestFault(jitkc::worker::TestFault::NONE);
        const bool same = want.st == JITKC_STATUS_SUCCESS && got.st == JITKC_STATUS_SUCCESS
                          && got.co == want.co && got.key == want.key && got.md == want.md;
        CHECK(same,
              "%s: junk on stdout changed the result: status %d/%d, %zu/%zu bytes: %s",
              k,
              want.st,
              got.st,
              want.co.size(),
              got.co.size(),
              got.diag.c_str());
        ok += static_cast<int>(same);
    }
    json s = stats(ctx);
    std::printf("  %d of %zu compiles identical with junk on the worker's stdout; spawns %s, "
                "requests %s, failures %s\n",
                ok,
                kernels.size(),
                s["spawns"].dump().c_str(),
                s["requests"].dump().c_str(),
                s["failures"].dump().c_str());
    CHECK(s["spawns"] == 1 && s["failures"] == 0 && s["requests"] == 6,
          "worker replaced or failed: %s",
          s.dump().c_str());
    jitkcContextDestroy(ctx);
    tp::unsetEnv("JITKC_WORKER_TEST_STDOUT_JUNK");
    tp::unsetEnv("JITKC_WORKER_TEST_FAULTS");
    return 0;
}

// ---- environment -------------------------------------------------------------------------------

#if !defined(_WIN32)
std::map<std::string, std::string> workerEnv(jitkcContext_t* ctx)
{
    std::map<std::string, std::string> env;
    json s = stats(ctx);
    if(s["pids"].empty())
    {
        return env;
    }
    const std::string raw
        = readText("/proc/" + std::to_string(s["pids"][0].get<uint64_t>()) + "/environ");
    size_t start = 0;
    while(start < raw.size())
    {
        size_t end = raw.find('\0', start);
        if(end == std::string::npos)
        {
            end = raw.size();
        }
        const std::string e = raw.substr(start, end - start);
        const size_t eq = e.find('=');
        if(eq != std::string::npos)
        {
            env[e.substr(0, eq)] = e.substr(eq + 1);
        }
        start = end + 1;
    }
    return env;
}

// The worker gets a controlled environment: essentials, JITKC_* and LD_LIBRARY_PATH pass, the rest
// (LD_PRELOAD, anything else) does not, unless JITKC_WORKER_ENV_PASS names it.
int testEnv()
{
    std::printf("== env\n");
    ::setenv("JITKC_TEST_ENV_MARK", "kept", 1);
    ::setenv("JITKC_TEST_SECRET_OTHER", "x", 1);
    ::setenv("JITKC_HOST_ROCM_PATH", "/nonexistent/jitkc-stale-host-rocm", 1);
    ::setenv("SOME_HOST_SETTING", "host-only", 1);
    ::setenv("LD_LIBRARY_PATH", "/nonexistent/jitkc-test-lib", 1);
    ::setenv("AMD_COMGR_SAVE_TEMPS", "1", 1);
    const std::string va = desc("vadd/vadd.jitkcd.json");
    for(int pass = 0; pass < 2; ++pass)
    {
        if(pass == 1)
        {
            ::setenv("JITKC_WORKER_ENV_PASS", "SOME_HOST_SETTING,JITKC_HOST_ROCM_PATH", 1);
        }
        jitkcContext_t* ctx = makeCtx({});
        const Res r
            = compileDesc(ctx, va, "gfx1151", "env " + std::to_string(pass), "", JITKC_EMIT_BIR);
        CHECK(r.st == JITKC_STATUS_SUCCESS, "compile: %s", r.diag.c_str());
        std::map<std::string, std::string> env = workerEnv(ctx);
        std::string names;
        for(const auto& [n, v] : env)
        {
            names += n + " ";
        }
        std::printf("  %s: worker environment: %s\n",
                    (pass != 0) ? "JITKC_WORKER_ENV_PASS=SOME_HOST_SETTING" : "default",
                    names.c_str());
        CHECK(!env.empty(), "no worker environment read");
        CHECK(env["JITKC_TEST_ENV_MARK"] == "kept", "JITKC_* not passed");
        // No PATH on POSIX: the worker starts no programs, and comgr's link would search it on every link.
        CHECK(!env.contains("PATH"), "PATH reached the worker");
        CHECK(env["AMD_COMGR_CACHE"] == "0", "AMD_COMGR_CACHE is not 0 in the worker");
        // An install outside the SDK prefix finds the ROCm libraries through LD_LIBRARY_PATH only.
        CHECK(env["LD_LIBRARY_PATH"] == "/nonexistent/jitkc-test-lib",
              "LD_LIBRARY_PATH did not reach the worker");
        CHECK(!env.contains("AMD_COMGR_SAVE_TEMPS"), "AMD_COMGR_* reached the worker");
        CHECK(!env.contains("JITKC_HOST_ROCM_PATH"),
              "JITKC_HOST_ROCM_PATH reached the worker (pass %d)",
              pass);
        CHECK(env.count("SOME_HOST_SETTING") == (pass == 1 ? 1u : 0u),
              "SOME_HOST_SETTING %s the worker",
              pass ? "did not reach" : "reached");
        for(const auto& [n, v] : env)
        {
            const bool essential
                = n == "PATH" || n == "HOME" || n == "TMPDIR" || n == "TMP" || n == "TEMP"
                  || n == "LANG" || n == "LANGUAGE" || n == "TZ" || n == "USER" || n == "LOGNAME"
                  || n == "ROCM_PATH" || n == "HIP_PATH" || n == "LD_LIBRARY_PATH"
                  || n.starts_with("LC_") || n.starts_with("JITKC_")
                  || (pass == 1 && n == "SOME_HOST_SETTING") || n == "AMD_COMGR_CACHE";
            CHECK(essential, "unexpected variable in the worker environment: %s", n.c_str());
        }
        jitkcContextDestroy(ctx);
    }
    for(const char* v : {"JITKC_TEST_ENV_MARK",
                         "JITKC_TEST_SECRET_OTHER",
                         "JITKC_HOST_ROCM_PATH",
                         "SOME_HOST_SETTING",
                         "LD_LIBRARY_PATH",
                         "AMD_COMGR_SAVE_TEMPS",
                         "JITKC_WORKER_ENV_PASS"})
    {
        ::unsetenv(v);
    }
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
    std::ranges::sort(v);
    return v.empty() ? 0 : v[v.size() / 2];
}

int testOverhead()
{
    std::printf("== overhead (medians)\n");
    const std::string va = desc("vadd/vadd.jitkcd.json");
    // Worker start: spawn -> hello, a fresh pool each time.
    std::vector<double> starts;
    std::vector<double> firstCompile;
    for(int i = 0; i < 9; ++i)
    {
        jitkcContext_t* c = makeCtx({});
        const Res r = compileDesc(c, va, "gfx1151");
        starts.push_back(stats(c)["last_startup_us"].get<double>() / 1000.0);
        firstCompile.push_back(r.ms);
        jitkcContextDestroy(c);
    }
    std::printf("  worker start (spawn -> hello): %.1f ms (min %.1f, max %.1f); first vadd through "
                "a fresh pool: %.1f ms\n",
                median(starts),
                *std::ranges::min_element(starts),
                *std::ranges::max_element(starts),
                median(firstCompile));

    struct K
    {
        const char* label;
        std::string desc, target, knobs;
        int reps;
    };
    const auto ks = std::to_array<K>({{.label = "rownorm gfx1151",
                                       .desc = desc("rownorm/rownorm.jitkcd.json"),
                                       .target = "gfx1151",
                                       .knobs = "",
                                       .reps = 9},
                                      {.label = "unrolled steps=4096 gfx11-generic",
                                       .desc = desc("unrolled/unrolled.jitkcd.json"),
                                       .target = "gfx11-generic",
                                       .knobs = R"({"steps":4096})",
                                       .reps = 5}});
    jitkcContext_t* ip = makeCtx({.local = true});
    CtxOpts wo;
    wo.pool = 1;
    jitkcContext_t* wk = makeCtx(wo);
    compileDesc(wk, va, "gfx1151"); // worker up
    for(const K& k : ks)
    {
        // Alternate the modes so load changes hit both; the artifact cache is cleared, so every call compiles.
        std::vector<double> tip;
        std::vector<double> twk;
        std::vector<double> tin;
        for(int i = 0; i < k.reps; ++i)
        {
            const Res a = compileDesc(ip, k.desc, k.target, "", k.knobs);
            json s0 = stats(wk);
            jitkcArtifactCacheClear();
            const Res b = compileDesc(wk, k.desc, k.target, "", k.knobs);
            json s1 = stats(wk);
            CHECK(a.st == JITKC_STATUS_SUCCESS && b.st == JITKC_STATUS_SUCCESS && a.co == b.co,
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
    jitkcContextDestroy(wk);
    jitkcContextDestroy(ip);
    return 0;
}

// ---- environment inputs: secure execution and bounds ---------------------------------------------

// The environment variables that change how jitkc runs or what it generates: ignored in secure execution
// (the `secure` test hooks stand in for a set-user-ID process), and the limit overrides bounded.
void testSecureEnv()
{
    std::printf("== secure_env\n");
    namespace proc = jitkc::worker::proc;
    namespace w = jitkc::worker;
    const auto has = [](const std::vector<std::string>& env, const std::string& name) {
        return std::ranges::any_of(env,
                                   [&](const std::string& e) { return e.starts_with(name + "="); });
    };

    // JITKC_WORKER_ENV_PASS forwards the names it lists, and JITKC_LLVM_ARGS passes, outside secure execution
    // only.
    const std::vector<std::string> host = {"HOME=/var/empty",
                                           "LD_PRELOAD=/tmp/evil.so",
                                           "JITKC_WORKER_ENV_PASS=LD_PRELOAD",
                                           "JITKC_LLVM_ARGS=-print-after-all",
                                           "JITKC_PHASE_TIMES=1"};
    {
        const auto env = proc::buildWorkerEnvironment(host, false);
        CHECK(has(env, "LD_PRELOAD"),
              "JITKC_WORKER_ENV_PASS must forward LD_PRELOAD outside secure execution");
        CHECK(has(env, "JITKC_LLVM_ARGS"), "JITKC_LLVM_ARGS must pass outside secure execution");
        CHECK(has(env, "JITKC_PHASE_TIMES"), "JITKC_* must pass");
    }
    {
        const auto env = proc::buildWorkerEnvironment(host, true);
        CHECK(!has(env, "LD_PRELOAD"), "secure execution must ignore JITKC_WORKER_ENV_PASS");
        CHECK(!has(env, "JITKC_LLVM_ARGS"),
              "secure execution must keep JITKC_LLVM_ARGS from the worker");
        CHECK(has(env, "JITKC_PHASE_TIMES"), "secure execution keeps the other JITKC_* variables");
        CHECK(has(env, "HOME"), "secure execution keeps the essentials");
    }
    // Every variable getSecureEnv reads (SECURE_ENV_NAMES; a reader cannot take a name outside it) reaches
    // the worker outside secure execution and stays in the host in it: the worker, not itself in secure
    // execution, would apply what the host ignores (JITKC_KERNARG_PRELOAD would compile an object the
    // host's content key does not describe).
    for(const std::string_view n : jitkc::SECURE_ENV_NAMES)
    {
        const std::string name(n);
        const std::vector<std::string> one
            = {"HOME=/var/empty", name + "=1", "JITKC_PHASE_TIMES=1"};
        CHECK(has(proc::buildWorkerEnvironment(one, false), name),
              "%s must reach the worker outside secure execution",
              name.c_str());
        const auto env = proc::buildWorkerEnvironment(one, true);
        CHECK(!has(env, name), "secure execution must keep %s from the worker", name.c_str());
        CHECK(has(env, "JITKC_PHASE_TIMES") && has(env, "HOME"),
              "secure execution keeps the other variables beside %s",
              name.c_str());
    }
#if !defined(_WIN32)
    // LD_LIBRARY_PATH (how an install outside the SDK prefix finds the ROCm libraries) passes outside
    // secure execution only.
    {
        const std::vector<std::string> lib = {"HOME=/var/empty", "LD_LIBRARY_PATH=/opt/sdk/lib"};
        const auto env = proc::buildWorkerEnvironment(lib, false);
        CHECK(std::ranges::find(env, std::string("LD_LIBRARY_PATH=/opt/sdk/lib")) != env.end(),
              "LD_LIBRARY_PATH must reach the worker outside secure execution");
        CHECK(!has(proc::buildWorkerEnvironment(lib, true), "LD_LIBRARY_PATH"),
              "secure execution must keep LD_LIBRARY_PATH from the worker");
    }
#endif

    // JITKC_LLVM_ARGS: words outside secure execution, nothing in it.
    tp::setEnv("JITKC_LLVM_ARGS", " -a=1  -b ");
    {
        const auto words = jitkc::codegen::backend::readLlvmArgs(false);
        CHECK(words == std::vector<std::string>({"-a=1", "-b"}),
              "JITKC_LLVM_ARGS words: %zu",
              words.size());
        CHECK(jitkc::codegen::backend::readLlvmArgs(true).empty(),
              "secure execution must ignore JITKC_LLVM_ARGS");
    }
    tp::unsetEnv("JITKC_LLVM_ARGS");

    // Worker limits: bounded, malformed ignored, all ignored in secure execution.
    const w::Config base;
    tp::setEnv("JITKC_WORKER_MEMORY_MB", "18446744073709551615"); // 2^64 - 1: mb << 20 would wrap
    tp::setEnv("JITKC_WORKER_DEADLINE_MS", "99999999999"); // past uint32
    tp::setEnv("JITKC_WORKER_POOL", "100000");
    {
        const w::Config c = w::withEnvironment(base, false);
        CHECK(c.memoryCapBytes == w::MAX_MEMORY_MB << 20,
              "memory override not bounded: %llu",
              static_cast<unsigned long long>(c.memoryCapBytes));
        CHECK(
            c.deadlineMs == w::MAX_DEADLINE_MS, "deadline override not bounded: %u", c.deadlineMs);
        CHECK(c.poolSize == w::MAX_POOL, "pool override not bounded: %u", c.poolSize);
        const w::Config s = w::withEnvironment(base, true);
        CHECK(s.memoryCapBytes == base.memoryCapBytes && s.deadlineMs == base.deadlineMs
                  && s.poolSize == base.poolSize,
              "secure execution must ignore the worker limit overrides");
    }
    tp::setEnv("JITKC_WORKER_MEMORY_MB", "-5");
    tp::setEnv("JITKC_WORKER_DEADLINE_MS", "12x");
    tp::setEnv("JITKC_WORKER_POOL", "3");
    {
        const w::Config c = w::withEnvironment(base, false);
        CHECK(c.memoryCapBytes == base.memoryCapBytes,
              "a negative memory override must be ignored");
        CHECK(c.deadlineMs == base.deadlineMs, "a malformed deadline override must be ignored");
        CHECK(c.poolSize == 3, "an in-range pool override applies");
    }
    for(const char* v : {"JITKC_WORKER_MEMORY_MB", "JITKC_WORKER_DEADLINE_MS", "JITKC_WORKER_POOL"})
    {
        tp::unsetEnv(v);
    }

    // JITKC_WORKER_PATH chooses the program every compile runs, and JITKC_HIP_RUNTIME the library a launch loads:
    // both outside secure execution only.
    tp::setEnv("JITKC_WORKER_PATH", "/tmp/not-the-worker");
    {
        CHECK(w::withEnvironment(base, false).workerPath == "/tmp/not-the-worker",
              "JITKC_WORKER_PATH must choose the worker outside secure execution");
        CHECK(w::withEnvironment(base, true).workerPath == base.workerPath,
              "secure execution must ignore JITKC_WORKER_PATH");
    }
    tp::unsetEnv("JITKC_WORKER_PATH");
    tp::setEnv("JITKC_HIP_RUNTIME", "/tmp/not-the-hip-runtime.so");
    {
        const auto plain = jitkc::hip::runtimeLibraryCandidates(false);
        CHECK(plain == std::vector<std::string>{"/tmp/not-the-hip-runtime.so"},
              "JITKC_HIP_RUNTIME must name the one library outside secure execution");
        CHECK(jitkc::hip::runtimeLibraryCandidates(true) == jitkc::hip::runtimeLibraryNames(),
              "secure execution must ignore JITKC_HIP_RUNTIME");
    }
    tp::unsetEnv("JITKC_HIP_RUNTIME");

    // The code-changing switches (part of the content key) apply outside secure execution only.
    tp::setEnv("JITKC_KERNARG_PRELOAD", "1");
    tp::setEnv("JITKC_DEBUG_LINES", "1");
    CHECK(jitkc::kernargPreloadRequested(false) && jitkc::debugLinesRequested(false),
          "JITKC_KERNARG_PRELOAD and JITKC_DEBUG_LINES must apply outside secure execution");
    CHECK(!jitkc::kernargPreloadRequested(true),
          "secure execution must ignore JITKC_KERNARG_PRELOAD");
    CHECK(!jitkc::debugLinesRequested(true), "secure execution must ignore JITKC_DEBUG_LINES");
    tp::unsetEnv("JITKC_KERNARG_PRELOAD");
    tp::unsetEnv("JITKC_DEBUG_LINES");

    // The switches that relax a check apply outside secure execution only, and in secure execution stay in
    // the host: JITKC_EXPERIMENT_NO_INTRINSIC_TABLE (drops the intrinsic-table check) and JITKC_WORKER_CORE
    // (lifts the worker's core-dump limit).
    tp::setEnv("JITKC_EXPERIMENT_NO_INTRINSIC_TABLE", "1");
    tp::setEnv("JITKC_WORKER_CORE", "1");
    CHECK(jitkc::intrinsicTableDisabled(false) && proc::workerCoreRequested(false),
          "JITKC_EXPERIMENT_NO_INTRINSIC_TABLE and JITKC_WORKER_CORE must apply outside secure "
          "execution");
    CHECK(!jitkc::intrinsicTableDisabled(true),
          "secure execution must ignore JITKC_EXPERIMENT_NO_INTRINSIC_TABLE");
    CHECK(!proc::workerCoreRequested(true), "secure execution must ignore JITKC_WORKER_CORE");
    tp::unsetEnv("JITKC_EXPERIMENT_NO_INTRINSIC_TABLE");
    tp::unsetEnv("JITKC_WORKER_CORE");
    {
        const std::vector<std::string> relax
            = {"HOME=/var/empty", "JITKC_EXPERIMENT_NO_INTRINSIC_TABLE=1", "JITKC_WORKER_CORE=1"};
        const auto plain = proc::buildWorkerEnvironment(relax, false);
        CHECK(has(plain, "JITKC_EXPERIMENT_NO_INTRINSIC_TABLE") && has(plain, "JITKC_WORKER_CORE"),
              "the relaxing switches must reach the worker outside secure execution");
        const auto env = proc::buildWorkerEnvironment(relax, true);
        CHECK(!has(env, "JITKC_EXPERIMENT_NO_INTRINSIC_TABLE"),
              "secure execution must keep JITKC_EXPERIMENT_NO_INTRINSIC_TABLE from the worker");
        CHECK(!has(env, "JITKC_WORKER_CORE"),
              "secure execution must keep JITKC_WORKER_CORE from the worker");
    }

    // Limits the environment relaxes are bounded (0, "none", included) and ignored in secure execution:
    // JITKC_KNOB_WALK_BUDGET, and JITKC_MEMORY_CAP_MB through the same helper.
    namespace kd = jitkc::desc;
    for(const char* v : {"0", "18446744073709551615"})
    {
        tp::setEnv("JITKC_KNOB_WALK_BUDGET", v);
        std::string err;
        CHECK(kd::knobWalkBudget(err, false) == kd::MAX_KNOB_WALK_BUDGET && err.empty(),
              "JITKC_KNOB_WALK_BUDGET=%s must be bounded",
              v);
        CHECK(kd::knobWalkBudget(err, true) == kd::DEFAULT_KNOB_WALK_BUDGET,
              "secure execution must ignore JITKC_KNOB_WALK_BUDGET=%s",
              v);
    }
    tp::setEnv("JITKC_KNOB_WALK_BUDGET", "5000");
    {
        std::string err;
        CHECK(kd::knobWalkBudget(err, false) == 5000, "an in-range walk budget applies");
    }
    tp::unsetEnv("JITKC_KNOB_WALK_BUDGET");
    tp::setEnv("JITKC_MEMORY_CAP_MB", "0");
    {
        std::string err;
        CHECK(jitkc::boundedLimitFromEnv("JITKC_MEMORY_CAP_MB", 16, 64, err, false) == 64
                  && err.empty(),
              "JITKC_MEMORY_CAP_MB=0 must give the bound, not no cap");
        CHECK(jitkc::boundedLimitFromEnv("JITKC_MEMORY_CAP_MB", 16, 64, err, true) == 16,
              "secure execution must ignore JITKC_MEMORY_CAP_MB");
    }
    tp::setEnv("JITKC_MEMORY_CAP_MB", "32x");
    {
        std::string err;
        CHECK(jitkc::boundedLimitFromEnv("JITKC_MEMORY_CAP_MB", 16, 64, err, false) == 16
                  && !err.empty(),
              "a malformed JITKC_MEMORY_CAP_MB must be refused");
    }
    tp::unsetEnv("JITKC_MEMORY_CAP_MB");

    // JITKC_INPUT_LIMITS: bounded, and ignored in secure execution.
    const jitkc::InputLimits defaults;
    tp::setEnv("JITKC_INPUT_LIMITS", "descriptor=8MiB");
    {
        std::string err;
        CHECK(jitkc::inputLimits(err, false).descriptor == (uint64_t(8) << 20) && err.empty(),
              "an in-range input limit applies (%s)",
              err.c_str());
        err.clear();
        CHECK(jitkc::inputLimits(err, true).descriptor == defaults.descriptor && err.empty(),
              "secure execution must ignore JITKC_INPUT_LIMITS");
    }
    tp::setEnv("JITKC_INPUT_LIMITS", "kernel=8G");
    {
        std::string err;
        const jitkc::InputLimits l = jitkc::inputLimits(err, false);
        CHECK(l.kernel == defaults.kernel && err.find("maximum") != std::string::npos,
              "an input limit above the maximum must be refused (%s)",
              err.c_str());
    }
    tp::setEnv("JITKC_INPUT_LIMITS", "module_count=100000");
    {
        std::string err;
        const jitkc::InputLimits l = jitkc::inputLimits(err, false);
        CHECK(l.moduleCount == defaults.moduleCount && err.find("maximum") != std::string::npos,
              "a module_count above the maximum must be refused (%s)",
              err.c_str());
    }
    tp::unsetEnv("JITKC_INPUT_LIMITS");
}

// ---- DLL directory resolution ------------------------------------------------------------------

// Verifies proc::resolveWorkerDllDirectories: priority order (selfDir > relativeDirs > fallbackRoots >
// envRoots > defaultDirs), multi-stage defaultDirs (-DROCM_PATH=), relocated SDK and plugin-dir installs,
// deduplication, and never leaking CWD when defaultDirs or envRoots contain empty/relative paths.
int testDllDirs()
{
    std::printf("== dll_dirs\n");
    namespace proc = jitkc::worker::proc;
    const fs::path root
        = fs::temp_directory_path() / ("jitkc-test-dlldirs-" + std::to_string(proc::currentPid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    const fs::path origCwd = fs::current_path(ec);
    struct Cleanup
    {
        fs::path rootDir;
        fs::path savedCwd;
        ~Cleanup()
        {
            std::error_code ce;
            if(!savedCwd.empty())
            {
                fs::current_path(savedCwd, ce);
            }
            fs::remove_all(rootDir, ce);
        }
    };
    const Cleanup guard{.rootDir = root, .savedCwd = origCwd};

    const fs::path cwdDir = root / "cwd";
    const fs::path cwdBin = cwdDir / "bin";
    const fs::path cwdLlvmBin = cwdDir / "lib" / "llvm" / "bin";
    const fs::path buildBin = root / "build" / "bin";
    const fs::path comgrStageBin = root / "stage-comgr" / "bin";
    const fs::path llvmStageBin = root / "stage-llvm" / "lib" / "llvm" / "bin";
    const fs::path relocPrefix = root / "reloc-sdk";
    const fs::path relocBin = relocPrefix / "bin";
    const fs::path relocPlugin = relocBin / "hipdnn_plugins" / "engines";
    const fs::path relocLlvmBin = relocPrefix / "lib" / "llvm" / "bin";
    const fs::path envSdk = root / "env-sdk";
    const fs::path envBin = envSdk / "bin";
    const fs::path envLlvmBin = envSdk / "lib" / "llvm" / "bin";
    for(const fs::path& d : {cwdBin,
                             cwdLlvmBin,
                             buildBin,
                             comgrStageBin,
                             llvmStageBin,
                             relocPlugin,
                             relocLlvmBin,
                             envBin,
                             envLlvmBin})
    {
        fs::create_directories(d);
    }

    const auto eqList
        = [](const std::vector<fs::path>& got, const std::vector<fs::path>& want) -> bool {
        if(got.size() != want.size())
        {
            return false;
        }
        std::error_code ce;
        for(size_t i = 0; i < got.size(); ++i)
        {
            if(!got[i].is_absolute() || !fs::equivalent(got[i], want[i], ce))
            {
                return false;
            }
        }
        return true;
    };

    // 1. Empty or relative defaultDirs / empty envRoots never leak CWD even when CWD has bin/.
    fs::current_path(cwdDir);
    {
        const auto got = proc::resolveWorkerDllDirectories(buildBin, {fs::path{}}, "", "");
        CHECK(eqList(got, {buildBin}),
              "empty defaultDirs/envRoots leaked CWD (got %zu dirs)",
              got.size());
    }
    {
        const auto got = proc::resolveWorkerDllDirectories(buildBin, {}, "|", "|bin|lib/llvm/bin");
        CHECK(
            eqList(got, {buildBin}), "relative defaultDirs leaked CWD (got %zu dirs)", got.size());
    }

    // 2. Multi-stage TheRock build (-DROCM_PATH=, separate comgr and llvm stage trees).
    const std::string stageDefaults = comgrStageBin.string() + "|" + llvmStageBin.string();
    {
        const auto got = proc::resolveWorkerDllDirectories(
            buildBin, {}, "../lib/llvm/bin", stageDefaults.c_str());
        CHECK(eqList(got, {buildBin, comgrStageBin, llvmStageBin}),
              "multi-stage defaults mismatch (got %zu dirs)",
              got.size());
    }

    // 3. Relocated SDK install (<prefix>/bin): relative ../lib/llvm/bin precedes build-time defaults.
    {
        const auto got = proc::resolveWorkerDllDirectories(
            relocBin, {}, "../lib/llvm/bin", stageDefaults.c_str());
        CHECK(eqList(got, {relocBin, relocLlvmBin, comgrStageBin, llvmStageBin}),
              "relocated bin install mismatch (got %zu dirs)",
              got.size());
    }

    // 4. Relocated plugin-dir worker (<prefix>/bin/hipdnn_plugins/engines): relative dirs find both.
    {
        const auto got = proc::resolveWorkerDllDirectories(
            relocPlugin, {}, "../lib/llvm/bin|../..|../../../lib/llvm/bin", stageDefaults.c_str());
        CHECK(eqList(got, {relocPlugin, relocBin, relocLlvmBin, comgrStageBin, llvmStageBin}),
              "relocated plugin-dir worker mismatch (got %zu dirs)",
              got.size());
    }

    // 5. Env roots come after the installed (relative) dirs and before the defaults; duplicates are
    //    collapsed; a relative env root is ignored (it would resolve against CWD, which has bin/ here).
    {
        const std::string dupDefaults = stageDefaults + "|" + envBin.string();
        const auto got
            = proc::resolveWorkerDllDirectories(relocBin,
                                                {envSdk, envSdk, fs::path("."), fs::path("cwd")},
                                                "../lib/llvm/bin|../lib/llvm/bin",
                                                dupDefaults.c_str());
        CHECK(
            eqList(got, {relocBin, relocLlvmBin, envBin, envLlvmBin, comgrStageBin, llvmStageBin}),
            "env precedence / dedup / relative-root mismatch (got %zu dirs)",
            got.size());
    }
    // 6. Fallback roots (host-loaded HIP SDK) sit strictly between relativeDirs and defaultDirs,
    //    deduplicate against earlier entries, and ignore empty or relative roots (never leak CWD).
    {
        const fs::path hostSdk = root / "host-core-sdk";
        const fs::path hostBin = hostSdk / "bin";
        const fs::path hostLlvmBin = hostSdk / "lib" / "llvm" / "bin";
        const fs::path splitPlugin = root / "split-libs" / "bin" / "hipdnn_plugins" / "engines";
        fs::create_directories(hostBin);
        fs::create_directories(hostLlvmBin);
        fs::create_directories(splitPlugin);

        // Relocated prefix has its own relativeDirs: relativeDirs precede fallbackRoots, which
        // precede build-time defaultDirs.
        const auto relocGot = proc::resolveWorkerDllDirectories(
            relocBin, {}, "../lib/llvm/bin", stageDefaults.c_str(), {hostSdk, fs::path("cwd")});
        CHECK(eqList(relocGot,
                     {relocBin, relocLlvmBin, hostBin, hostLlvmBin, comgrStageBin, llvmStageBin}),
              "fallback precedence mismatch on relocated SDK (got %zu dirs)",
              relocGot.size());

        // Split-wheel layout: relativeDirs exist only for split-libs/bin (not lib/llvm/bin), so
        // host-core-sdk resolves before build-time defaultDirs.
        const auto splitGot = proc::resolveWorkerDllDirectories(splitPlugin,
                                                                {},
                                                                "../..|../../../lib/llvm/bin",
                                                                stageDefaults.c_str(),
                                                                {hostSdk, hostSdk});
        CHECK(eqList(splitGot,
                     {splitPlugin,
                      root / "split-libs" / "bin",
                      hostBin,
                      hostLlvmBin,
                      comgrStageBin,
                      llvmStageBin}),
              "split-wheel fallback order mismatch (got %zu dirs)",
              splitGot.size());

        // Host-resolved roots (JITKC_HOST_ROCM_PATH) rank ahead of the environment's SDK roots.
        const auto bothGot = proc::resolveWorkerDllDirectories(
            relocBin, {envSdk}, "../lib/llvm/bin", stageDefaults.c_str(), {hostSdk});
        CHECK(eqList(bothGot,
                     {relocBin,
                      relocLlvmBin,
                      hostBin,
                      hostLlvmBin,
                      envBin,
                      envLlvmBin,
                      comgrStageBin,
                      llvmStageBin}),
              "host root must rank ahead of env roots (got %zu dirs)",
              bothGot.size());
    }

    // 7. sdkRootFromHipModulePath accepts <sdk>/bin/amdhip64*.dll only when <sdk>/lib/llvm/bin/LLVM-C.dll
    //    exists, rejecting System32, app-local build-tree copies without LLVM-C.dll, and relative paths.
    {
        const fs::path validSdk = root / "valid-core";
        const fs::path validBin = validSdk / "bin";
        const fs::path validLlvmBin = validSdk / "lib" / "llvm" / "bin";
        const fs::path sys32 = root / "System32";
        const fs::path appLocal = root / "app-local" / "bin";
        fs::create_directories(validBin);
        fs::create_directories(validLlvmBin);
        fs::create_directories(sys32);
        fs::create_directories(appLocal);
        {
            std::ofstream(validLlvmBin / "LLVM-C.dll") << "stub";
        }
        const fs::path gotValid = proc::sdkRootFromHipModulePath(validBin / "amdhip64_7.dll");
        CHECK(!gotValid.empty() && fs::equivalent(gotValid, validSdk, ec),
              "sdkRootFromHipModulePath failed to accept valid SDK root");
        CHECK(proc::sdkRootFromHipModulePath(sys32 / "amdhip64_7.dll").empty(),
              "sdkRootFromHipModulePath must reject System32");
        CHECK(proc::sdkRootFromHipModulePath(appLocal / "amdhip64_7.dll").empty(),
              "sdkRootFromHipModulePath must reject bin without lib/llvm/bin/LLVM-C.dll");
        CHECK(proc::sdkRootFromHipModulePath(fs::path("bin") / "amdhip64_7.dll").empty(),
              "sdkRootFromHipModulePath must reject relative paths");
    }
    // 7b. jitkc::getEnv rejects nullptr and empty variable names on every platform.
    CHECK(!jitkc::getEnv(nullptr).has_value(), "jitkc::getEnv(nullptr) must return nullopt");
    CHECK(!jitkc::getEnv("").has_value(), "jitkc::getEnv(\"\") must return nullopt");
    // 7c. getSecureEnv (names from SECURE_ENV_NAMES only): unset in secure execution (the test process is
    //     not), the plain value otherwise.
    CHECK(!jitkc::isSecureExecution(), "the test process must not run in secure execution");
    tp::setEnv("JITKC_WORKER_POOL", "3");
    CHECK(jitkc::getSecureEnv("JITKC_WORKER_POOL") == std::optional<std::string>("3"),
          "getSecureEnv must return the variable outside secure execution");
    CHECK(!jitkc::getSecureEnv("JITKC_WORKER_POOL", true).has_value(),
          "getSecureEnv must ignore the environment in secure execution");
    tp::unsetEnv("JITKC_WORKER_POOL");
    // 7d. HIP runtime names come from the one list of majors: one name per major, newest first, then the
    //     unversioned name.
    {
        const std::vector<std::string> names = jitkc::hip::runtimeLibraryNames();
        CHECK(names.size() == jitkc::hip::RUNTIME_MAJORS.size() + 1,
              "runtime names: %zu",
              names.size());
        for(size_t i = 0; i < jitkc::hip::RUNTIME_MAJORS.size() && i < names.size(); ++i)
        {
            const std::string major = std::to_string(jitkc::hip::RUNTIME_MAJORS[i]);
            CHECK(names[i].find("amdhip64") != std::string::npos
                      && (names[i].ends_with("_" + major + ".dll")
                          || names[i].ends_with(".so." + major)),
                  "runtime name %zu (%s) does not carry major %s",
                  i,
                  names[i].c_str(),
                  major.c_str());
        }
        CHECK(std::ranges::is_sorted(jitkc::hip::RUNTIME_MAJORS, std::greater<>()),
              "RUNTIME_MAJORS must be newest first");
        CHECK(jitkc::hip::RUNTIME_MAJORS.front() >= 8, "HIP 8 must be known");
    }

#if defined(_WIN32)
    // 8. Live workerDllDirectories() returns only existing absolute directories, selfDir first.
    {
        const auto live = proc::workerDllDirectories("../lib/llvm/bin");
        CHECK(!live.empty(), "workerDllDirectories() returned empty on Windows");
        if(!live.empty())
        {
            std::error_code ce;
            CHECK(fs::equivalent(live[0], gBuildDir, ce),
                  "workerDllDirectories()[0] is not executable dir: %s",
                  live[0].string().c_str());
        }
        for(const fs::path& d : live)
        {
            std::error_code ce;
            CHECK(d.is_absolute() && fs::is_directory(d, ce),
                  "workerDllDirectories() returned non-absolute or missing dir: %s",
                  d.string().c_str());
        }
    }

    // 9. loadWorkerLibrariesFrom() returns a diagnostic naming the missing DLL and every searched
    //    directory when a delay-imported DLL is absent, skips non-imported DLLs, and reports
    //    LoadLibraryExW failures when a corrupt DLL is found.
    {
        const fs::path emptyA = root / "missing-search-a";
        const fs::path emptyB = root / "missing-search-b";
        fs::create_directories(emptyA);
        fs::create_directories(emptyB);

        const std::string missingDiag = proc::loadWorkerLibrariesFrom(
            "jitkc_missing_test_999.dll", {"JITKC_MISSING_TEST_999.DLL"}, {emptyA, emptyB});
        CHECK(!missingDiag.empty()
                  && missingDiag.find("jitkc_missing_test_999.dll") != std::string::npos
                  && missingDiag.find("not found") != std::string::npos
                  && missingDiag.find(emptyA.string()) != std::string::npos
                  && missingDiag.find(emptyB.string()) != std::string::npos,
              "loadWorkerLibrariesFrom missing-DLL diagnostic wrong: %s",
              missingDiag.c_str());

        const std::string emptySearchDiag = proc::loadWorkerLibrariesFrom(
            "jitkc_missing_test_999.dll", {"JITKC_MISSING_TEST_999.DLL"}, {});
        CHECK(emptySearchDiag.find("not found (searched: nothing)") != std::string::npos,
              "loadWorkerLibrariesFrom empty-dirs diagnostic wrong: %s",
              emptySearchDiag.c_str());

        const std::string skippedDiag
            = proc::loadWorkerLibrariesFrom("jitkc_missing_test_999.dll", {"OTHER.DLL"}, {emptyA});
        CHECK(skippedDiag.empty(),
              "loadWorkerLibrariesFrom should skip non-imported DLL: %s",
              skippedDiag.c_str());

        const fs::path corruptDll = emptyA / "jitkc_corrupt_test_999.dll";
        {
            std::ofstream(corruptDll, std::ios::binary) << "x";
        }
        const std::string corruptDiag = proc::loadWorkerLibrariesFrom(
            "jitkc_corrupt_test_999.dll", {"JITKC_CORRUPT_TEST_999.DLL"}, {emptyA});
        CHECK(corruptDiag.find("LoadLibraryExW") != std::string::npos
                  && corruptDiag.find("jitkc_corrupt_test_999.dll") != std::string::npos,
              "loadWorkerLibrariesFrom corrupt-DLL diagnostic wrong: %s",
              corruptDiag.c_str());
    }

    // 10. workerEnvironment() strips any inherited JITKC_HOST_ROCM_PATH (stale, empty, or named in
    //     JITKC_WORKER_ENV_PASS) rather than forwarding unvalidated host values.
    {
        const std::optional<std::string> origPass = jitkc::getEnv("JITKC_WORKER_ENV_PASS");
        struct RestoreEnv
        {
            std::optional<std::string> prevPass;
            ~RestoreEnv()
            {
                SetEnvironmentVariableW(L"JITKC_HOST_ROCM_PATH", nullptr);
                if(prevPass.has_value())
                {
                    const fs::path p = proc::pathFromUtf8(*prevPass);
                    SetEnvironmentVariableW(L"JITKC_WORKER_ENV_PASS", p.wstring().c_str());
                }
                else
                {
                    SetEnvironmentVariableW(L"JITKC_WORKER_ENV_PASS", nullptr);
                }
            }
        };
        const RestoreEnv envGuard{.prevPass = origPass};
        const auto hasHostRootEntry = [](const std::vector<std::string>& env) {
            return std::ranges::any_of(env, [](const std::string& e) {
                const size_t eq = e.find('=');
                std::string k = eq == std::string::npos ? e : e.substr(0, eq);
                for(char& c : k)
                {
                    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                }
                return k == "JITKC_HOST_ROCM_PATH";
            });
        };

        const std::wstring staleSdk = (root / "stale-unvalidated-sdk").wstring();
        SetEnvironmentVariableW(L"JITKC_HOST_ROCM_PATH", staleSdk.c_str());
        SetEnvironmentVariableW(L"JITKC_WORKER_ENV_PASS", L"JITKC_HOST_ROCM_PATH");
        CHECK(!hasHostRootEntry(proc::workerEnvironment()),
              "workerEnvironment() must strip inherited stale JITKC_HOST_ROCM_PATH");

        SetEnvironmentVariableW(L"JITKC_HOST_ROCM_PATH", L"");
        CHECK(!hasHostRootEntry(proc::workerEnvironment()),
              "workerEnvironment() must strip inherited empty JITKC_HOST_ROCM_PATH");
    }

    // 11. jitkc::getEnv() reads the Win32 process environment directly (observing SetEnvironmentVariableW
    //     without requiring CRT _putenv_s).
    {
        constexpr const wchar_t* kVarW = L"JITKC_TEST_WIN32_ENV_SYNC";
        constexpr const char* kVarA = "JITKC_TEST_WIN32_ENV_SYNC";
        struct RestoreVar
        {
            ~RestoreVar()
            {
                SetEnvironmentVariableW(kVarW, nullptr);
            }
        };
        const RestoreVar varGuard;

        SetEnvironmentVariableW(kVarW, nullptr);
        CHECK(!jitkc::getEnv(kVarA).has_value(),
              "jitkc::getEnv must return nullopt when unset via SetEnvironmentVariableW");

        SetEnvironmentVariableW(kVarW, L"from-win32-api");
        const auto got = jitkc::getEnv(kVarA);
        CHECK(got.has_value() && *got == "from-win32-api",
              "jitkc::getEnv must observe value set via SetEnvironmentVariableW");

        // Non-ASCII UTF-8 round-trip (Latin-1 U+00E9 + CJK U+65E5 U+672C).
        SetEnvironmentVariableW(kVarW, L"caf\u00e9-\u65e5\u672c");
        const auto utf8Got = jitkc::getEnv(kVarA);
        CHECK(utf8Got.has_value() && *utf8Got == "caf\xC3\xA9-\xE6\x97\xA5\xE6\x9C\xAC",
              "jitkc::getEnv must return UTF-8 for non-ASCII Windows values");

        // Empty value read immediately after an unset lookup (which sets ERROR_ENVVAR_NOT_FOUND).
        SetEnvironmentVariableW(kVarW, L"");
        CHECK(!jitkc::getEnv("JITKC_TEST_DEFINITELY_UNSET_VAR_999").has_value(),
              "unset lookup must return nullopt");
        const auto emptyGot = jitkc::getEnv(kVarA);
        CHECK(emptyGot.has_value() && emptyGot->empty(),
              "jitkc::getEnv must distinguish empty string from stale ERROR_ENVVAR_NOT_FOUND");

        SetEnvironmentVariableW(kVarW, nullptr);
        CHECK(!jitkc::getEnv(kVarA).has_value(),
              "jitkc::getEnv must observe unset via SetEnvironmentVariableW");
    }

    // 12. Non-ASCII Windows JITKC_WORKER_PATH round-trips from UTF-8 jitkc::getEnv() through
    //     worker::withEnvironment() and worker::workerCandidates() to the exact filesystem path.
    {
        const fs::path nonAsciiDir = root / fs::path(L"caf\u00e9-\u65e5\u672c");
        const fs::path nonAsciiWorker = nonAsciiDir / "jitkc-worker.exe";
        fs::create_directories(nonAsciiDir);
        {
            std::ofstream(nonAsciiWorker, std::ios::binary) << "stub";
        }
        const std::optional<std::string> origWorker = jitkc::getEnv("JITKC_WORKER_PATH");
        struct RestoreWorkerPath
        {
            std::optional<std::string> prev;
            ~RestoreWorkerPath()
            {
                if(prev.has_value())
                {
                    const fs::path p = proc::pathFromUtf8(*prev);
                    SetEnvironmentVariableW(L"JITKC_WORKER_PATH", p.wstring().c_str());
                }
                else
                {
                    SetEnvironmentVariableW(L"JITKC_WORKER_PATH", nullptr);
                }
            }
        };
        const RestoreWorkerPath workerGuard{.prev = origWorker};
        SetEnvironmentVariableW(L"JITKC_WORKER_PATH", nonAsciiWorker.wstring().c_str());
        const auto cfg = jitkc::worker::withEnvironment({});
        const auto cands = jitkc::worker::workerCandidates(cfg);
        std::error_code ce;
        CHECK(cands.size() == 1 && fs::is_regular_file(cands[0], ce)
                  && fs::equivalent(cands[0], nonAsciiWorker, ce),
              "non-ASCII JITKC_WORKER_PATH did not resolve to the real file");
        CHECK(proc::pathToUtf8(cands[0]) == cfg.workerPath,
              "pathToUtf8 must round-trip non-CP_ACP UTF-8 worker paths without throwing");
        CHECK(
            proc::sdkRootFromHipModulePath(nonAsciiDir / "amdhip64_7.dll").empty(),
            "sdkRootFromHipModulePath must handle non-CP_ACP parent directories without throwing");

        // 13. The same non-CP_ACP directory through the C API and the HIP runtime loader.
        //     JITKC_WORKER_PATH would override a context's workerPath, so it is cleared here (the
        //     guard above restores it).
        SetEnvironmentVariableW(L"JITKC_WORKER_PATH", nullptr);
        // A runnable worker there starts, and jitkcContextJitAvailable returns its path as UTF-8.
        // It goes in a subdirectory so the unrunnable stub above keeps its name.
        const fs::path runnable = nonAsciiDir / "run" / tp::exeName("jitkc-worker");
        fs::create_directories(runnable.parent_path());
        fs::copy_file(
            proc::pathFromUtf8(gWorker), runnable, fs::copy_options::overwrite_existing, ce);
        CHECK(!ce, "copying %s: %s", gWorker.c_str(), ce.message().c_str());
        const std::string runnableUtf8 = proc::pathToUtf8(runnable);
        {
            jitkcContext_t* c = makeCtx({.workerPath = runnableUtf8});
            jitkcDiag_t* d = nullptr;
            const char* got = nullptr;
            const jitkcStatus_t st = jitkcContextJitAvailable(c, &got, &d);
            CHECK(st == JITKC_STATUS_SUCCESS && got != nullptr && runnableUtf8 == got,
                  "non-ASCII workerPath: %d '%s' %s",
                  st,
                  (got != nullptr) ? got : "",
                  (d != nullptr) ? jitkcDiagMessage(d) : "");
            jitkcDiagDestroy(d);
            jitkcContextDestroy(c);
        }
        // An unrunnable file there is a spawn failure whose diagnostic names it, not an internal error.
        {
            const std::string stubUtf8 = proc::pathToUtf8(nonAsciiWorker);
            jitkcContext_t* c = makeCtx({.workerPath = stubUtf8});
            jitkcDiag_t* d = nullptr;
            const char* got = nullptr;
            const jitkcStatus_t st = jitkcContextJitAvailable(c, &got, &d);
            const std::string msg = (d != nullptr) ? jitkcDiagMessage(d) : "";
            CHECK(st == JITKC_STATUS_WORKER_ERROR && msg.find(stubUtf8) != std::string::npos,
                  "unrunnable non-ASCII workerPath: %d %s",
                  st,
                  msg.c_str());
            jitkcDiagDestroy(d);
            jitkcContextDestroy(c);
        }
        // A descriptor there loads through the C API's UTF-8 descriptorPath, and its relative
        // module_paths resolve under that directory (the module search decodes UTF-8 too).
        {
            const fs::path fixture = proc::pathFromUtf8(gKernels) / ".." / "diagnostics";
            const fs::path modDir = nonAsciiDir / "mod";
            fs::create_directories(modDir);
            for(const char* f : {"mod.jitkcd.json", "mod.jitkc"})
            {
                fs::copy_file(fixture / f, modDir / f, fs::copy_options::overwrite_existing, ce);
                CHECK(!ce, "copying %s: %s", f, ce.message().c_str());
            }
            fs::copy(fixture / "modules",
                     modDir / "modules",
                     fs::copy_options::recursive | fs::copy_options::overwrite_existing,
                     ce);
            CHECK(!ce, "copying modules: %s", ce.message().c_str());
            jitkcContext_t* c = makeCtx({});
            const Res r = compileDesc(c, proc::pathToUtf8(modDir / "mod.jitkcd.json"), "gfx1151");
            CHECK(r.st == JITKC_STATUS_SUCCESS && r.md.find("diagmod.good") != std::string::npos,
                  "non-ASCII descriptorPath with module_paths: %d %s",
                  r.st,
                  r.diag.c_str());
            jitkcContextDestroy(c);
        }
        // A digest-pinned jitkc_modules bundle beside that descriptor is read: a pin that does not
        // match the module is refused instead of the module being taken unpinned.
        {
            const fs::path modDir = nonAsciiDir / "mod";
            const fs::path bundle = modDir / "jitkc_modules";
            fs::create_directories(bundle / "diagmod");
            fs::copy_file(modDir / "modules" / "diagmod" / "good.lua",
                          bundle / "diagmod" / "good.lua",
                          fs::copy_options::overwrite_existing,
                          ce);
            CHECK(!ce, "copying good.lua: %s", ce.message().c_str());
            std::ofstream(bundle / "digests.json", std::ios::binary)
                << R"({"modules":{"diagmod.good":"0000"}})";
            jitkcContext_t* c = makeCtx({});
            const Res r = compileDesc(c, proc::pathToUtf8(modDir / "mod.jitkcd.json"), "gfx1151");
            CHECK(r.st != JITKC_STATUS_SUCCESS
                      && r.diag.find("does not have the digest") != std::string::npos,
                  "non-ASCII module bundle pin: %d %s",
                  r.st,
                  r.diag.c_str());
            jitkcContextDestroy(c);
            fs::remove_all(bundle, ce);
        }
        // A non-ASCII kernel file name and a non-ASCII context stdDir: "std.*" imports resolve
        // under that directory, its VERSION is read, and every reported path is UTF-8.
        {
            const fs::path probeDir = nonAsciiDir / "stdprobe";
            const fs::path stdDir = nonAsciiDir / "std";
            fs::create_directories(probeDir);
            fs::create_directories(stdDir);
            std::ofstream(stdDir / "VERSION", std::ios::binary) << "9.9.9-nonascii\n";
            std::ofstream(stdDir / "shadowtest.lua", std::ios::binary) << "return {}\n";
            const std::string kernelName
                = reinterpret_cast<const char*>(u8"k\u00e9rnel-\u65e5\u672c.jitkc");
            std::ofstream(probeDir / proc::pathFromUtf8(kernelName), std::ios::binary)
                << "kernel: stdprobe\nlanguage: jkl\ncode:\n"
                   "  jitkc.import(\"std.shadowtest\")\n"
                   "  x[jitkc.thread_id(0)] = 1.0\n";
            const json descriptor
                = {{"schema", "jitkc.descriptor/v0"},
                   {"name", "stdprobe"},
                   {"kernel", kernelName},
                   {"params", json::array({{{"name", "x"}, {"type", "ptr<f32,global>"}}})},
                   {"launch", {{"workgroup", json::array({64})}, {"grid", json::array({"1"})}}}};
            std::ofstream(probeDir / "stdprobe.jitkcd.json", std::ios::binary) << descriptor.dump();
            const std::string stdUtf8 = proc::pathToUtf8(stdDir);
            jitkcContext_t* c = makeCtx({.stdDir = stdUtf8});
            jitkcKernel_t* k = nullptr;
            jitkcDiag_t* d = nullptr;
            const jitkcStatus_t st = jitkcKernelLoadFile(
                c, proc::pathToUtf8(probeDir / "stdprobe.jitkcd.json").c_str(), &k, &d);
            CHECK(st == JITKC_STATUS_SUCCESS,
                  "non-ASCII kernel file name: %d %s",
                  st,
                  (d != nullptr) ? jitkcDiagMessage(d) : "");
            jitkcDiagDestroy(d);
            d = nullptr;
            if(st == JITKC_STATUS_SUCCESS)
            {
                const char* mj = nullptr;
                const jitkcStatus_t ms = jitkcKernelModulesJson(c, k, &mj, &d);
                const json mods = (ms == JITKC_STATUS_SUCCESS) ? json::parse(mj) : json();
                const bool found
                    = mods.contains("modules")
                      && std::ranges::any_of(mods["modules"], [&](const json& m) {
                             return m["name"] == "std.shadowtest"
                                    && m["path"].get<std::string>().starts_with(stdUtf8);
                         });
                CHECK(found && mods["std_version"] == "9.9.9-nonascii",
                      "non-ASCII stdDir: %d %s %s",
                      ms,
                      (mj != nullptr) ? mj : "",
                      (d != nullptr) ? jitkcDiagMessage(d) : "");
                jitkcDiagDestroy(d);
                d = nullptr;
                jitkcKernelDestroy(k);
            }
            // A missing non-ASCII kernel file is an I/O error that names the file in UTF-8.
            json missing = descriptor;
            missing["kernel"] = reinterpret_cast<const char*>(u8"m\u00e9ss-\u65e5\u672c.jitkc");
            std::ofstream(probeDir / "missing.jitkcd.json", std::ios::binary) << missing.dump();
            k = nullptr;
            const jitkcStatus_t mst = jitkcKernelLoadFile(
                c, proc::pathToUtf8(probeDir / "missing.jitkcd.json").c_str(), &k, &d);
            const std::string msg = (d != nullptr) ? jitkcDiagMessage(d) : "";
            CHECK(mst == JITKC_STATUS_IO_ERROR
                      && msg.find(missing["kernel"].get<std::string>()) != std::string::npos,
                  "missing non-ASCII kernel file: %d %s",
                  mst,
                  msg.c_str());
            jitkcDiagDestroy(d);
            jitkcKernelDestroy(k);
            jitkcContextDestroy(c);
        }
        // An ANSI (CP_ACP) descriptorPath that is not valid UTF-8 still loads through the documented
        // fallback. Needs a non-UTF-8 code page and a name it can represent whose bytes are not UTF-8.
        if(GetACP() != CP_UTF8)
        {
            std::string ansiPath;
            fs::path ansiDir;
            for(const wchar_t* name :
                {L"ansi-caf\u00e9", L"ansi-\u65e5\u672c", L"ansi-\u00fc\u00f1"})
            {
                const fs::path dir = root / name;
                const std::wstring w = (dir / "mod.jitkcd.json").wstring();
                BOOL lossy = FALSE;
                const int n = WideCharToMultiByte(CP_ACP,
                                                  WC_NO_BEST_FIT_CHARS,
                                                  w.data(),
                                                  static_cast<int>(w.size()),
                                                  nullptr,
                                                  0,
                                                  nullptr,
                                                  &lossy);
                if(n <= 0 || lossy)
                {
                    continue;
                }
                std::string bytes(static_cast<size_t>(n), '\0');
                WideCharToMultiByte(CP_ACP,
                                    WC_NO_BEST_FIT_CHARS,
                                    w.data(),
                                    static_cast<int>(w.size()),
                                    bytes.data(),
                                    n,
                                    nullptr,
                                    nullptr);
                if(MultiByteToWideChar(CP_UTF8,
                                       MB_ERR_INVALID_CHARS,
                                       bytes.data(),
                                       static_cast<int>(bytes.size()),
                                       nullptr,
                                       0)
                   > 0)
                {
                    continue; // these bytes would be read as UTF-8
                }
                ansiPath = std::move(bytes);
                ansiDir = dir;
                break;
            }
            if(ansiPath.empty())
            {
                std::printf(
                    "  dll_dirs: no ANSI test name for code page %u; ANSI fallback not checked\n",
                    GetACP());
            }
            else
            {
                const fs::path fixture = proc::pathFromUtf8(gKernels) / ".." / "diagnostics";
                fs::create_directories(ansiDir);
                for(const char* f : {"mod.jitkcd.json", "mod.jitkc"})
                {
                    fs::copy_file(
                        fixture / f, ansiDir / f, fs::copy_options::overwrite_existing, ce);
                    CHECK(!ce, "copying %s: %s", f, ce.message().c_str());
                }
                fs::copy(fixture / "modules",
                         ansiDir / "modules",
                         fs::copy_options::recursive | fs::copy_options::overwrite_existing,
                         ce);
                CHECK(!ce, "copying modules: %s", ce.message().c_str());
                jitkcContext_t* c = makeCtx({});
                const Res r = compileDesc(c, ansiPath, "gfx1151");
                CHECK(r.st == JITKC_STATUS_SUCCESS
                          && r.md.find("diagmod.good") != std::string::npos,
                      "ANSI descriptorPath (code page %u): %d %s",
                      GetACP(),
                      r.st,
                      r.diag.c_str());
                jitkcContextDestroy(c);
            }
        }
        // JITKC_HIP_RUNTIME naming a DLL there is loaded; it lacks the HIP entry points, so the error
        // says so instead of "could not be loaded". The runtime is resolved once per process, and
        // nothing else in this test binary loads it.
        std::array<wchar_t, MAX_PATH> sysDir{};
        const UINT sysLen = GetSystemDirectoryW(sysDir.data(), static_cast<UINT>(sysDir.size()));
        const fs::path notHip = nonAsciiDir / "notahip.dll";
        fs::copy_file(fs::path(std::wstring(sysDir.data(), sysLen)) / "version.dll",
                      notHip,
                      fs::copy_options::overwrite_existing,
                      ce);
        CHECK(!ce, "copying version.dll: %s", ce.message().c_str());
        const std::optional<std::string> origHip = jitkc::getEnv("JITKC_HIP_RUNTIME");
        SetEnvironmentVariableW(L"JITKC_HIP_RUNTIME", notHip.wstring().c_str());
        std::string hipErr;
        const jitkc::hip::Api* hipApi = jitkc::hip::api(hipErr);
        CHECK(hipApi == nullptr && hipErr.find("lacks hipGetDevice") != std::string::npos
                  && hipErr.find("could not be loaded") == std::string::npos,
              "non-ASCII JITKC_HIP_RUNTIME: %s",
              hipErr.c_str());
        SetEnvironmentVariableW(L"JITKC_HIP_RUNTIME",
                                origHip ? proc::pathFromUtf8(*origHip).wstring().c_str() : nullptr);
    }
#endif
    return 0;
}

int run(int argc, char** argv)
{
    if(argc < 3)
    {
        std::fprintf(
            stderr,
            "usage: jitkc_test_worker "
            "{api_checks|faults|gating|equivalence|concurrency|unavailable|hostdeath|fds|junk|env|"
            "secure_env|"
            "cache|shared|dll_dirs|overhead|all} "
            "<kernels-dir> [args]\n");
        return 2;
    }
    const std::string cmd = argv[1];
    gKernels = argv[2];
    gBuildDir = tp::selfExe().parent_path();
    const auto envPath = [](const char* name, const char* fallback) {
        const std::optional<std::string> v = jitkc::getEnv(name);
        return (v && !v->empty()) ? *v : (gBuildDir / tp::exeName(fallback)).string();
    };
    gWorker = envPath("JITKC_WORKER_PATH", "jitkc-worker");
    gFaultsWorker = envPath("JITKC_WORKER_TESTFAULTS_PATH", "jitkc-worker-testfaults");
    // The tests choose their worker settings themselves.
    for(const char* v : {"JITKC_WORKER_PATH",
                         "JITKC_WORKER_POOL",
                         "JITKC_WORKER_DEADLINE_MS",
                         "JITKC_WORKER_MEMORY_MB"})
    {
        tp::unsetEnv(v);
    }
    if(cmd == "inprocess" && argc == 5)
    {
        return inProcessChild(argv[3], argv[4]);
    }
    if(cmd == "hostdeath-child")
    {
        return hostDeathChild(argc > 3 ? argv[3] : "hang");
    }
    const bool all = cmd == "all";
    // A mode name that matches no test runs nothing; it must not report "0 failure(s)".
    static constexpr std::array<const char*, 15> MODES = {"api_checks",
                                                          "faults",
                                                          "gating",
                                                          "unavailable",
                                                          "fds",
                                                          "junk",
                                                          "env",
                                                          "secure_env",
                                                          "cache",
                                                          "shared",
                                                          "dll_dirs",
                                                          "hostdeath",
                                                          "equivalence",
                                                          "concurrency",
                                                          "overhead"};
    if(!all && std::ranges::find(MODES, cmd) == MODES.end())
    {
        std::fprintf(stderr, "FAIL: unknown mode '%s'; modes: all", cmd.c_str());
        for(const char* m : MODES)
        {
            std::fprintf(stderr, " %s", m);
        }
        std::fprintf(stderr, "\n");
        return 2;
    }
    if(all || cmd == "api_checks")
    {
        testApiChecks();
    }
    if(all || cmd == "faults")
    {
        testFaults();
    }
    if(all || cmd == "gating")
    {
        testGating();
    }
    if(all || cmd == "unavailable")
    {
        testUnavailable();
    }
    if(all || cmd == "fds")
    {
        testFds();
    }
    if(all || cmd == "junk")
    {
        testJunk();
    }
    if(all || cmd == "env")
    {
        testEnv();
    }
    if(all || cmd == "secure_env")
    {
        testSecureEnv();
    }
    if(all || cmd == "cache")
    {
        testCache();
    }
    if(all || cmd == "shared")
    {
        testShared();
    }
    if(all || cmd == "dll_dirs")
    {
        testDllDirs();
    }
    if(all || cmd == "hostdeath")
    {
        testHostDeath();
    }
    if(all || cmd == "equivalence")
    {
        std::vector<std::string> targets;
        for(int i = 3; i < argc; ++i)
        {
            targets.emplace_back(argv[i]);
        }
        if(targets.empty())
        {
            targets = {"gfx1151", "gfx11-generic", "gfx942", "gfx950"};
        }
        testEquivalence(targets);
    }
    if(all || cmd == "concurrency")
    {
        testConcurrency(argc > 3 && !all ? std::atoi(argv[3]) : 8,
                        argc > 4 && !all ? std::atoi(argv[4]) : 2);
    }
    if(all || cmd == "overhead")
    {
        testOverhead();
    }
    std::printf("%s: %d failure(s)\n", cmd.c_str(), gFailures);
    return gFailures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return run(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "jitkc_test_worker: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "jitkc_test_worker: unknown exception\n");
    }
    return 1;
}
