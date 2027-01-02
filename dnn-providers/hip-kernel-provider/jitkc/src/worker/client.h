// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Host side of the compile worker: a lazily started, thread-safe pool of supervised
// `jitkc-worker` processes, the per-process negative cache and the log sink.
//
// No LLVM is called here: the content key uses the toolchain string the worker reported in its hello
// frame, and generation and code generation run only in the worker. The C API library compiles only
// through workers; when none can be started, a compile fails ("JIT unavailable", Failure::SPAWN). So
// does jitkc. A program that links the compiler library itself may give a pool a LocalCompiler instead,
// so that its requests run in that process: tests, and jitkc bir (the front end only, no code generation).
#pragma once

#include "core/compiler.h"
#include "worker/protocol.h"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace jitkc::worker
{

// The code generator of this process, for programs that link the compiler library. Never set in
// libjitkc: it has no code generator.
struct LocalCompiler
{
    std::string toolchain; // codegen::toolchainVersion() of this process
    std::function<Stage(const CompileRequest&, const PreparedCompile&, Artifact&, std::string&)>
        compile;
};

struct Config
{
    std::string workerPath; // empty: searched (workerCandidates)
    unsigned poolSize = 2;
    uint32_t deadlineMs = 120000; // per request
    uint32_t startupMs = 20000; // spawn to hello
    uint64_t memoryCapBytes = 4ull << 30; // address space per worker
    std::shared_ptr<const LocalCompiler> local; // set: compile in this process, never in a worker
};
// The environment overrides the options: JITKC_WORKER_PATH, JITKC_WORKER_POOL (at most MAX_POOL),
// JITKC_WORKER_DEADLINE_MS (at most MAX_DEADLINE_MS) and JITKC_WORKER_MEMORY_MB (at most MAX_MEMORY_MB); a larger
// value is the maximum, a malformed one is ignored. In secure execution (core/secure_env.h) none of them is
// read.
constexpr unsigned MAX_POOL = 64;
constexpr uint64_t MAX_DEADLINE_MS = uint64_t(24) * 60 * 60 * 1000; // a day
constexpr uint64_t MAX_MEMORY_MB = uint64_t(1) << 20; // 1 TiB
Config withEnvironment(Config c);
// The same, with `secure` in place of isSecureExecution() (tests).
Config withEnvironment(Config c, bool secure);

struct Stats
{
    uint64_t spawns = 0, spawnFailures = 0, requests = 0, failures = 0, negativeHits = 0,
             cacheHits = 0;
    uint64_t roundTripMicros = 0, workerMicros = 0; // sums over requests answered by a worker
    uint64_t lastStartupMicros = 0; // spawn -> hello of the most recent worker
    uint64_t retired = 0; // workers that exited by design after a compile that set LLVM options
};

// What a compile returned besides the artifact.
struct Outcome
{
    Stage stage = Stage::OK;
    Failure failure = Failure::NONE;
    std::string diag;
    bool fromNegativeCache = false;
    bool inWorker = false; // compiled (or failed) in a worker process
    bool fromCache = false; // served by the in-process artifact cache
};

class Pool
{
public:
    explicit Pool(Config c); // c already has the environment applied
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    // Compiles `req` in a worker (or with the LocalCompiler, when the pool has one). Thread-safe.
    Outcome compile(const CompileRequest& req, Artifact& out);
    // The content key `req` would get (jitkcCompileKey): prepareCompile with the code generator's toolchain
    // (the LocalCompiler's, or the workers'; a worker is started once to learn it). No compile runs.
    Outcome key(const CompileRequest& req, std::string& key);

    // Starts a worker (or reuses an idle one) to show that compiles can run: true with the worker's
    // executable in exe ("" for a pool with a LocalCompiler), else false with the reason in err.
    bool probe(std::string& exe, std::string& err);

    const Config& config() const
    {
        return _config;
    }
    Stats stats() const;
    std::vector<uint64_t> workerPids() const; // idle and busy workers alive now

private:
    struct Worker;
    std::unique_ptr<Worker> acquire(std::string& err);
    void release(std::unique_ptr<Worker> w, bool healthy);
    std::unique_ptr<Worker> spawnWorker(std::string& err);
    Outcome local(const CompileRequest& req, Artifact& out);
    Outcome viaWorker(const CompileRequest& req, Artifact& out);

    const Config _config;
    mutable std::mutex _mutex;
    std::condition_variable _cv;
    std::vector<std::unique_ptr<Worker>> _idle;
    std::vector<uint64_t> _busyPids;
    unsigned _live = 0;
    bool _spawnLogged = false;
    std::string _toolchain; // from the first hello
    std::string _workerExe; // the executable the last started worker ran
    Stats _stats;
    uint64_t _nextId = 1;
};

// Where a pool looks for jitkc-worker, in order: the configured path alone when there is one
// (JITKC_WORKER_PATH, else jitkcContextOptions_t.workerPath); otherwise the directory of the library
// (or of the program that links the client), the directory of the running executable, and the
// directory jitkc installs the worker to. The first that exists is used.
std::vector<std::filesystem::path> workerCandidates(const Config& c);

// The pool for this configuration, shared by every context in the process that asks for the same
// one, so N contexts do not start N x poolSize workers. It goes away with the last such context. A
// configuration with a LocalCompiler gets a pool of its own.
std::shared_ptr<Pool> sharedPool(const Config& c);

// Process-wide in-process artifact cache: content key -> artifact, for compiles that ask for no
// emitted text, bounded (ARTIFACT_CACHE_BYTES; oldest entries go first). Persistent caches belong to the
// consumer (jitkcArtifactLoad + the key). Pools with a LocalCompiler (tests, jitkc bir) do not use it.
void artifactCacheClear();
size_t artifactCacheSize();

// Process-wide negative cache: content key -> the failure, for the life of the process (or until
// cleared), so a failing kernel is not recompiled on every plan build.
void negativeCacheClear();
size_t negativeCacheSize();

// Process-wide log sink. Default: warnings and errors to stderr, prefixed "jitkc: ".
enum LogLevel
{
    LOG_ERROR = 0,
    LOG_WARN = 1,
    LOG_INFO = 2
};
using LogFn = void (*)(int level, const char* message, void* user);
void setLogCallback(LogFn fn, void* user);
void log(int level, const std::string& message);

// Test-only (tests/worker): the fault this thread's next worker requests carry. Not reachable
// from the C API; a production worker refuses any request carrying a fault.
void setThreadTestFault(TestFault f);

} // namespace jitkc::worker
