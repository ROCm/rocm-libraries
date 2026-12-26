// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "worker/client.h"

#include "core/env.h"
#include "core/immortal.h"
#include "core/input_limits.h"
#include "core/sanitizers.h"
#include "core/secure_env.h"
#include "worker/process.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <map>
#include <unordered_map>

namespace jitkc::worker
{

namespace
{

using Clock = std::chrono::steady_clock;

// Worker exit codes with a meaning (tools/jitkc_worker.cpp).
constexpr int EXIT_OUT_OF_MEMORY = 86;

// ---- log ---------------------------------------------------------------------------------------

std::mutex& logMutex()
{
    static std::mutex s_m;
    return s_m;
}
LogFn gLogFn = nullptr;
void* gLogUser = nullptr;

// ---- negative cache ------------------------------------------------------------------------

struct Negative
{
    Stage stage;
    Failure failure;
    std::string diag;
};
constexpr size_t NEGATIVE_CAP = 1 << 14; // entries; past this, new failures are not remembered

std::mutex& negMutex()
{
    static std::mutex s_m;
    return s_m;
}
std::unordered_map<std::string, Negative>& negMap()
{
    static std::unordered_map<std::string, Negative> s_m;
    return s_m;
}

bool negativeLookup(const std::string& key, Outcome& o)
{
    const std::lock_guard<std::mutex> l(negMutex());
    const auto it = negMap().find(key);
    if(it == negMap().end())
    {
        return false;
    }
    o.stage = it->second.stage;
    o.failure = it->second.failure;
    o.diag = it->second.diag;
    o.fromNegativeCache = true;
    return true;
}

void negativeRecord(const std::string& key, const Outcome& o)
{
    if(key.empty() || o.stage == Stage::OK)
    {
        return;
    }
    const std::lock_guard<std::mutex> l(negMutex());
    if(negMap().size() < NEGATIVE_CAP)
    {
        negMap().emplace(key, Negative{.stage = o.stage, .failure = o.failure, .diag = o.diag});
    }
}

// ---- in-process artifact cache ------------------------------------------------------------

constexpr size_t ARTIFACT_CACHE_BYTES = size_t(256)
                                        << 20; // code objects + metadata; oldest evicted first

struct ArtifactCache
{
    std::mutex m;
    std::unordered_map<std::string, std::shared_ptr<const Artifact>> map;
    std::list<std::string> order; // insertion order, for eviction (an empty list holds no heap)
    size_t bytes = 0;
};
// Never destroyed (hosts may compile during exit), emptied when the library unloads (core/immortal.h).
Immortal<ArtifactCache> gArtCache;
ArtifactCache& artCache()
{
    return gArtCache.get();
}

// The pools sharedPool() hands out, by configuration (weak: a pool ends with its last context).
struct PoolRegistry
{
    std::mutex m;
    std::map<std::string, std::weak_ptr<Pool>> pools;
};
Immortal<PoolRegistry> gPools;

void releaseClientCaches()
{
    if(ArtifactCache* c = gArtCache.created())
    {
        const std::lock_guard<std::mutex> l(c->m);
        c->map = {}; // assigning frees the buckets too; clear() keeps them
        c->order.clear();
        c->bytes = 0;
    }
    if(PoolRegistry* r = gPools.created())
    {
        const std::lock_guard<std::mutex> l(r->m);
        r->pools.clear();
    }
}
const ReleaseAtUnload RELEASE_CLIENT_CACHES(&releaseClientCaches);
size_t artBytes(const Artifact& a)
{
    return a.codeObject.size() + a.metadataJson.size() + 256;
}

thread_local TestFault tlTestFault = TestFault::NONE;

// The in-process cache serves only requests that want no emitted text (those keep BIR/LLVM/ISA the
// cached artifact may lack), and never a test-fault request (the fault must reach a worker).
bool memCacheable(const CompileRequest& req)
{
    return !req.emitBir && !req.emitLlvm && !req.emitIsa && tlTestFault == TestFault::NONE;
}

bool artifactLookup(const std::string& key, Artifact& out)
{
    ArtifactCache& c = artCache();
    const std::lock_guard<std::mutex> l(c.m);
    const auto it = c.map.find(key);
    if(it == c.map.end())
    {
        return false;
    }
    out = *it->second;
    return true;
}

void artifactStore(const std::string& key, const Artifact& a)
{
    const size_t n = artBytes(a);
    if(key.empty() || n > ARTIFACT_CACHE_BYTES / 4)
    {
        return;
    }
    auto copy = std::make_shared<const Artifact>(a);
    ArtifactCache& c = artCache();
    const std::lock_guard<std::mutex> l(c.m);
    if(c.map.contains(key))
    {
        return;
    }
    while(c.bytes + n > ARTIFACT_CACHE_BYTES && !c.order.empty())
    {
        const auto it = c.map.find(c.order.front());
        if(it != c.map.end())
        {
            c.bytes -= artBytes(*it->second);
            c.map.erase(it);
        }
        c.order.pop_front();
    }
    c.map.emplace(key, std::move(copy));
    c.order.push_back(key);
    c.bytes += n;
}

std::string firstLine(const std::string& s)
{
    const size_t nl = s.find('\n');
    const std::string l = nl == std::string::npos ? s : s.substr(0, nl) + " ...";
    return l.size() > 400 ? l.substr(0, 400) + " ..." : l;
}

// A decimal setting, at most `max`; `fallback` when unset, malformed or (secure) in secure execution.
uint64_t envU64(jitkc::SecureEnvName name, uint64_t fallback, uint64_t max, bool secure)
{
    const std::optional<std::string> v = jitkc::getSecureEnv(name, secure);
    if(!v || v->empty())
    {
        return fallback;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v->c_str(), &end, 10);
    if(end == nullptr || *end != 0 || (*v)[0] == '-')
    {
        return fallback;
    }
    return errno == ERANGE ? max : std::min<uint64_t>(n, max);
}

} // namespace

Config withEnvironment(Config c)
{
    return withEnvironment(std::move(c), isSecureExecution());
}

Config withEnvironment(Config c, bool secure)
{
    if(const auto v = jitkc::getSecureEnv("JITKC_WORKER_PATH", secure); v && !v->empty())
    {
        c.workerPath = *v;
    }
    c.poolSize = static_cast<unsigned>(envU64("JITKC_WORKER_POOL", c.poolSize, MAX_POOL, secure));
    c.deadlineMs = static_cast<uint32_t>(
        envU64("JITKC_WORKER_DEADLINE_MS", c.deadlineMs, MAX_DEADLINE_MS, secure));
    if(const uint64_t mb = envU64("JITKC_WORKER_MEMORY_MB", 0, MAX_MEMORY_MB, secure))
    {
        c.memoryCapBytes = mb << 20;
    }
    if(c.poolSize == 0)
    {
        c.poolSize = 1;
    }
    c.poolSize = std::min<unsigned int>(c.poolSize, MAX_POOL);
    return c;
}

std::shared_ptr<Pool> sharedPool(const Config& c)
{
    const std::string key = c.workerPath + "|" + std::to_string(c.poolSize) + "|"
                            + std::to_string(c.deadlineMs) + "|" + std::to_string(c.startupMs) + "|"
                            + std::to_string(c.memoryCapBytes);
    if(c.local)
    {
        return std::make_shared<Pool>(c);
    }
    PoolRegistry& r = gPools.get();
    const std::lock_guard<std::mutex> l(r.m);
    if(auto p = r.pools[key].lock())
    {
        return p;
    }
    auto p = std::make_shared<Pool>(c);
    r.pools[key] = p;
    return p;
}

void artifactCacheClear()
{
    ArtifactCache& c = artCache();
    const std::lock_guard<std::mutex> l(c.m);
    c.map.clear();
    c.order.clear();
    c.bytes = 0;
}

size_t artifactCacheSize()
{
    ArtifactCache& c = artCache();
    const std::lock_guard<std::mutex> l(c.m);
    return c.map.size();
}

void negativeCacheClear()
{
    const std::lock_guard<std::mutex> l(negMutex());
    negMap().clear();
}

size_t negativeCacheSize()
{
    const std::lock_guard<std::mutex> l(negMutex());
    return negMap().size();
}

void setLogCallback(LogFn fn, void* user)
{
    const std::lock_guard<std::mutex> l(logMutex());
    gLogFn = fn;
    gLogUser = user;
}

void log(int level, const std::string& message)
{
    const std::lock_guard<std::mutex> l(logMutex());
    if(gLogFn != nullptr)
    {
        gLogFn(level, message.c_str(), gLogUser);
        return;
    }
    if(level <= LOG_WARN)
    {
        std::fprintf(stderr, "jitkc: %s\n", message.c_str());
    }
}

void setThreadTestFault(TestFault f)
{
    tlTestFault = f;
}

// ---- pool --------------------------------------------------------------------------------------

struct Pool::Worker
{
    std::unique_ptr<proc::Child> child;
    Hello hello;
};

Pool::Pool(Config c)
    : _config(std::move(c))
{
}

Pool::~Pool()
{
    std::vector<std::unique_ptr<Worker>> idle;
    {
        const std::lock_guard<std::mutex> l(_mutex);
        idle.swap(_idle);
    }
    idle.clear(); // each Child closes its channel (EOF: the worker exits) and reaps
}

Stats Pool::stats() const
{
    const std::lock_guard<std::mutex> l(_mutex);
    return _stats;
}

std::vector<uint64_t> Pool::workerPids() const
{
    const std::lock_guard<std::mutex> l(_mutex);
    std::vector<uint64_t> pids = _busyPids;
    for(const auto& w : _idle)
    {
        pids.push_back(w->child->pid());
    }
    return pids;
}

std::vector<std::filesystem::path> workerCandidates(const Config& c)
{
    if(!c.workerPath.empty())
    {
        return {proc::pathFromUtf8(
            c.workerPath)}; // JITKC_WORKER_PATH, else the context's workerPath: nothing else
    }
    std::vector<std::filesystem::path> out;
    const auto add = [&](const std::filesystem::path& dir) {
        if(dir.empty())
        {
            return;
        }
        const std::filesystem::path p = dir / proc::workerFileName();
        if(std::ranges::find(out, p) == out.end())
        {
            out.push_back(p);
        }
    };
    add(proc::moduleDirectory()); // beside the library (or the program linking the client)
    add(proc::executableDirectory()); // beside the executable (a test binary, a tool)
#ifdef JITKC_INSTALL_WORKER_DIR
    add(std::filesystem::path(JITKC_INSTALL_WORKER_DIR)); // where jitkc installs it
#endif
    return out;
}

static std::filesystem::path findWorker(const Config& c, std::string& searched)
{
    const auto list = workerCandidates(c);
    searched.clear();
    for(const auto& p : list)
    {
        searched += (searched.empty() ? "" : ", ") + proc::pathToUtf8(p);
        std::error_code ec;
        if(std::filesystem::is_regular_file(p, ec))
        {
            return p;
        }
    }
    return list.size() == 1 ? list.front() : std::filesystem::path();
}

std::unique_ptr<Pool::Worker> Pool::spawnWorker(std::string& err)
{
    std::string searched;
    const std::filesystem::path exe = findWorker(_config, searched);
    if(exe.empty())
    {
        err = std::string(proc::workerFileName()) + " not found (searched: " + searched
              + "; set JITKC_WORKER_PATH)";
        return nullptr;
    }
    const auto t0 = Clock::now();
    proc::SpawnOptions so;
    so.exe = exe;
    // None in a sanitizer build (core/sanitizers.h): its shadow mappings count against the cap.
    so.memoryCapBytes = effectiveMemoryCap(_config.memoryCapBytes);
    auto child = proc::spawn(so, err);
    if(!child)
    {
        return nullptr;
    }
    // Hello: the first frame, bounded and checked like any other.
    const auto deadline = t0 + std::chrono::milliseconds(_config.startupMs);
    std::array<uint8_t, HEADER_BYTES> hdr{};
    const auto io = child->read(hdr.data(), hdr.size(), deadline);
    if(io != proc::Child::Io::OK)
    {
        const proc::ExitStatus st = io == proc::Child::Io::TIMEOUT
                                        ? child->kill()
                                        : child->reap(std::chrono::milliseconds(2000));
        err = "worker " + proc::pathToUtf8(exe) + " did not say hello ("
              + (io == proc::Child::Io::TIMEOUT
                     ? "no reply within " + std::to_string(_config.startupMs) + " ms"
                     : st.text)
              + ")";
        return nullptr;
    }
    FrameType type;
    uint32_t len = 0;
    uint32_t sum = 0;
    if(const auto e = decodeHeader(hdr.data(), MAX_HELLO_BYTES, type, len, sum);
       !e.empty() || type != FrameType::HELLO)
    {
        child->kill();
        err = "worker " + proc::pathToUtf8(exe) + ": "
              + (e.empty() ? "first frame is not a hello" : e);
        return nullptr;
    }
    std::vector<uint8_t> payload(len);
    if(child->read(payload.data(), len, deadline) != proc::Child::Io::OK
       || fnv1a32(payload.data(), len) != sum)
    {
        child->kill();
        err = "worker " + proc::pathToUtf8(exe) + ": truncated or corrupt hello";
        return nullptr;
    }
    auto w = std::make_unique<Worker>();
    if(const auto e = decodeHello(payload, w->hello); !e.empty())
    {
        child->kill();
        err = "worker " + proc::pathToUtf8(exe) + ": " + e;
        return nullptr;
    }
    if(w->hello.protocol != PROTOCOL_VERSION || w->hello.buildId != buildId())
    {
        child->kill();
        err = "worker " + proc::pathToUtf8(exe) + " speaks protocol "
              + std::to_string(w->hello.protocol) + " build '" + w->hello.buildId
              + "'; this library needs protocol " + std::to_string(PROTOCOL_VERSION) + " build '"
              + buildId() + "'";
        return nullptr;
    }
    w->child = std::move(child);
    {
        const std::lock_guard<std::mutex> l(_mutex);
        ++_stats.spawns;
        _stats.lastStartupMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
        if(_toolchain.empty())
        {
            _toolchain = w->hello.toolchain;
        }
        _workerExe = proc::pathToUtf8(exe);
    }
    log(LOG_INFO,
        "compile worker " + std::to_string(w->hello.pid) + " started (" + proc::pathToUtf8(exe)
            + ")");
    return w;
}

std::unique_ptr<Pool::Worker> Pool::acquire(std::string& err)
{
    std::unique_lock<std::mutex> l(_mutex);
    for(;;)
    {
        if(!_idle.empty())
        {
            auto w = std::move(_idle.back());
            _idle.pop_back();
            _busyPids.push_back(w->child->pid());
            return w;
        }
        if(_live < _config.poolSize)
        {
            ++_live;
            l.unlock();
            auto w = spawnWorker(err);
            l.lock();
            if(w)
            {
                _busyPids.push_back(w->child->pid());
                return w;
            }
            --_live;
            ++_stats.spawnFailures;
            _cv.notify_one();
            if(!_spawnLogged)
            {
                _spawnLogged = true;
                l.unlock();
                log(LOG_WARN,
                    "JIT unavailable: no compile worker could be started (" + err
                        + "); compiles fail until one can (jitkc never compiles in the host "
                          "process)");
            }
            return nullptr;
        }
        _cv.wait(l);
    }
}

bool Pool::probe(std::string& exe, std::string& err)
{
    if(_config.local)
    {
        exe.clear(); // compiles in this process
        return true;
    }
    auto w = acquire(err);
    if(!w)
    {
        return false;
    }
    {
        const std::lock_guard<std::mutex> l(_mutex);
        exe = _workerExe;
    }
    release(std::move(w), true);
    return true;
}

void Pool::release(std::unique_ptr<Worker> w, bool healthy)
{
    {
        const std::lock_guard<std::mutex> l(_mutex);
        for(size_t i = 0; i < _busyPids.size(); ++i)
        {
            if(_busyPids[i] == w->child->pid())
            {
                _busyPids.erase(_busyPids.begin() + static_cast<long>(i));
                break;
            }
        }
        if(healthy)
        {
            _idle.push_back(std::move(w));
            _cv.notify_one();
            return;
        }
        --_live;
        _cv.notify_one();
    }
    w.reset(); // outside the lock: reaping waits for the worker to exit
}

Outcome Pool::compile(const CompileRequest& req, Artifact& out)
{
    if(_config.local)
    {
        return local(req, out);
    }
    // A C++ generator (a test tool linking the compiler library) cannot cross a process boundary.
    if(req.generator)
    {
        Outcome o;
        o.stage = Stage::INTERNAL;
        o.diag = "a C++ generator compiles only in a program that links the compiler library "
                 "(LocalCompiler)";
        return o;
    }
    return viaWorker(req, out);
}

Outcome Pool::key(const CompileRequest& req, std::string& key)
{
    Outcome o;
    std::string toolchain;
    if(_config.local)
    {
        toolchain = _config.local->toolchain;
    }
    else
    {
        {
            const std::lock_guard<std::mutex> l(_mutex);
            toolchain = _toolchain;
        }
        if(toolchain.empty())
        {
            // Pre-codegen errors answer without a worker, as jitkcCompile does.
            PreparedCompile probe;
            o.stage = prepareCompile(req, "", probe, o.diag);
            if(o.stage != Stage::OK)
            {
                return o;
            }
            std::string err;
            std::unique_ptr<Worker> w = acquire(err);
            if(!w)
            {
                o.stage = Stage::WORKER;
                o.failure = Failure::SPAWN;
                o.diag = "JIT unavailable: no compile worker could be started (" + err
                         + "); the content key includes the worker's toolchain";
                return o;
            }
            toolchain = w->hello.toolchain;
            release(std::move(w), true);
        }
    }
    PreparedCompile p;
    o.stage = prepareCompile(req, toolchain, p, o.diag);
    if(o.stage != Stage::OK)
    {
        return o;
    }
    key = p.key;
    return o;
}

Outcome Pool::local(const CompileRequest& req, Artifact& out)
{
    Outcome o;
    PreparedCompile p;
    o.stage = prepareCompile(req, _config.local->toolchain, p, o.diag);
    if(o.stage != Stage::OK)
    {
        return o;
    }
    if(negativeLookup(p.key, o))
    {
        const std::lock_guard<std::mutex> l(_mutex);
        ++_stats.negativeHits;
        return o;
    }
    o.stage = _config.local->compile(req, p, out, o.diag);
    if(o.stage != Stage::OK)
    {
        negativeRecord(p.key, o);
    }
    return o;
}

Outcome Pool::viaWorker(const CompileRequest& req, Artifact& out)
{
    Outcome o;
    const std::string kernel = (req.descriptor != nullptr) ? req.descriptor->name : "?";
    // Prepare first (no LLVM): pre-codegen errors never need a worker. Until a worker has reported
    // its toolchain, the key is computed again once one has.
    PreparedCompile p;
    std::string toolchain;
    {
        const std::lock_guard<std::mutex> l(_mutex);
        toolchain = _toolchain;
    }
    o.stage = prepareCompile(req, toolchain, p, o.diag);
    if(o.stage != Stage::OK)
    {
        return o;
    }
    const bool useCache = memCacheable(req);
    const auto cachedResult = [&]() -> bool {
        if(negativeLookup(p.key, o))
        {
            const std::lock_guard<std::mutex> l(_mutex);
            ++_stats.negativeHits;
            return true;
        }
        if(useCache && artifactLookup(p.key, out))
        {
            const std::lock_guard<std::mutex> l(_mutex);
            ++_stats.cacheHits;
            o.fromCache = true;
            return true;
        }
        return false;
    };
    if(!toolchain.empty() && cachedResult())
    {
        return o;
    }

    std::string err;
    std::unique_ptr<Worker> w = acquire(err);
    if(!w)
    {
        o.stage = Stage::WORKER;
        o.failure = Failure::SPAWN;
        o.diag = "JIT unavailable: no compile worker could be started (" + err
                 + "); jitkc compiles only in jitkc-worker, never in the host process";
        return o;
    }
    if(toolchain.empty())
    {
        p = PreparedCompile{};
        o.stage = prepareCompile(req, w->hello.toolchain, p, o.diag);
        if(o.stage != Stage::OK || cachedResult())
        {
            release(std::move(w), true);
            return o;
        }
    }

    CompileMsg m;
    {
        const std::lock_guard<std::mutex> l(_mutex);
        m.id = _nextId++;
        ++_stats.requests;
    }
    m.descriptorJson = req.descriptor->sourceText;
    m.kernelText = req.kernelText;
    for(const auto& [name, mod] : p.modules.found)
    {
        m.modules.push_back(mod);
    }
    for(const auto& [name, searched] : p.modules.missing)
    {
        m.missingModules.emplace_back(name, searched);
    }
    m.stdVersion = p.modules.stdVersion;
    m.knobsJson = desc::knobsJson(req.knobs);
    m.target = req.target;
    m.fusionJson = req.fusionJson;
    m.emit = (req.emitBir ? 1u : 0u) | (req.emitLlvm ? 2u : 0u) | (req.emitIsa ? 4u : 0u);
    m.testFault = static_cast<uint64_t>(tlTestFault);
    m.codegenFlags = req.debugLines ? 1u : 0u;
    const std::vector<uint8_t> frame = encodeCompile(m);

    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(_config.deadlineMs);
    const uint64_t pid = w->child->pid();
    bool healthy = true;

    // Ends the request with a worker failure: the worker is killed (or reaped) and replaced later.
    auto workerFailed = [&](Failure f, const std::string& detail) {
        o.stage = Stage::WORKER;
        o.failure = f;
        const std::string prefix = std::string(failureName(f)) + ": ";
        o.diag = "compile worker: " + prefix
                 + (detail.starts_with(prefix) ? detail.substr(prefix.size()) : detail);
        healthy = false;
    };
    // The worker stopped talking: find out why from its exit status.
    const auto lost = [&](proc::Child::Io io, const char* when) {
        if(io == proc::Child::Io::TIMEOUT)
        {
            w->child->kill();
            workerFailed(Failure::TIMEOUT,
                         "no result within " + std::to_string(_config.deadlineMs) + " ms; worker "
                             + std::to_string(pid) + " killed");
            return;
        }
        const proc::ExitStatus st = w->child->reap(std::chrono::milliseconds(2000));
        const std::string how
            = "worker " + std::to_string(pid) + " ended " + when + " (" + st.text + ")";
        if(st.abort)
        {
            workerFailed(Failure::ABORT, how);
        }
        else if(st.known && !st.signaled && st.code == EXIT_OUT_OF_MEMORY)
        {
            workerFailed(Failure::MEMORY,
                         how + ": out of memory under its "
                             + std::to_string(_config.memoryCapBytes >> 20) + " MiB cap");
        }
        else
        {
            workerFailed(Failure::CRASH, how);
        }
    };

    ResultMsg r;
    proc::Child::Io io = w->child->write(frame.data(), frame.size(), deadline);
    if(io != proc::Child::Io::OK)
    {
        lost(io, "before reading the request");
    }
    else
    {
        std::array<uint8_t, HEADER_BYTES> hdr{};
        io = w->child->read(hdr.data(), hdr.size(), deadline);
        if(io != proc::Child::Io::OK)
        {
            lost(io, "without a result");
        }
        else
        {
            FrameType type;
            uint32_t len = 0;
            uint32_t sum = 0;
            std::string e = decodeHeader(hdr.data(), MAX_REPLY_BYTES, type, len, sum);
            if(e.empty() && type != FrameType::RESULT)
            {
                e = "protocol: expected a result frame";
            }
            std::vector<uint8_t> payload;
            if(e.empty())
            {
                payload.resize(len);
                io = w->child->read(payload.data(), len, deadline);
                if(io != proc::Child::Io::OK)
                {
                    if(io == proc::Child::Io::TIMEOUT)
                    {
                        lost(io, "mid-result");
                    }
                    else
                    {
                        e = "protocol: result truncated after the header (" + std::to_string(len)
                            + " bytes announced)";
                    }
                }
                else if(fnv1a32(payload.data(), len) != sum)
                {
                    e = "protocol: result checksum mismatch";
                }
            }
            if(healthy && e.empty())
            {
                e = decodeResult(payload, r);
            }
            if(healthy && e.empty() && r.id != m.id)
            {
                e = "protocol: result for request " + std::to_string(r.id) + ", expected "
                    + std::to_string(m.id);
            }
            if(healthy && !e.empty())
            {
                w->child->kill();
                workerFailed(Failure::PROTOCOL, e + " (worker " + std::to_string(pid) + " killed)");
            }
        }
    }

    if(healthy)
    {
        const auto stage = static_cast<Stage>(r.stage);
        const auto failure = static_cast<Failure>(r.failure);
        if(stage == Stage::OK && failure != Failure::NONE)
        {
            w->child->kill();
            workerFailed(Failure::PROTOCOL, "result is OK and failed at once");
        }
        else if(stage == Stage::OK)
        {
            // Untrusted until checked: the metadata parses, names this request's key, and the code
            // object matches the digest it records.
            Artifact a;
            std::string e = jsonNestingError(r.metadataJson, "artifact metadata");
            if(e.empty())
            {
                e = artifactFromMetadata(r.metadataJson, a);
            }
            if(e.empty() && (r.key != p.key || a.key != p.key))
            {
                e = "result key " + r.key + " is not the request's key " + p.key
                    + " (worker and library builds differ?)";
            }
            if(e.empty()
               && (r.codeObject.empty() || codeObjectDigest(r.codeObject) != a.codeObjectDigest))
            {
                e = "code object does not match the digest in its metadata";
            }
            if(!e.empty())
            {
                w->child->kill();
                workerFailed(Failure::PROTOCOL, e);
            }
            else
            {
                a.codeObject = std::move(r.codeObject);
                a.bir = std::move(r.bir);
                a.llvm = std::move(r.llvm);
                a.isa = std::move(r.isa);
                out = std::move(a);
                o.stage = Stage::OK;
            }
        }
        else
        {
            o.stage = stage;
            o.failure = failure;
            o.diag = r.diag;
            if(failure != Failure::NONE && !o.diag.starts_with("compile worker")
               && failure != Failure::LLD && failure != Failure::LLVM_FATAL)
            {
                o.diag = "compile worker: " + std::string(failureName(failure)) + ": " + o.diag;
            }
        }
        if(healthy && (r.exiting != 0u))
        {
            w->child->reap(std::chrono::milliseconds(2000));
            healthy = false;
        }
    }
    o.inWorker = true;
    const uint64_t rt = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
    {
        const std::lock_guard<std::mutex> l(_mutex);
        _stats.roundTripMicros += rt;
        _stats.workerMicros += r.workerMicros;
        if(o.failure != Failure::NONE)
        {
            ++_stats.failures;
        }
        else if((r.exiting != 0u) && o.inWorker && !healthy)
        {
            ++_stats.retired;
        }
    }
    release(std::move(w), healthy);

    if(o.failure != Failure::NONE)
    {
        log(LOG_WARN,
            "compile worker " + std::to_string(pid) + " " + failureName(o.failure) + ": kernel "
                + kernel + " on " + req.target + " (key " + p.key + "): " + firstLine(o.diag)
                + (healthy ? "" : "; the worker is replaced"));
    }
    if(o.stage == Stage::OK)
    {
        if(useCache)
        {
            artifactStore(p.key, out);
        }
    }
    else
    {
        negativeRecord(p.key, o);
    }
    return o;
}

} // namespace jitkc::worker
