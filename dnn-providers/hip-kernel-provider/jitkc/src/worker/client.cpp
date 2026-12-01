// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "worker/client.h"

#include "core/env.h"
#include "worker/process.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <unordered_map>

namespace jitkc::worker
{

namespace
{

using Clock = std::chrono::steady_clock;

// Worker exit codes with a meaning (tools/jitkc_worker.cpp).
constexpr int kExitOutOfMemory = 86;

// ---- log ---------------------------------------------------------------------------------------

std::mutex& logMutex()
{
    static std::mutex m;
    return m;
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
constexpr size_t kNegativeCap = 1 << 14; // entries; past this, new failures are not remembered

std::mutex& negMutex()
{
    static std::mutex m;
    return m;
}
std::unordered_map<std::string, Negative>& negMap()
{
    static std::unordered_map<std::string, Negative> m;
    return m;
}

bool negativeLookup(const std::string& key, Outcome& o)
{
    std::lock_guard<std::mutex> l(negMutex());
    auto it = negMap().find(key);
    if(it == negMap().end())
        return false;
    o.stage = it->second.stage;
    o.failure = it->second.failure;
    o.diag = it->second.diag;
    o.fromNegativeCache = true;
    return true;
}

void negativeRecord(const std::string& key, const Outcome& o)
{
    if(key.empty() || o.stage == Stage::Ok)
        return;
    std::lock_guard<std::mutex> l(negMutex());
    if(negMap().size() < kNegativeCap)
        negMap().emplace(key, Negative{o.stage, o.failure, o.diag});
}

// ---- in-process artifact cache ------------------------------------------------------------

constexpr size_t kArtifactCacheBytes = size_t(256)
                                       << 20; // code objects + metadata; oldest evicted first

struct ArtifactCache
{
    std::mutex m;
    std::unordered_map<std::string, std::shared_ptr<const Artifact>> map;
    std::deque<std::string> order; // insertion order, for eviction
    size_t bytes = 0;
};
ArtifactCache& artCache()
{
    static ArtifactCache* c = new ArtifactCache; // never destroyed: hosts may compile during exit
    return *c;
}
size_t artBytes(const Artifact& a)
{
    return a.codeObject.size() + a.metadataJson.size() + 256;
}

thread_local TestFault tlTestFault = TestFault::None;

// The in-process cache serves only requests that want no emitted text (those keep BIR/LLVM/ISA the
// cached artifact may lack), and never a test-fault request (the fault must reach a worker).
bool memCacheable(const CompileRequest& req)
{
    return !req.emitBir && !req.emitLlvm && !req.emitIsa && tlTestFault == TestFault::None;
}

bool artifactLookup(const std::string& key, Artifact& out)
{
    ArtifactCache& c = artCache();
    std::lock_guard<std::mutex> l(c.m);
    auto it = c.map.find(key);
    if(it == c.map.end())
        return false;
    out = *it->second;
    return true;
}

void artifactStore(const std::string& key, const Artifact& a)
{
    const size_t n = artBytes(a);
    if(key.empty() || n > kArtifactCacheBytes / 4)
        return;
    auto copy = std::make_shared<const Artifact>(a);
    ArtifactCache& c = artCache();
    std::lock_guard<std::mutex> l(c.m);
    if(c.map.count(key))
        return;
    while(c.bytes + n > kArtifactCacheBytes && !c.order.empty())
    {
        auto it = c.map.find(c.order.front());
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
    size_t nl = s.find('\n');
    std::string l = nl == std::string::npos ? s : s.substr(0, nl) + " ...";
    return l.size() > 400 ? l.substr(0, 400) + " ..." : l;
}

// The worker's metadata JSON is untrusted: bound its nesting before nlohmann's recursive parser sees
// it (a deep document overflows the stack, review UNT-2). jitkc metadata nests about 5 deep.
std::string jsonNestingError(const std::string& text, int maxDepth)
{
    int depth = 0;
    bool inString = false, escaped = false;
    for(char c : text)
    {
        if(inString)
        {
            if(escaped)
                escaped = false;
            else if(c == '\\')
                escaped = true;
            else if(c == '"')
                inString = false;
            continue;
        }
        if(c == '"')
            inString = true;
        else if(c == '{' || c == '[')
        {
            if(++depth > maxDepth)
                return "metadata JSON nests deeper than " + std::to_string(maxDepth) + " levels";
        }
        else if(c == '}' || c == ']')
            --depth;
    }
    return {};
}

uint64_t envU64(const char* name, uint64_t fallback)
{
    const std::optional<std::string> v = jitkc::getEnv(name);
    if(!v || v->empty())
        return fallback;
    char* end = nullptr;
    unsigned long long n = std::strtoull(v->c_str(), &end, 10);
    return (end && *end == 0) ? n : fallback;
}

} // namespace

Config withEnvironment(Config c)
{
    if(const auto v = jitkc::getEnv("JITKC_WORKER_PATH"); v && !v->empty())
        c.workerPath = *v;
    c.poolSize = static_cast<unsigned>(envU64("JITKC_WORKER_POOL", c.poolSize));
    c.deadlineMs = static_cast<uint32_t>(envU64("JITKC_WORKER_DEADLINE_MS", c.deadlineMs));
    if(uint64_t mb = envU64("JITKC_WORKER_MEMORY_MB", 0))
        c.memoryCapBytes = mb << 20;
    if(c.poolSize == 0)
        c.poolSize = 1;
    if(c.poolSize > 64)
        c.poolSize = 64;
    return c;
}

std::shared_ptr<Pool> sharedPool(const Config& c)
{
    static std::mutex m;
    static std::map<std::string, std::weak_ptr<Pool>>* pools
        = new std::map<std::string, std::weak_ptr<Pool>>; // never destroyed
    const std::string key = c.workerPath + "|" + std::to_string(c.poolSize) + "|"
                            + std::to_string(c.deadlineMs) + "|" + std::to_string(c.startupMs) + "|"
                            + std::to_string(c.memoryCapBytes);
    if(c.local)
        return std::make_shared<Pool>(c);
    std::lock_guard<std::mutex> l(m);
    if(auto p = (*pools)[key].lock())
        return p;
    auto p = std::make_shared<Pool>(c);
    (*pools)[key] = p;
    return p;
}

void artifactCacheClear()
{
    ArtifactCache& c = artCache();
    std::lock_guard<std::mutex> l(c.m);
    c.map.clear();
    c.order.clear();
    c.bytes = 0;
}

size_t artifactCacheSize()
{
    ArtifactCache& c = artCache();
    std::lock_guard<std::mutex> l(c.m);
    return c.map.size();
}

void negativeCacheClear()
{
    std::lock_guard<std::mutex> l(negMutex());
    negMap().clear();
}

size_t negativeCacheSize()
{
    std::lock_guard<std::mutex> l(negMutex());
    return negMap().size();
}

void setLogCallback(LogFn fn, void* user)
{
    std::lock_guard<std::mutex> l(logMutex());
    gLogFn = fn;
    gLogUser = user;
}

void log(int level, const std::string& message)
{
    std::lock_guard<std::mutex> l(logMutex());
    if(gLogFn)
    {
        gLogFn(level, message.c_str(), gLogUser);
        return;
    }
    if(level <= LogWarn)
        std::fprintf(stderr, "jitkc: %s\n", message.c_str());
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
    : config_(std::move(c))
{
}

Pool::~Pool()
{
    std::vector<std::unique_ptr<Worker>> idle;
    {
        std::lock_guard<std::mutex> l(mutex_);
        idle.swap(idle_);
    }
    idle.clear(); // each Child closes its channel (EOF: the worker exits) and reaps
}

Stats Pool::stats() const
{
    std::lock_guard<std::mutex> l(mutex_);
    return stats_;
}

std::vector<uint64_t> Pool::workerPids() const
{
    std::lock_guard<std::mutex> l(mutex_);
    std::vector<uint64_t> pids = busyPids_;
    for(const auto& w : idle_)
        pids.push_back(w->child->pid());
    return pids;
}

std::unique_ptr<Pool::Worker> Pool::spawnWorker(std::string& err)
{
    std::filesystem::path exe = config_.workerPath;
    if(exe.empty())
    {
        std::filesystem::path dir = proc::moduleDirectory();
        if(dir.empty())
        {
            err = "cannot locate the library directory to find "
                  + std::string(proc::workerFileName());
            return nullptr;
        }
        exe = dir / proc::workerFileName();
    }
    const auto t0 = Clock::now();
    proc::SpawnOptions so;
    so.exe = exe;
    so.memoryCapBytes = config_.memoryCapBytes;
    auto child = proc::spawn(so, err);
    if(!child)
        return nullptr;
    // Hello: the first frame, bounded and checked like any other.
    const auto deadline = t0 + std::chrono::milliseconds(config_.startupMs);
    uint8_t hdr[kHeaderBytes];
    auto io = child->read(hdr, sizeof(hdr), deadline);
    if(io != proc::Child::Io::Ok)
    {
        proc::ExitStatus st = io == proc::Child::Io::Timeout
                                  ? child->kill()
                                  : child->reap(std::chrono::milliseconds(2000));
        err = "worker " + exe.string() + " did not say hello ("
              + (io == proc::Child::Io::Timeout
                     ? "no reply within " + std::to_string(config_.startupMs) + " ms"
                     : st.text)
              + ")";
        return nullptr;
    }
    FrameType type;
    uint32_t len = 0, sum = 0;
    if(auto e = decodeHeader(hdr, kMaxHelloBytes, type, len, sum);
       !e.empty() || type != FrameType::Hello)
    {
        child->kill();
        err = "worker " + exe.string() + ": " + (e.empty() ? "first frame is not a hello" : e);
        return nullptr;
    }
    std::vector<uint8_t> payload(len);
    if(child->read(payload.data(), len, deadline) != proc::Child::Io::Ok
       || fnv1a32(payload.data(), len) != sum)
    {
        child->kill();
        err = "worker " + exe.string() + ": truncated or corrupt hello";
        return nullptr;
    }
    auto w = std::make_unique<Worker>();
    if(auto e = decodeHello(payload, w->hello); !e.empty())
    {
        child->kill();
        err = "worker " + exe.string() + ": " + e;
        return nullptr;
    }
    if(w->hello.protocol != kProtocolVersion || w->hello.buildId != buildId())
    {
        child->kill();
        err = "worker " + exe.string() + " speaks protocol " + std::to_string(w->hello.protocol)
              + " build '" + w->hello.buildId + "'; this library needs protocol "
              + std::to_string(kProtocolVersion) + " build '" + buildId() + "'";
        return nullptr;
    }
    w->child = std::move(child);
    {
        std::lock_guard<std::mutex> l(mutex_);
        ++stats_.spawns;
        stats_.lastStartupMicros = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
        if(toolchain_.empty())
            toolchain_ = w->hello.toolchain;
    }
    log(LogInfo,
        "compile worker " + std::to_string(w->hello.pid) + " started (" + exe.string() + ")");
    return w;
}

std::unique_ptr<Pool::Worker> Pool::acquire(std::string& err)
{
    std::unique_lock<std::mutex> l(mutex_);
    for(;;)
    {
        if(!idle_.empty())
        {
            auto w = std::move(idle_.back());
            idle_.pop_back();
            busyPids_.push_back(w->child->pid());
            return w;
        }
        if(live_ < config_.poolSize)
        {
            ++live_;
            l.unlock();
            auto w = spawnWorker(err);
            l.lock();
            if(w)
            {
                busyPids_.push_back(w->child->pid());
                return w;
            }
            --live_;
            ++stats_.spawnFailures;
            cv_.notify_one();
            if(!spawnLogged_)
            {
                spawnLogged_ = true;
                l.unlock();
                log(LogWarn,
                    "JIT unavailable: no compile worker could be started (" + err
                        + "); compiles fail until one can (jitkc never compiles in the host "
                          "process)");
            }
            return nullptr;
        }
        cv_.wait(l);
    }
}

void Pool::release(std::unique_ptr<Worker> w, bool healthy)
{
    {
        std::lock_guard<std::mutex> l(mutex_);
        for(size_t i = 0; i < busyPids_.size(); ++i)
            if(busyPids_[i] == w->child->pid())
            {
                busyPids_.erase(busyPids_.begin() + static_cast<long>(i));
                break;
            }
        if(healthy)
        {
            idle_.push_back(std::move(w));
            cv_.notify_one();
            return;
        }
        --live_;
        cv_.notify_one();
    }
    w.reset(); // outside the lock: reaping waits for the worker to exit
}

Outcome Pool::compile(const CompileRequest& req, Artifact& out)
{
    if(config_.local)
        return local(req, out);
    // A C++ generator (a test tool linking the compiler library) cannot cross a process boundary.
    if(req.generator)
    {
        Outcome o;
        o.stage = Stage::Internal;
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
    if(config_.local)
        toolchain = config_.local->toolchain;
    else
    {
        {
            std::lock_guard<std::mutex> l(mutex_);
            toolchain = toolchain_;
        }
        if(toolchain.empty())
        {
            // Pre-codegen errors answer without a worker, as jitkc_compile does.
            PreparedCompile probe;
            if((o.stage = prepareCompile(req, "", probe, o.diag)) != Stage::Ok)
                return o;
            std::string err;
            std::unique_ptr<Worker> w = acquire(err);
            if(!w)
            {
                o.stage = Stage::Worker;
                o.failure = Failure::Spawn;
                o.diag = "JIT unavailable: no compile worker could be started (" + err
                         + "); the content key includes the worker's toolchain";
                return o;
            }
            toolchain = w->hello.toolchain;
            release(std::move(w), true);
        }
    }
    PreparedCompile p;
    if((o.stage = prepareCompile(req, toolchain, p, o.diag)) != Stage::Ok)
        return o;
    key = p.key;
    return o;
}

Outcome Pool::local(const CompileRequest& req, Artifact& out)
{
    Outcome o;
    PreparedCompile p;
    if((o.stage = prepareCompile(req, config_.local->toolchain, p, o.diag)) != Stage::Ok)
        return o;
    if(negativeLookup(p.key, o))
    {
        std::lock_guard<std::mutex> l(mutex_);
        ++stats_.negativeHits;
        return o;
    }
    o.stage = config_.local->compile(req, p, out, o.diag);
    if(o.stage != Stage::Ok)
        negativeRecord(p.key, o);
    return o;
}

Outcome Pool::viaWorker(const CompileRequest& req, Artifact& out)
{
    Outcome o;
    const std::string kernel = req.descriptor ? req.descriptor->name : "?";
    // Prepare first (no LLVM): pre-codegen errors never need a worker. Until a worker has reported
    // its toolchain, the key is computed again once one has.
    PreparedCompile p;
    std::string toolchain;
    {
        std::lock_guard<std::mutex> l(mutex_);
        toolchain = toolchain_;
    }
    if((o.stage = prepareCompile(req, toolchain, p, o.diag)) != Stage::Ok)
        return o;
    const bool useCache = memCacheable(req);
    auto cachedResult = [&]() -> bool {
        if(negativeLookup(p.key, o))
        {
            std::lock_guard<std::mutex> l(mutex_);
            ++stats_.negativeHits;
            return true;
        }
        if(useCache && artifactLookup(p.key, out))
        {
            std::lock_guard<std::mutex> l(mutex_);
            ++stats_.cacheHits;
            o.fromCache = true;
            return true;
        }
        return false;
    };
    if(!toolchain.empty() && cachedResult())
        return o;

    std::string err;
    std::unique_ptr<Worker> w = acquire(err);
    if(!w)
    {
        o.stage = Stage::Worker;
        o.failure = Failure::Spawn;
        o.diag = "JIT unavailable: no compile worker could be started (" + err
                 + "); jitkc compiles only in jitkc-worker, never in the host process";
        return o;
    }
    if(toolchain.empty())
    {
        p = PreparedCompile{};
        if((o.stage = prepareCompile(req, w->hello.toolchain, p, o.diag)) != Stage::Ok
           || cachedResult())
        {
            release(std::move(w), true);
            return o;
        }
    }

    CompileMsg m;
    {
        std::lock_guard<std::mutex> l(mutex_);
        m.id = nextId_++;
        ++stats_.requests;
    }
    m.descriptorJson = req.descriptor->sourceText;
    m.kernelText = req.kernelText;
    for(const auto& [name, mod] : p.modules.found)
        m.modules.push_back(mod);
    for(const auto& [name, searched] : p.modules.missing)
        m.missingModules.emplace_back(name, searched);
    m.stdVersion = p.modules.stdVersion;
    m.knobsJson = desc::knobsJson(req.knobs);
    m.target = req.target;
    m.fusionJson = req.fusionJson;
    m.emit = (req.emitBir ? 1u : 0u) | (req.emitLlvm ? 2u : 0u) | (req.emitIsa ? 4u : 0u);
    m.testFault = static_cast<uint64_t>(tlTestFault);
    const std::vector<uint8_t> frame = encodeCompile(m);

    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(config_.deadlineMs);
    const uint64_t pid = w->child->pid();
    bool healthy = true;

    // Ends the request with a worker failure: the worker is killed (or reaped) and replaced later.
    auto workerFailed = [&](Failure f, const std::string& detail) {
        o.stage = Stage::Worker;
        o.failure = f;
        const std::string prefix = std::string(failureName(f)) + ": ";
        o.diag = "compile worker: " + prefix
                 + (detail.rfind(prefix, 0) == 0 ? detail.substr(prefix.size()) : detail);
        healthy = false;
    };
    // The worker stopped talking: find out why from its exit status.
    auto lost = [&](proc::Child::Io io, const char* when) {
        if(io == proc::Child::Io::Timeout)
        {
            w->child->kill();
            workerFailed(Failure::Timeout,
                         "no result within " + std::to_string(config_.deadlineMs) + " ms; worker "
                             + std::to_string(pid) + " killed");
            return;
        }
        proc::ExitStatus st = w->child->reap(std::chrono::milliseconds(2000));
        std::string how = "worker " + std::to_string(pid) + " ended " + when + " (" + st.text + ")";
        if(st.abort)
            workerFailed(Failure::Abort, how);
        else if(st.known && !st.signaled && st.code == kExitOutOfMemory)
            workerFailed(Failure::Memory,
                         how + ": out of memory under its "
                             + std::to_string(config_.memoryCapBytes >> 20) + " MiB cap");
        else
            workerFailed(Failure::Crash, how);
    };

    ResultMsg r;
    proc::Child::Io io = w->child->write(frame.data(), frame.size(), deadline);
    if(io != proc::Child::Io::Ok)
        lost(io, "before reading the request");
    else
    {
        uint8_t hdr[kHeaderBytes];
        io = w->child->read(hdr, sizeof(hdr), deadline);
        if(io != proc::Child::Io::Ok)
            lost(io, "without a result");
        else
        {
            FrameType type;
            uint32_t len = 0, sum = 0;
            std::string e = decodeHeader(hdr, kMaxReplyBytes, type, len, sum);
            if(e.empty() && type != FrameType::Result)
                e = "protocol: expected a result frame";
            std::vector<uint8_t> payload;
            if(e.empty())
            {
                payload.resize(len);
                io = w->child->read(payload.data(), len, deadline);
                if(io != proc::Child::Io::Ok)
                {
                    if(io == proc::Child::Io::Timeout)
                        lost(io, "mid-result");
                    else
                        e = "protocol: result truncated after the header (" + std::to_string(len)
                            + " bytes announced)";
                }
                else if(fnv1a32(payload.data(), len) != sum)
                    e = "protocol: result checksum mismatch";
            }
            if(healthy && e.empty())
                e = decodeResult(payload, r);
            if(healthy && e.empty() && r.id != m.id)
                e = "protocol: result for request " + std::to_string(r.id) + ", expected "
                    + std::to_string(m.id);
            if(healthy && !e.empty())
            {
                w->child->kill();
                workerFailed(Failure::Protocol, e + " (worker " + std::to_string(pid) + " killed)");
            }
        }
    }

    if(healthy)
    {
        const auto stage = static_cast<Stage>(r.stage);
        const auto failure = static_cast<Failure>(r.failure);
        if(stage == Stage::Ok && failure != Failure::None)
        {
            w->child->kill();
            workerFailed(Failure::Protocol, "result is OK and failed at once");
        }
        else if(stage == Stage::Ok)
        {
            // Untrusted until checked: the metadata parses, names this request's key, and the code
            // object matches the digest it records.
            Artifact a;
            std::string e = jsonNestingError(r.metadataJson, 64);
            if(e.empty())
                e = artifactFromMetadata(r.metadataJson, a);
            if(e.empty() && (r.key != p.key || a.key != p.key))
                e = "result key " + r.key + " is not the request's key " + p.key
                    + " (worker and library builds differ?)";
            if(e.empty()
               && (r.codeObject.empty() || codeObjectDigest(r.codeObject) != a.codeObjectDigest))
                e = "code object does not match the digest in its metadata";
            if(!e.empty())
            {
                w->child->kill();
                workerFailed(Failure::Protocol, e);
            }
            else
            {
                a.codeObject = std::move(r.codeObject);
                a.bir = std::move(r.bir);
                a.llvm = std::move(r.llvm);
                a.isa = std::move(r.isa);
                out = std::move(a);
                o.stage = Stage::Ok;
            }
        }
        else
        {
            o.stage = stage;
            o.failure = failure;
            o.diag = r.diag;
            if(failure != Failure::None && o.diag.rfind("compile worker", 0) != 0
               && failure != Failure::Lld && failure != Failure::LlvmFatal)
                o.diag = "compile worker: " + std::string(failureName(failure)) + ": " + o.diag;
        }
        if(healthy && r.exiting)
        {
            w->child->reap(std::chrono::milliseconds(2000));
            healthy = false;
        }
    }
    o.inWorker = true;
    const uint64_t rt = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
    {
        std::lock_guard<std::mutex> l(mutex_);
        stats_.roundTripMicros += rt;
        stats_.workerMicros += r.workerMicros;
        if(o.failure != Failure::None)
            ++stats_.failures;
        else if(r.exiting && o.inWorker && !healthy)
            ++stats_.retired;
    }
    release(std::move(w), healthy);

    if(o.failure != Failure::None)
        log(LogWarn,
            "compile worker " + std::to_string(pid) + " " + failureName(o.failure) + ": kernel "
                + kernel + " on " + req.target + " (key " + p.key + "): " + firstLine(o.diag)
                + (healthy ? "" : "; the worker is replaced"));
    if(o.stage == Stage::Ok)
    {
        if(useCache)
            artifactStore(p.key, out);
    }
    else
        negativeRecord(p.key, o);
    return o;
}

} // namespace jitkc::worker
