// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// One process of the unified cache multi-node test (RFC 0026 §16.1, §16.2). The Slurm script in
// multinode/ starts many of these on several nodes, each with its own node-local L1, against a
// shared L2 (a PostgreSQL server on one node, or a directory on NFS), and checks what they
// report. Every process prints one `RESULT key=value ...` line (soak also prints `SOAK` lines);
// the exit code is 0 unless the arguments were wrong (2) or the role could not run (1).
//
// Usage: hipdnn_cache_multinode_test <role> --l1=DIR [--l2=URL[;URL]] [--writer=MODE] [...]
//
//   put         --tag=T --keys=N [--size=B]   Stores N write-once entries T/0..T/N-1.
//   get         --tags=T[,T] --keys=N         Reads them back, checking every value.
//   race        --id=I --keys=N --rounds=R --start-ms=EPOCH
//                                              From a common start, every process stores the
//                                              same write-once keys and merges records of
//                                              random width into the same keys; process 0
//                                              writes the widest (WIDEST_RECORD) once.
//   check-race  --keys=N                       Reads the race keys straight from the L2 store.
//   soak        --tag=T --seconds=S            Stores new entries for S seconds, printing one
//                                              SOAK line per second (L2 writes, failures,
//                                              slowest call).
//   publish     --dest=URL                     Publishes this node's L1 into URL.
//   merge       --sources=URL[;URL] --dest=URL Merges staging stores into URL.
//   nfs-read    --tags=T[,T] --keys=N --records=K --seconds=S
//                                              Reads from L2 alone (no L1) for S seconds.
//   nfs-churn   --records=K --seconds=S        Rewrites K records with growing width, so the
//                                              shared files are replaced while others read.
//   lat-seed    --keys=N --size=B              Stores N entries of B bytes for latency reads.
//   latency     --op=get|put --size=B --seconds=S [--keys=N]
//                                              Times single store calls on the first --l2
//                                              store for S seconds, with deadlines long enough
//                                              (10 s) that no call is cut short, and prints a
//                                              mergeable histogram (`LATENCY` line).

#include "cache/CacheConfig.hpp"
#include "cache/CachePlacement.hpp"
#include "cache/CacheStorePluginManager.hpp"
#include "cache/FileCacheStore.hpp"
#include "cache/UnifiedCache.hpp"

#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace
{

using namespace hipdnn_backend::cache;
using hipdnn_data_sdk::utilities::cache::ConstBytes;
using hipdnn_data_sdk::utilities::cache::FrameCheck;
using hipdnn_data_sdk::utilities::cache::readFramedCacheEntry;
using Clock = std::chrono::steady_clock;

constexpr const char* CODE_NAMESPACE = "multinode/code";
constexpr const char* RECORD_NAMESPACE = "multinode/records";
/// The widest record any race process writes; only process 0 writes it, once.
constexpr size_t WIDEST_RECORD = 300;

std::vector<uint8_t> bytesOf(const std::string& text)
{
    return {text.begin(), text.end()};
}

std::string textOf(const std::vector<uint8_t>& bytes)
{
    return {bytes.begin(), bytes.end()};
}

std::vector<std::string> split(const std::string& text, char separator)
{
    std::vector<std::string> parts;
    size_t start = 0;
    while(start <= text.size())
    {
        const auto end = std::min(text.find(separator, start), text.size());
        if(end > start)
        {
            parts.push_back(text.substr(start, end - start));
        }
        start = end + 1;
    }
    return parts;
}

/// Longer wins: a stand-in for "a wider sweep wins" (§7.4).
std::optional<std::vector<uint8_t>> longerWins(const std::optional<ConstBytes>& existing,
                                               ConstBytes incoming)
{
    if(existing && existing->size >= incoming.size)
    {
        return std::nullopt;
    }
    return std::vector<uint8_t>(incoming.data, incoming.data + incoming.size);
}

NamespaceSpec codeSpec()
{
    NamespaceSpec spec;
    spec.name = CODE_NAMESPACE;
    spec.code = true;
    return spec;
}

NamespaceSpec recordSpec()
{
    NamespaceSpec spec;
    spec.name = RECORD_NAMESPACE;
    spec.pinned = true;
    spec.replaceable = true;
    spec.mergeRule = longerWins;
    return spec;
}

/// The value write-once key @p tag/@p index always holds, padded to @p size bytes.
std::string valueFor(const std::string& tag, int index, size_t size)
{
    auto value = tag + "/" + std::to_string(index) + ":";
    while(value.size() < size)
    {
        value += value;
    }
    value.resize(std::max(size, value.find(':') + 1));
    return value;
}

bool isRecord(const std::string& value)
{
    return !value.empty() && value.find_first_not_of('r') == std::string::npos;
}

struct Options
{
    std::map<std::string, std::string> values;

    std::string text(const std::string& name, const std::string& fallback = {}) const
    {
        const auto found = values.find(name);
        return found == values.end() ? fallback : found->second;
    }
    long long number(const std::string& name, long long fallback = 0) const
    {
        const auto found = values.find(name);
        return found == values.end() ? fallback : std::stoll(found->second);
    }
};

/// A cache as one process on one node sees it: L1 at --l1 unless @p noL1, L2 from --l2.
std::unique_ptr<UnifiedCache> makeCache(const Options& options, bool noL1 = false)
{
    CacheConfig config;
    config.root = std::filesystem::path(options.text("l1", "/tmp/hipdnn-multinode"));
    config.explicitRoot = true;
    config.l2Sources = parseL2SourceList(options.text("l2"));
    config.l2Defaults = false;
    config.l2Writer = parseL2WriterMode(options.text("writer")).value_or(L2WriterMode::OFF);
    auto cache = std::make_unique<UnifiedCache>(
        [config] { return config; },
        [](const CacheConfig& resolved) {
            return resolvePlacement(placementInputsFromEnvironment(resolved.root, true));
        },
        [noL1](const Placement& placement) -> std::unique_ptr<ICacheStore> {
            if(noL1 || !placement.l1Root)
            {
                return nullptr;
            }
            FileStoreOptions store;
            store.root = *placement.l1Root;
            store.nodeLocal = placement.l1Kind != FilesystemKind::SHARED;
            return std::make_unique<FileCacheStore>(std::move(store));
        },
        [](const std::filesystem::path& root, bool allowSymlink, bool relocated) {
            return relocated ? createRelocatedDirectory(root)
                             : createCacheDirectory(root, allowSymlink);
        },
        openSharedSource);
    cache->registerNamespace(codeSpec());
    cache->registerNamespace(recordSpec());
    return cache;
}

void printCounters(const std::string& prefix, const CacheCounters& counters)
{
    std::cout << " " << prefix << "hitsL1=" << counters.hitsL1 << " " << prefix
              << "hitsL2=" << counters.hitsL2 << " " << prefix << "misses=" << counters.misses
              << " " << prefix << "bad=" << counters.badEntries << " " << prefix
              << "writesL2=" << counters.writesL2 << " " << prefix
              << "failuresL2=" << counters.writeFailuresL2;
}

int putRole(const Options& options)
{
    auto cache = makeCache(options);
    const auto tag = options.text("tag");
    const auto keys = static_cast<int>(options.number("keys", 100));
    const auto size = static_cast<size_t>(options.number("size", 4096));
    int notStored = 0;
    for(int i = 0; i < keys; ++i)
    {
        const auto result = cache->put(
            codeSpec(), bytesOf(tag + "/" + std::to_string(i)), bytesOf(valueFor(tag, i, size)));
        notStored += result == CacheWrite::STORED || result == CacheWrite::KEPT_EXISTING ? 0 : 1;
    }
    std::cout << "RESULT role=put tag=" << tag << " keys=" << keys << " notStored=" << notStored;
    printCounters("", cache->counters(CODE_NAMESPACE));
    std::cout << "\n";
    return 0;
}

int getRole(const Options& options)
{
    auto cache = makeCache(options);
    const auto keys = static_cast<int>(options.number("keys", 100));
    const auto size = static_cast<size_t>(options.number("size", 4096));
    int wrong = 0;
    for(const auto& tag : split(options.text("tags"), ','))
    {
        for(int i = 0; i < keys; ++i)
        {
            const auto value = cache->get(codeSpec(), bytesOf(tag + "/" + std::to_string(i)));
            if(value && textOf(*value->bytes) != valueFor(tag, i, size))
            {
                ++wrong;
            }
        }
    }
    std::cout << "RESULT role=get wrong=" << wrong;
    printCounters("", cache->counters(CODE_NAMESPACE));
    std::cout << "\n";
    return 0;
}

int raceRole(const Options& options)
{
    auto cache = makeCache(options);
    const auto id = options.number("id");
    const auto keys = static_cast<int>(options.number("keys", 20));
    const auto rounds = static_cast<int>(options.number("rounds", 20));
    const auto start = std::chrono::system_clock::time_point(
        std::chrono::milliseconds(options.number("start-ms")));
    std::this_thread::sleep_until(start);

    std::mt19937 random(static_cast<uint32_t>(id * 7919 + 17));
    std::uniform_int_distribution<size_t> width(1, WIDEST_RECORD - 1);
    int notStored = 0;
    int mergeFailures = 0;
    for(int round = 0; round < rounds; ++round)
    {
        for(int k = 0; k < keys; ++k)
        {
            const auto key = bytesOf("race/" + std::to_string(k));
            const auto put = cache->put(
                codeSpec(),
                key,
                bytesOf("proc" + std::to_string(id) + "/round" + std::to_string(round)));
            notStored += put == CacheWrite::STORED || put == CacheWrite::KEPT_EXISTING ? 0 : 1;
            const bool widest = id == 0 && round == rounds / 2;
            const auto recordWidth = widest ? WIDEST_RECORD : width(random);
            // The widest record must reach L2 for the check to mean anything: a merge that lost
            // a lock wait there (a counted L2 failure) is retried.
            for(int attempt = 0; attempt < (widest ? 50 : 1); ++attempt)
            {
                const auto failedBefore = cache->counters(RECORD_NAMESPACE).writeFailuresL2;
                const auto merged = cache->merge(
                    recordSpec(), key, bytesOf(std::string(recordWidth, 'r')), longerWins);
                mergeFailures += merged == CacheWrite::FAILED ? 1 : 0;
                if(cache->counters(RECORD_NAMESPACE).writeFailuresL2 == failedBefore)
                {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }
    std::cout << "RESULT role=race id=" << id << " notStored=" << notStored
              << " mergeFailures=" << mergeFailures;
    printCounters("code_", cache->counters(CODE_NAMESPACE));
    printCounters("rec_", cache->counters(RECORD_NAMESPACE));
    std::cout << "\n";
    return 0;
}

int checkRaceRole(const Options& options)
{
    const auto urls = parseL2SourceList(options.text("l2"));
    if(urls.empty())
    {
        return 2;
    }
    auto store = openSharedSource(urls.front(), false);
    if(store == nullptr)
    {
        return 1;
    }
    const auto keys = static_cast<int>(options.number("keys", 20));
    int codeOk = 0;
    int codeBad = 0;
    int widest = 0;
    int narrower = 0;
    int recordBad = 0;
    for(int k = 0; k < keys; ++k)
    {
        const auto key = bytesOf("race/" + std::to_string(k));
        for(const auto& spec : {codeSpec(), recordSpec()})
        {
            CacheAddress address;
            address.nameSpace = spec.name;
            address.digest = hipdnn_data_sdk::utilities::cache::cacheEntryDigest(
                spec.name, spec.schemaVersion, key);
            address.pinned = spec.pinned;
            std::vector<uint8_t> framed;
            const auto status = store->get(address, framed);
            const auto entry = readFramedCacheEntry(framed, spec.name, spec.schemaVersion, key);
            const bool whole = status == StoreStatus::OK && entry.check == FrameCheck::OK;
            const auto value
                = whole ? std::string(entry.value.data, entry.value.data + entry.value.size)
                        : std::string();
            if(spec.replaceable)
            {
                if(!whole || !isRecord(value))
                {
                    ++recordBad;
                }
                else if(value.size() == WIDEST_RECORD)
                {
                    ++widest;
                }
                else
                {
                    ++narrower;
                }
            }
            else
            {
                (whole && value.rfind("proc", 0) == 0 ? codeOk : codeBad) += 1;
            }
        }
    }
    std::cout << "RESULT role=check-race keys=" << keys << " codeOk=" << codeOk
              << " codeBad=" << codeBad << " widest=" << widest << " narrower=" << narrower
              << " recordBad=" << recordBad << "\n";
    return 0;
}

int soakRole(const Options& options)
{
    auto cache = makeCache(options);
    const auto tag = options.text("tag");
    const auto seconds = options.number("seconds", 60);
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::seconds(seconds);
    long long second = -1;
    CacheCounters before = cache->counters(CODE_NAMESPACE);
    double slowestMs = 0;
    int notStored = 0;
    int totalNotStored = 0;
    double totalSlowestMs = 0;
    const auto flush = [&](long long which) {
        const auto now = cache->counters(CODE_NAMESPACE);
        std::cout << "SOAK sec=" << which << " writesL2=" << now.writesL2 - before.writesL2
                  << " failuresL2=" << now.writeFailuresL2 - before.writeFailuresL2
                  << " slowestMs=" << static_cast<long long>(slowestMs)
                  << " notStored=" << notStored << "\n";
        before = now;
        slowestMs = 0;
        notStored = 0;
    };
    for(int i = 0; Clock::now() < deadline; ++i)
    {
        const auto now = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - start);
        if(now.count() != second)
        {
            if(second >= 0)
            {
                flush(second);
            }
            second = now.count();
        }
        const auto t0 = Clock::now();
        const auto result = cache->put(
            codeSpec(), bytesOf(tag + "/" + std::to_string(i)), bytesOf(valueFor(tag, i, 1024)));
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        slowestMs = std::max(slowestMs, ms);
        totalSlowestMs = std::max(totalSlowestMs, ms);
        if(result != CacheWrite::STORED)
        {
            ++notStored;
            ++totalNotStored;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    flush(second);
    std::cout << "RESULT role=soak tag=" << tag << " notStored=" << totalNotStored
              << " slowestMs=" << static_cast<long long>(totalSlowestMs);
    printCounters("", cache->counters(CODE_NAMESPACE));
    std::cout << "\n";
    return 0;
}

void printReport(const std::string& role,
                 const MaintenanceResult& result,
                 const MaintenanceReport& report)
{
    std::cout << "RESULT role=" << role << " status=" << static_cast<int>(result.status)
              << " added=" << report.added << " skipped=" << report.skipped
              << " conflicts=" << report.conflicts << " failed=" << report.failed;
    if(!result.message.empty())
    {
        std::cout << " message=\"" << result.message << "\"";
    }
    std::cout << "\n";
}

int publishRole(const Options& options)
{
    auto cache = makeCache(options);
    MaintenanceReport report;
    const auto result = cache->publish(
        "", options.text("dest"), {CODE_NAMESPACE, RECORD_NAMESPACE}, false, report);
    printReport("publish", result, report);
    return 0;
}

int mergeRole(const Options& options)
{
    auto cache = makeCache(options);
    MaintenanceReport report;
    const auto result = cache->mergeSources(split(options.text("sources"), ';'),
                                            options.text("dest"),
                                            {CODE_NAMESPACE, RECORD_NAMESPACE},
                                            report);
    printReport("merge", result, report);
    return 0;
}

int nfsReadRole(const Options& options)
{
    const auto keys = static_cast<int>(options.number("keys", 100));
    const auto records = static_cast<int>(options.number("records", 10));
    const auto size = static_cast<size_t>(options.number("size", 4096));
    const auto tags = split(options.text("tags"), ',');
    const auto deadline = Clock::now() + std::chrono::seconds(options.number("seconds", 30));
    long long passes = 0;
    long long codeHits = 0;
    long long codeMisses = 0;
    long long wrong = 0;
    long long recordHits = 0;
    long long recordWrong = 0;
    long long bad = 0;
    while(Clock::now() < deadline)
    {
        // A new cache with no L1, so every read goes to the shared directory.
        auto cache = makeCache(options, true);
        for(const auto& tag : tags)
        {
            for(int i = 0; i < keys; ++i)
            {
                const auto value = cache->get(codeSpec(), bytesOf(tag + "/" + std::to_string(i)));
                if(!value)
                {
                    ++codeMisses;
                }
                else if(textOf(*value->bytes) != valueFor(tag, i, size))
                {
                    ++wrong;
                }
                else
                {
                    ++codeHits;
                }
            }
        }
        for(int k = 0; k < records; ++k)
        {
            const auto value = cache->get(recordSpec(), bytesOf("rec/" + std::to_string(k)));
            if(value)
            {
                (isRecord(textOf(*value->bytes)) ? recordHits : recordWrong) += 1;
            }
        }
        bad += static_cast<long long>(cache->counters(CODE_NAMESPACE).badEntries
                                      + cache->counters(RECORD_NAMESPACE).badEntries);
        ++passes;
    }
    std::cout << "RESULT role=nfs-read passes=" << passes << " codeHits=" << codeHits
              << " codeMisses=" << codeMisses << " wrong=" << wrong << " recordHits=" << recordHits
              << " recordWrong=" << recordWrong << " bad=" << bad << "\n";
    return 0;
}

int nfsChurnRole(const Options& options)
{
    auto cache = makeCache(options);
    const auto records = static_cast<int>(options.number("records", 10));
    const auto deadline = Clock::now() + std::chrono::seconds(options.number("seconds", 30));
    size_t width = 1;
    long long rewrites = 0;
    while(Clock::now() < deadline && width < 60000)
    {
        for(int k = 0; k < records; ++k)
        {
            cache->merge(recordSpec(),
                         bytesOf("rec/" + std::to_string(k)),
                         bytesOf(std::string(width, 'r')),
                         longerWins);
            ++rewrites;
        }
        ++width;
    }
    std::cout << "RESULT role=nfs-churn rewrites=" << rewrites << " width=" << width;
    printCounters("", cache->counters(RECORD_NAMESPACE));
    std::cout << "\n";
    return 0;
}

// Latency: single store calls, timed without the core in the way (RFC 0026 §8.4 C9).

/// Histogram buckets 5% wide: bucket b holds calls of [1.05^b, 1.05^(b+1)) microseconds.
constexpr double BUCKET_RATIO = 1.05;
constexpr const char* LATENCY_NAMESPACE = "multinode/latency";

/// The store for @p url as the cache would open it, but with deadlines no call reaches, so the
/// whole distribution is seen rather than cut off at the default deadline. A writable file root
/// is created.
std::unique_ptr<ICacheStore> openMeasuredStore(const std::string& url, bool writable)
{
    if(const auto root = fileSourcePath(url))
    {
        if(writable)
        {
            std::filesystem::create_directories(*root);
        }
        FileStoreOptions options;
        options.root = *root;
        options.nodeLocal = false;
        options.readOnly = !writable;
        options.groupReadable = writable;
        return std::make_unique<FileCacheStore>(std::move(options));
    }
    // Long enough that no call is cut short.
    const char sep = url.find('?') == std::string::npos ? '?' : '&';
    return CacheStorePluginManager::defaultInstance().open(url + sep + "hipdnn_timeout_ms=10000",
                                                           writable);
}

CacheAddress latencyAddress(const std::vector<uint8_t>& key, Sha256Digest& digest)
{
    digest = hipdnn_data_sdk::utilities::cache::cacheEntryDigest(LATENCY_NAMESPACE, 1, key);
    CacheAddress address;
    address.nameSpace = LATENCY_NAMESPACE;
    address.digest = digest;
    return address;
}

std::vector<uint8_t> latencyKey(const std::string& prefix, size_t size, long long index)
{
    return bytesOf(prefix + "/" + std::to_string(size) + "/" + std::to_string(index));
}

std::vector<uint8_t> latencyEntry(const std::vector<uint8_t>& key, size_t size)
{
    return hipdnn_data_sdk::utilities::cache::frameCacheEntry(
               LATENCY_NAMESPACE, 1, 0, key, std::vector<uint8_t>(size, 'x'))
        .value_or(std::vector<uint8_t>{});
}

int latencySeedRole(const Options& options)
{
    const auto urls = parseL2SourceList(options.text("l2"));
    auto store = urls.empty() ? nullptr : openMeasuredStore(urls.front(), true);
    if(store == nullptr)
    {
        return 2;
    }
    const auto keys = options.number("keys", 2000);
    const auto size = static_cast<size_t>(options.number("size", 65536));
    int failed = 0;
    for(long long i = 0; i < keys; ++i)
    {
        const auto key = latencyKey("seed", size, i);
        Sha256Digest digest{};
        failed += store->put(latencyAddress(key, digest), latencyEntry(key, size), PutMode::REPLACE)
                          == StoreStatus::OK
                      ? 0
                      : 1;
    }
    std::cout << "RESULT role=lat-seed keys=" << keys << " size=" << size << " failed=" << failed
              << "\n";
    return 0;
}

int latencyRole(const Options& options)
{
    const auto urls = parseL2SourceList(options.text("l2"));
    const auto op = options.text("op", "get");
    const bool put = op == "put";
    auto store = urls.empty() ? nullptr : openMeasuredStore(urls.front(), put);
    if(store == nullptr || (op != "get" && op != "put"))
    {
        return 2;
    }
    const auto id = options.number("id");
    const auto keys = options.number("keys", 2000);
    const auto size = static_cast<size_t>(options.number("size", 65536));
    const auto seconds = options.number("seconds", 15);
    std::mt19937_64 random(static_cast<uint64_t>(id) * 104729 + 7);
    std::uniform_int_distribution<long long> pick(0, keys - 1);
    const auto payload = std::vector<uint8_t>(size, 'x');

    std::map<long long, long long> buckets;
    long long calls = 0;
    long long failures = 0;
    double slowestUs = 0;
    long long index = 0;
    const auto runPrefix
        = "p" + std::to_string(id) + "-"
          + std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    const auto once = [&](bool timed) {
        // New keys every run, so a put never meets an entry an earlier measurement wrote.
        const auto key
            = put ? latencyKey(runPrefix, size, index++) : latencyKey("seed", size, pick(random));
        Sha256Digest digest{};
        const auto address = latencyAddress(key, digest);
        const auto entry = put ? latencyEntry(key, size) : std::vector<uint8_t>{};
        std::vector<uint8_t> out;
        const auto t0 = Clock::now();
        const auto status
            = put ? store->put(address, entry, PutMode::IF_ABSENT) : store->get(address, out);
        const auto us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        if(!timed)
        {
            return;
        }
        ++calls;
        failures += status == StoreStatus::OK ? 0 : 1;
        slowestUs = std::max(slowestUs, us);
        const auto bucket
            = us < 1 ? 0
                     : static_cast<long long>(std::floor(std::log(us) / std::log(BUCKET_RATIO)));
        ++buckets[bucket];
    };
    // A second untimed, to open connections and warm caches as a running process has.
    const auto warm = Clock::now() + std::chrono::seconds(1);
    while(Clock::now() < warm)
    {
        once(false);
    }
    const auto deadline = Clock::now() + std::chrono::seconds(seconds);
    while(Clock::now() < deadline)
    {
        once(true);
    }
    std::cout << "LATENCY op=" << op << " size=" << size << " calls=" << calls
              << " failures=" << failures << " maxUs=" << static_cast<long long>(slowestUs)
              << " buckets=";
    bool first = true;
    for(const auto& [bucket, count] : buckets)
    {
        std::cout << (first ? "" : ",") << bucket << ":" << count;
        first = false;
    }
    std::cout << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        std::cerr << "usage: hipdnn_cache_multinode_test <role> --name=value ...\n";
        return 2;
    }
    try
    {
        Options options;
        for(int i = 2; i < argc; ++i)
        {
            const std::string argument(argv[i]);
            const auto equals = argument.find('=');
            if(argument.rfind("--", 0) != 0 || equals == std::string::npos)
            {
                std::cerr << "bad argument: " << argument << "\n";
                return 2;
            }
            options.values[argument.substr(2, equals - 2)] = argument.substr(equals + 1);
        }
        // "{id}" in any value is this process's rank, so one command line serves every task.
        const auto id = options.text("id", "0");
        for(auto& [name, value] : options.values)
        {
            for(auto at = value.find("{id}"); at != std::string::npos; at = value.find("{id}"))
            {
                value.replace(at, 4, id);
            }
        }
        const std::string role(argv[1]);
        if(role == "put")
        {
            return putRole(options);
        }
        if(role == "get")
        {
            return getRole(options);
        }
        if(role == "race")
        {
            return raceRole(options);
        }
        if(role == "check-race")
        {
            return checkRaceRole(options);
        }
        if(role == "soak")
        {
            return soakRole(options);
        }
        if(role == "publish")
        {
            return publishRole(options);
        }
        if(role == "merge")
        {
            return mergeRole(options);
        }
        if(role == "nfs-read")
        {
            return nfsReadRole(options);
        }
        if(role == "nfs-churn")
        {
            return nfsChurnRole(options);
        }
        if(role == "lat-seed")
        {
            return latencySeedRole(options);
        }
        if(role == "latency")
        {
            return latencyRole(options);
        }
        std::cerr << "unknown role: " << role << "\n";
        return 2;
    }
    catch(const std::exception& error)
    {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
