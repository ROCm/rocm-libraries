// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/FileOps.hpp"
#include "cache/StoreMerge.hpp"
#include "cache/UnifiedCache.hpp"
#include "cache/UnifiedCacheState.hpp"
#include "logging/Logging.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <set>
#include <system_error>
#include <utility>

/// @file CacheMaintenance.cpp
/// @brief The unified cache's maintenance calls: publish, merge, prewarm, export, import and
/// prune (RFC 0026 §8.6, §8.7, §11.2). They are the only implementation of these operations;
/// the C API only parses arguments and reports the result.
namespace hipdnn_backend::cache
{

using hipdnn_data_sdk::utilities::Sha256;
using hipdnn_data_sdk::utilities::Sha256Digest;
using hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_PINNED;
using hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_REPLACEABLE;
using hipdnn_data_sdk::utilities::cache::cacheEntryDigest;
using hipdnn_data_sdk::utilities::cache::ConstBytes;
using hipdnn_data_sdk::utilities::cache::FrameCheck;
using hipdnn_data_sdk::utilities::cache::isCorruptFrameCheck;
using hipdnn_data_sdk::utilities::cache::parseFramedCacheEntry;
using hipdnn_data_sdk::utilities::cache::readFramedCacheEntry;

/// A store a maintenance call works on: owned, or this process's L1.
struct UnifiedCache::OpenedStore
{
    std::unique_ptr<ICacheStore> owned;
    ICacheStore* store = nullptr;
    /// The store for messages, with any password redacted.
    std::string name;
    /// The normalized URL, or `file://<L1 root>` for L1, to refuse a copy onto itself.
    std::string identity;
};

namespace
{

/// Package layout, integers little-endian: magic `HDNP`, format version (2), header length (4),
/// header (`name=value` lines), then per entry its framed length (4) and framed bytes, a zero
/// length, the entry count (8), and SHA-256 of every byte before it (32). Every framed entry
/// also carries its own checksum (§8.2).
constexpr std::array<uint8_t, 4> PACKAGE_MAGIC = {'H', 'D', 'N', 'P'};
constexpr uint16_t PACKAGE_FORMAT_VERSION = 1;
constexpr uint32_t MAX_PACKAGE_HEADER_BYTES = 64 * 1024;
/// No store keeps a larger entry (FileCacheStore::MAX_ENTRY_BYTES).
constexpr uint32_t MAX_PACKAGE_ENTRY_BYTES = 64U << 20U;
constexpr uint64_t PINNED_PERCENT = CacheLimitDefaults::PINNED_PERCENT;

MaintenanceResult failure(MaintenanceStatus status, std::string message)
{
    return {status, std::move(message)};
}

uint64_t percentOf(uint64_t value, uint64_t percent)
{
    return value / 100 * percent + value % 100 * percent / 100;
}

template <typename T>
void appendLittleEndian(std::vector<uint8_t>& out, T value)
{
    for(size_t i = 0; i < sizeof(T); ++i)
    {
        out.push_back(static_cast<uint8_t>(static_cast<uint64_t>(value) >> (8 * i)));
    }
}

/// Reads packages sequentially, hashing every byte it returns.
class PackageReader
{
public:
    explicit PackageReader(const std::filesystem::path& path)
        : _in(path, std::ios::binary)
    {
    }

    bool ok() const
    {
        return _ok && static_cast<bool>(_in);
    }

    bool read(uint8_t* data, size_t size)
    {
        if(!_ok)
        {
            return false;
        }
        _in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(size));
        _ok = _in.gcount() == static_cast<std::streamsize>(size);
        if(_ok)
        {
            _hasher.update(data, size);
        }
        return _ok;
    }

    template <typename T>
    T readValue()
    {
        std::array<uint8_t, sizeof(T)> bytes{};
        if(!read(bytes.data(), bytes.size()))
        {
            return 0;
        }
        uint64_t value = 0;
        for(size_t i = 0; i < sizeof(T); ++i)
        {
            value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
        }
        return static_cast<T>(value);
    }

    /// The digest of everything read so far; the reader stops hashing.
    Sha256Digest digest()
    {
        return _hasher.finish();
    }

    /// Reads the trailing checksum without hashing it.
    bool readChecksum(Sha256Digest& out)
    {
        _in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
        return _in.gcount() == static_cast<std::streamsize>(out.size()) && _in.peek() == EOF;
    }

private:
    std::ifstream _in;
    Sha256 _hasher;
    bool _ok = true;
};

/// Reads the package header; false if it is not a package this build reads.
bool readPackageHeader(PackageReader& reader, std::string& header)
{
    std::array<uint8_t, 4> magic{};
    if(!reader.read(magic.data(), magic.size()) || magic != PACKAGE_MAGIC)
    {
        return false;
    }
    if(reader.readValue<uint16_t>() != PACKAGE_FORMAT_VERSION)
    {
        return false;
    }
    const auto length = reader.readValue<uint32_t>();
    if(!reader.ok() || length > MAX_PACKAGE_HEADER_BYTES)
    {
        return false;
    }
    header.assign(length, '\0');
    return reader.read(reinterpret_cast<uint8_t*>(header.data()), length);
}

/// Reads the next framed entry into @p framed; false at the end marker or on damage, with
/// @p damaged telling them apart.
bool readPackageEntry(PackageReader& reader, std::vector<uint8_t>& framed, bool& damaged)
{
    const auto length = reader.readValue<uint32_t>();
    if(!reader.ok())
    {
        damaged = true;
        return false;
    }
    if(length == 0)
    {
        return false;
    }
    if(length > MAX_PACKAGE_ENTRY_BYTES)
    {
        damaged = true;
        return false;
    }
    framed.resize(length);
    if(!reader.read(framed.data(), framed.size()))
    {
        damaged = true;
        return false;
    }
    return true;
}

/// The digest an entry belongs under, if its frame is whole; nothing if it is damaged.
std::optional<Sha256Digest> verifiedDigest(const std::vector<uint8_t>& framed)
{
    const auto fields = parseFramedCacheEntry(framed);
    if(fields.check != FrameCheck::OK)
    {
        return std::nullopt;
    }
    return cacheEntryDigest(fields.nameSpace, fields.schemaVersion, fields.key);
}

/// Creates a missing destination root, readable by its group so a team or site cache can be
/// read by its users (§8.6). An existing directory is left as it is.
bool ensureSharedRoot(const std::filesystem::path& root)
{
    std::error_code failed;
    if(std::filesystem::is_directory(root, failed))
    {
        return true;
    }
    if(std::filesystem::create_directories(root, failed))
    {
        std::filesystem::permissions(root,
                                     std::filesystem::perms::owner_all
                                         | std::filesystem::perms::group_read
                                         | std::filesystem::perms::group_exec,
                                     std::filesystem::perm_options::replace,
                                     failed);
    }
    return std::filesystem::is_directory(root, failed);
}

std::string reportText(const MaintenanceReport& report)
{
    return std::to_string(report.added) + " added, " + std::to_string(report.skipped) + " skipped, "
           + std::to_string(report.conflicts) + " in conflict, " + std::to_string(report.failed)
           + " failed";
}

} // namespace

MaintenanceResult UnifiedCache::openForMaintenance(const CacheConfig& config,
                                                   const std::string& url,
                                                   bool writable,
                                                   OpenedStore& out)
{
    std::string normalized;
    if(url.empty())
    {
        const auto state = storeFor(config);
        if(!writable)
        {
            if(state->store == nullptr)
            {
                return failure(MaintenanceStatus::UNAVAILABLE,
                               "this process has no node-local cache (L1)");
            }
            out.store = state->store.get();
            out.name = "this process's L1";
            out.identity = state->placement.l1Root ? "file://" + state->placement.l1Root->u8string()
                                                   : "url|" + state->placement.storeUrl;
            return {};
        }
        // The shared root L1 was moved off is the default publish target (§9.2).
        if(!state->placement.relocatedFrom)
        {
            return failure(MaintenanceStatus::BAD_ARGUMENT,
                           "there is no default publish target, as the cache root is "
                           "node-local; name a destination");
        }
        const auto& root = *state->placement.relocatedFrom;
        // The shared root L1 was moved off, not the private relocated one.
        const auto prepared = _rootPreparer(root, config.explicitRoot, false);
        if(prepared != DirectoryState::DIRECTORY)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           "cannot use " + root.u8string() + " (" + toString(prepared) + ")");
        }
        normalized = "file://" + root.u8string();
    }
    else
    {
        normalized = normalizeL2Source(url);
        const auto root = fileSourcePath(normalized);
        if(writable && root && !ensureSharedRoot(*root))
        {
            return failure(MaintenanceStatus::UNAVAILABLE, "cannot create " + root->u8string());
        }
    }

    std::unique_ptr<ICacheStore> store;
    try
    {
        store = _sourceFactory ? _sourceFactory(normalized, writable) : nullptr;
    }
    catch(...)
    {
        store.reset();
    }
    out.name = redactStoreUrl(normalized);
    out.identity = normalized;
    if(store == nullptr)
    {
        return failure(MaintenanceStatus::BAD_ARGUMENT,
                       "no store for " + out.name + " in this build");
    }
    if(writable && !store->capabilities().writable)
    {
        return failure(MaintenanceStatus::UNAVAILABLE, out.name + " is read-only");
    }
    out.owned = std::move(store);
    out.store = out.owned.get();
    return {};
}

std::vector<std::string>
    UnifiedCache::maintenanceNamespaces(const std::vector<std::string>& requested)
{
    std::set<std::string> names;
    if(!requested.empty())
    {
        names.insert(requested.begin(), requested.end());
    }
    else
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        for(const auto& [name, spec] : _namespaces)
        {
            names.insert(name);
        }
        for(const auto& [name, digest] : _used)
        {
            names.insert(name);
        }
    }
    names.erase(std::string());
    return {names.begin(), names.end()};
}

void UnifiedCache::copyEntry(ICacheStore& to,
                             const std::vector<uint8_t>& framed,
                             const Sha256Digest& digest,
                             MaintenanceReport& report)
{
    const auto fields = parseFramedCacheEntry(framed);
    if(fields.check != FrameCheck::OK
       || cacheEntryDigest(fields.nameSpace, fields.schemaVersion, fields.key) != digest)
    {
        ++report.failed;
        return;
    }
    const std::string nameSpace(fields.nameSpace);
    if(isLocalOnly(nameSpace))
    {
        // An imported package may carry them; they describe the node that wrote them (§8.5).
        return;
    }
    const CacheAddress address{nameSpace, digest, (fields.flags & CACHE_ENTRY_PINNED) != 0};

    // An entry whose bytes the destination already holds is not rewritten, so readers on other
    // NFS clients do not get ESTALE from a needless replace (§8.6).
    std::vector<uint8_t> existing;
    const auto read = to.get(address, existing);
    if(read == StoreStatus::OK && existing == framed)
    {
        ++report.skipped;
        return;
    }
    if(read != StoreStatus::OK && read != StoreStatus::MISS)
    {
        // Never write over an entry that could not be read.
        ++report.failed;
        return;
    }
    const auto existingCheck
        = read == StoreStatus::OK
              ? readFramedCacheEntry(existing, nameSpace, fields.schemaVersion, fields.key).check
              : FrameCheck::TRUNCATED;
    if(read == StoreStatus::OK && existingCheck != FrameCheck::OK
       && !isCorruptFrameCheck(existingCheck))
    {
        // Intact entry written with a newer format or flag bit: leave it untouched (§8.2).
        ++report.skipped;
        return;
    }
    const bool existingValid = read == StoreStatus::OK && existingCheck == FrameCheck::OK;
    if((fields.flags & CACHE_ENTRY_REPLACEABLE) == 0)
    {
        // Write-once: the destination's entry stays. A damaged one is replaced (§8.2).
        if(existingValid)
        {
            ++report.conflicts;
            return;
        }
        auto status
            = to.put(address, framed, existing.empty() ? PutMode::IF_ABSENT : PutMode::REPLACE);
        if(status == StoreStatus::UNSUPPORTED)
        {
            // Without hard links; any two writes of a write-once key are equivalent (§8.8).
            status = to.put(address, framed, PutMode::REPLACE);
        }
        if(status == StoreStatus::OK)
        {
            ++report.added;
        }
        else if(status == StoreStatus::EXISTS)
        {
            ++report.skipped;
        }
        else
        {
            ++report.failed;
        }
        return;
    }

    // A record: the namespace's merge rule, or last writer wins without one (§8.6, §11.3).
    std::optional<NamespaceSpec> spec;
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto found = _namespaces.find(nameSpace);
        if(found != _namespaces.end() && found->second.mergeRule
           && found->second.schemaVersion == fields.schemaVersion)
        {
            spec = found->second;
        }
    }
    if(spec)
    {
        try
        {
            const auto outcome = detail::mergeIntoStore(
                to, address, *spec, fields.key, fields.value, spec->mergeRule, entryLimit(*spec));
            if(outcome.status != StoreStatus::OK)
            {
                ++report.failed;
            }
            else if(outcome.replaced)
            {
                ++report.added;
            }
            else
            {
                ++report.skipped;
            }
        }
        catch(...)
        {
            // A throwing rule is a failed entry, not a failed call.
            ++report.failed;
        }
        return;
    }
    if(to.put(address, framed, PutMode::REPLACE) == StoreStatus::OK)
    {
        ++report.added;
    }
    else
    {
        ++report.failed;
    }
}

void UnifiedCache::copyEntries(ICacheStore& from,
                               ICacheStore& to,
                               const std::vector<std::string>& nameSpaces,
                               bool usedOnly,
                               const std::function<bool(const std::string&)>& accept,
                               MaintenanceReport& report)
{
    std::set<std::pair<std::string, Sha256Digest>> used;
    if(usedOnly)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        used = _used;
    }
    for(const auto& nameSpace : nameSpaces)
    {
        // Local-only namespaces never cross between stores (§8.5).
        if(isLocalOnly(nameSpace) || (accept && !accept(nameSpace)))
        {
            continue;
        }
        std::vector<Sha256Digest> digests;
        if(from.enumerate(nameSpace, digests) != StoreStatus::OK)
        {
            ++report.failed;
            logOnce("maintenance-enumerate|" + from.describe() + "|" + nameSpace,
                    "unified cache: cannot list " + nameSpace + " in " + from.describe(),
                    true);
            continue;
        }
        // Sorted, so a copy visits entries in the same order on every run.
        std::sort(digests.begin(), digests.end());
        digests.erase(std::unique(digests.begin(), digests.end()), digests.end());
        for(const auto& digest : digests)
        {
            if(usedOnly && used.count({nameSpace, digest}) == 0)
            {
                continue;
            }
            std::vector<uint8_t> framed;
            auto status = StoreStatus::MISS;
            for(const bool pinned : {false, true})
            {
                status = from.get(CacheAddress{nameSpace, digest, pinned}, framed);
                if(status != StoreStatus::MISS)
                {
                    break;
                }
            }
            if(status == StoreStatus::MISS)
            {
                // Removed since it was listed.
                continue;
            }
            if(status != StoreStatus::OK)
            {
                ++report.failed;
                continue;
            }
            copyEntry(to, framed, digest, report);
        }
    }
}

MaintenanceResult UnifiedCache::publish(const std::string& source,
                                        const std::string& destination,
                                        const std::vector<std::string>& nameSpaces,
                                        bool usedOnly,
                                        MaintenanceReport& report)
{
    report = {};
    try
    {
        const auto config = _configSource();
        if(config.persistenceDisabled)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           "persistence is off (HIPDNN_DISABLE_CACHE)");
        }
        OpenedStore from;
        if(auto opened = openForMaintenance(config, source, false, from);
           opened.status != MaintenanceStatus::OK)
        {
            return opened;
        }
        if(!from.store->capabilities().enumerable)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           from.name + " cannot list its entries, so it cannot be published");
        }
        const auto names = maintenanceNamespaces(nameSpaces);
        if(names.empty())
        {
            return failure(MaintenanceStatus::BAD_ARGUMENT,
                           "no namespaces to publish: this process registered and used none, "
                           "so name them");
        }
        OpenedStore to;
        if(auto opened = openForMaintenance(config, destination, true, to);
           opened.status != MaintenanceStatus::OK)
        {
            return opened;
        }
        if(from.identity == to.identity)
        {
            return failure(MaintenanceStatus::BAD_ARGUMENT,
                           "the source and the destination are the same store");
        }
        copyEntries(*from.store, *to.store, names, usedOnly, nullptr, report);
        HIPDNN_BACKEND_LOG_INFO(
            "unified cache: published {} into {}: {}", from.name, to.name, reportText(report));
        return {};
    }
    catch(...)
    {
        return failure(MaintenanceStatus::UNAVAILABLE, "publish failed unexpectedly");
    }
}

MaintenanceResult UnifiedCache::mergeSources(const std::vector<std::string>& sources,
                                             const std::string& destination,
                                             const std::vector<std::string>& nameSpaces,
                                             MaintenanceReport& report)
{
    report = {};
    if(sources.empty())
    {
        return failure(MaintenanceStatus::BAD_ARGUMENT, "merge needs at least one source");
    }
    for(const auto& source : sources)
    {
        MaintenanceReport one;
        auto result = publish(source, destination, nameSpaces, false, one);
        report.added += one.added;
        report.skipped += one.skipped;
        report.conflicts += one.conflicts;
        report.failed += one.failed;
        if(result.status != MaintenanceStatus::OK)
        {
            result.message = (source.empty() ? std::string("L1") : redactStoreUrl(source)) + ": "
                             + result.message;
            return result;
        }
    }
    return {};
}

MaintenanceResult UnifiedCache::prewarm(const std::string& source,
                                        const std::vector<std::string>& nameSpaces,
                                        MaintenanceReport& report)
{
    report = {};
    try
    {
        const auto config = _configSource();
        if(config.persistenceDisabled)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           "persistence is off (HIPDNN_DISABLE_CACHE)");
        }
        const auto state = storeFor(config);
        if(state->store == nullptr || !prepareForWrite(state))
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           "this process has no usable node-local cache (L1) to pre-warm");
        }
        const auto names = maintenanceNamespaces(nameSpaces);
        if(names.empty())
        {
            return failure(MaintenanceStatus::BAD_ARGUMENT,
                           "no namespaces to pre-warm: this process registered and used none, "
                           "so name them");
        }

        // Every L2 source in lookup order, or the one named. The first copy of a write-once
        // entry stays, as at lookup (§8.5).
        std::vector<std::pair<std::string, bool>> sources;
        if(source.empty())
        {
            for(const auto& slot : sourcesFor(config, *state))
            {
                sources.emplace_back(slot.source->url, slot.codeAllowed);
            }
        }
        else
        {
            sources.emplace_back(source, true);
        }
        bool l1CodeAllowed = false;
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            l1CodeAllowed = state->codeAllowed;
        }

        for(const auto& [url, sourceCodeAllowed] : sources)
        {
            OpenedStore from;
            if(auto opened = openForMaintenance(config, url, false, from);
               opened.status != MaintenanceStatus::OK)
            {
                return opened;
            }
            if(!from.store->capabilities().enumerable)
            {
                return failure(MaintenanceStatus::UNAVAILABLE,
                               from.name + " cannot list its entries, so it cannot pre-warm");
            }
            const bool codeAllowed = l1CodeAllowed && sourceCodeAllowed;
            const auto accept = [&](const std::string& nameSpace) {
                const auto mode = config.modeFor(nameSpace);
                if(mode != NamespaceMode::LOCAL && mode != NamespaceMode::FULL)
                {
                    return false;
                }
                if(codeAllowed)
                {
                    return true;
                }
                // Code stays out of L1 under secure execution (§9.3); a namespace not
                // registered may hold code.
                const std::lock_guard<std::mutex> lock(_mutex);
                const auto found = _namespaces.find(nameSpace);
                return found != _namespaces.end() && !found->second.code;
            };
            copyEntries(*from.store, *state->store, names, false, accept, report);
        }

        // The estimate is stale after a bulk copy: rescan, and prune to the caps (§8.7).
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            state->usageKnown = false;
            state->pruneBackoff = 0;
        }
        afterWrite(*state, 0);
        HIPDNN_BACKEND_LOG_INFO("unified cache: pre-warmed L1: {}", reportText(report));
        return {};
    }
    catch(...)
    {
        return failure(MaintenanceStatus::UNAVAILABLE, "pre-warm failed unexpectedly");
    }
}

MaintenanceResult UnifiedCache::exportPackage(const std::string& source,
                                              const std::filesystem::path& package,
                                              const std::vector<std::string>& nameSpaces,
                                              const std::string& stamps,
                                              MaintenanceReport& report)
{
    report = {};
    try
    {
        if(package.empty() || stamps.size() > MAX_PACKAGE_HEADER_BYTES)
        {
            return failure(MaintenanceStatus::BAD_ARGUMENT, "export needs a package path");
        }
        const auto config = _configSource();
        OpenedStore from;
        if(auto opened = openForMaintenance(config, source, false, from);
           opened.status != MaintenanceStatus::OK)
        {
            return opened;
        }
        if(!from.store->capabilities().enumerable)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           from.name + " cannot list its entries, so it cannot be exported");
        }
        const auto names = maintenanceNamespaces(nameSpaces);
        if(names.empty())
        {
            return failure(MaintenanceStatus::BAD_ARGUMENT,
                           "no namespaces to export: this process registered and used none, "
                           "so name them");
        }

        // Written whole to a temp file next to the package, then renamed over it, so a reader
        // sees the old package or the new one (C1).
        auto temp = package;
        temp += ".tmp" + std::to_string(file_ops::processId());
        file_ops::FileHandle file;
        if(file_ops::createExclusive(temp, file) != file_ops::FileError::OK)
        {
            return failure(MaintenanceStatus::UNAVAILABLE, "cannot create " + temp.u8string());
        }
        Sha256 hasher;
        bool written = true;
        const auto emit = [&](const std::vector<uint8_t>& bytes) {
            hasher.update(bytes.data(), bytes.size());
            written = written && file_ops::writeAll(file, bytes) == file_ops::FileError::OK;
        };

        std::vector<uint8_t> head(PACKAGE_MAGIC.begin(), PACKAGE_MAGIC.end());
        appendLittleEndian(head, PACKAGE_FORMAT_VERSION);
        appendLittleEndian(head, static_cast<uint32_t>(stamps.size()));
        head.insert(head.end(), stamps.begin(), stamps.end());
        emit(head);

        uint64_t count = 0;
        for(const auto& nameSpace : names)
        {
            if(isLocalOnly(nameSpace))
            {
                continue;
            }
            std::vector<Sha256Digest> digests;
            if(from.store->enumerate(nameSpace, digests) != StoreStatus::OK)
            {
                ++report.failed;
                continue;
            }
            std::sort(digests.begin(), digests.end());
            digests.erase(std::unique(digests.begin(), digests.end()), digests.end());
            for(const auto& digest : digests)
            {
                std::vector<uint8_t> framed;
                auto status = StoreStatus::MISS;
                for(const bool pinned : {false, true})
                {
                    status = from.store->get(CacheAddress{nameSpace, digest, pinned}, framed);
                    if(status != StoreStatus::MISS)
                    {
                        break;
                    }
                }
                if(status == StoreStatus::MISS)
                {
                    continue;
                }
                const auto verified
                    = status == StoreStatus::OK ? verifiedDigest(framed) : std::nullopt;
                if(!verified || *verified != digest || framed.size() > MAX_PACKAGE_ENTRY_BYTES)
                {
                    ++report.failed;
                    continue;
                }
                std::vector<uint8_t> length;
                appendLittleEndian(length, static_cast<uint32_t>(framed.size()));
                emit(length);
                emit(framed);
                ++count;
            }
        }
        std::vector<uint8_t> tail;
        appendLittleEndian(tail, uint32_t{0});
        appendLittleEndian(tail, count);
        emit(tail);
        const auto checksum = hasher.finish();
        written = written
                  && file_ops::writeAll(file, ConstBytes(checksum.data(), checksum.size()))
                         == file_ops::FileError::OK
                  && file_ops::syncToStorage(file) == file_ops::FileError::OK;
        file.close();
        if(!written || file_ops::replaceFile(temp, package) != file_ops::FileError::OK)
        {
            file_ops::removeFile(temp);
            return failure(MaintenanceStatus::UNAVAILABLE, "cannot write " + package.u8string());
        }
        report.added = count;
        HIPDNN_BACKEND_LOG_INFO(
            "unified cache: exported {} entries of {} to {}", count, from.name, package.u8string());
        return {};
    }
    catch(...)
    {
        return failure(MaintenanceStatus::UNAVAILABLE, "export failed unexpectedly");
    }
}

MaintenanceResult UnifiedCache::importPackage(const std::filesystem::path& package,
                                              const std::string& destination,
                                              MaintenanceReport& report)
{
    report = {};
    try
    {
        // First pass: the whole package, every entry and the checksum, before anything is
        // written, so a damaged package adds nothing (§8.6).
        {
            PackageReader reader(package);
            std::string header;
            if(!reader.ok() || !readPackageHeader(reader, header))
            {
                return failure(MaintenanceStatus::BAD_ARGUMENT,
                               package.u8string() + " is not a cache package this build reads");
            }
            uint64_t count = 0;
            bool damaged = false;
            std::vector<uint8_t> framed;
            while(readPackageEntry(reader, framed, damaged))
            {
                if(!verifiedDigest(framed))
                {
                    damaged = true;
                    break;
                }
                ++count;
            }
            const auto stated = damaged ? 0 : reader.readValue<uint64_t>();
            const auto computed = reader.digest();
            Sha256Digest stored{};
            if(damaged || !reader.ok() || stated != count || !reader.readChecksum(stored)
               || stored != computed)
            {
                return failure(MaintenanceStatus::BAD_ARGUMENT,
                               package.u8string() + " is damaged; nothing was imported");
            }
        }

        const auto config = _configSource();
        if(config.persistenceDisabled)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           "persistence is off (HIPDNN_DISABLE_CACHE)");
        }
        OpenedStore to;
        if(auto opened = openForMaintenance(config, destination, true, to);
           opened.status != MaintenanceStatus::OK)
        {
            return opened;
        }

        // Second pass: copy. Each entry is verified again; one changed since the first pass is
        // counted as failed and not written.
        PackageReader reader(package);
        std::string header;
        readPackageHeader(reader, header);
        bool damaged = false;
        std::vector<uint8_t> framed;
        while(readPackageEntry(reader, framed, damaged))
        {
            const auto digest = verifiedDigest(framed);
            if(!digest)
            {
                ++report.failed;
                continue;
            }
            copyEntry(*to.store, framed, *digest, report);
        }
        if(damaged)
        {
            ++report.failed;
        }
        HIPDNN_BACKEND_LOG_INFO("unified cache: imported {} into {}: {}",
                                package.u8string(),
                                to.name,
                                reportText(report));
        return {};
    }
    catch(...)
    {
        return failure(MaintenanceStatus::UNAVAILABLE, "import failed unexpectedly");
    }
}

MaintenanceResult UnifiedCache::prune(const std::string& store,
                                      uint64_t maxBytes,
                                      uint64_t maxEntries,
                                      MaintenanceReport& report)
{
    report = {};
    try
    {
        const auto config = _configSource();
        std::shared_ptr<StoreState> state;
        std::unique_ptr<ICacheStore> owned;
        ICacheStore* target = nullptr;
        std::string name;
        if(store.empty())
        {
            state = storeFor(config);
            if(state->store == nullptr)
            {
                return failure(MaintenanceStatus::UNAVAILABLE,
                               "this process has no node-local cache (L1)");
            }
            target = state->store.get();
            name = "this process's L1";
            const std::lock_guard<std::mutex> lock(state->mutex);
            maxBytes = maxBytes != 0 ? maxBytes : state->maxBytes;
            maxEntries = maxEntries != 0 ? maxEntries : state->maxEntries;
        }
        else
        {
            // Opened writable, but a missing root is not created to be pruned.
            const auto normalized = normalizeL2Source(store);
            name = redactStoreUrl(normalized);
            try
            {
                owned = _sourceFactory ? _sourceFactory(normalized, true) : nullptr;
            }
            catch(...)
            {
                owned.reset();
            }
            if(owned == nullptr)
            {
                return failure(MaintenanceStatus::BAD_ARGUMENT,
                               "no store for " + name + " in this build");
            }
            target = owned.get();
            maxBytes = maxBytes != 0 ? maxBytes : CacheLimitDefaults::MAX_BYTES;
            maxEntries = maxEntries != 0 ? maxEntries : CacheLimitDefaults::MAX_ENTRIES;
        }
        const auto capabilities = target->capabilities();
        if(!capabilities.writable || !capabilities.enumerable)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           name + " is read-only or cannot list its entries");
        }

        PruneTarget limits;
        limits.maxBytes = maxBytes;
        limits.maxEntries = maxEntries;
        limits.pinnedMaxBytes = CacheLimitDefaults::pinnedByteReserve(maxBytes);
        limits.pinnedMaxEntries = percentOf(maxEntries, PINNED_PERCENT);
        PruneResult result;
        const auto status = target->prune(limits, result);
        report.removedEntries = result.removedEntries;
        report.removedBytes = result.removedBytes;
        if(state)
        {
            const std::lock_guard<std::mutex> lock(state->mutex);
            state->usageKnown = false;
        }
        if(status == StoreStatus::TIMEOUT)
        {
            return failure(MaintenanceStatus::UNAVAILABLE,
                           name + " is being pruned by another process; try again");
        }
        if(status != StoreStatus::OK)
        {
            return failure(MaintenanceStatus::UNAVAILABLE, "pruning " + name + " failed");
        }
        HIPDNN_BACKEND_LOG_INFO("unified cache: pruned {}: {} entries, {} bytes removed",
                                name,
                                report.removedEntries,
                                report.removedBytes);
        return {};
    }
    catch(...)
    {
        return failure(MaintenanceStatus::UNAVAILABLE, "prune failed unexpectedly");
    }
}

} // namespace hipdnn_backend::cache
