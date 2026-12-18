// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/FileCacheStore.hpp"

#include "cache/FileOps.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <random>
#include <system_error>
#include <thread>
#include <utility>

namespace hipdnn_backend::cache
{

namespace fs = std::filesystem;
using file_ops::FileError;
using file_ops::FileHandle;

namespace
{

constexpr std::string_view PINNED_DIRECTORY = "pinned";
constexpr std::string_view ROTATING_DIRECTORY = "rotating";
constexpr std::string_view TEMP_EXTENSION = ".tmp";
constexpr size_t DIGEST_HEX_LENGTH = 64;
/// Attempts at creating a temp file: a name collision or a shard directory removed by a
/// concurrent clear() costs one more.
constexpr int CREATE_ATTEMPTS = 4;
/// Deepest directory nesting a tree walk follows below a class directory.
constexpr int MAX_WALK_DEPTH = 64;

bool isLowerHex(char c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

int hexValue(char c)
{
    return c <= '9' ? c - '0' : c - 'a' + 10;
}

/// True for the file name of an entry: 64 lowercase hex characters.
bool isEntryName(std::string_view name)
{
    return name.size() == DIGEST_HEX_LENGTH && std::all_of(name.begin(), name.end(), isLowerHex);
}

bool isShardName(std::string_view name)
{
    return name.size() == 2 && isLowerHex(name[0]) && isLowerHex(name[1]);
}

bool isTempName(std::string_view name)
{
    return name.size() > TEMP_EXTENSION.size()
           && name.substr(name.size() - TEMP_EXTENSION.size()) == TEMP_EXTENSION;
}

Sha256Digest parseDigest(std::string_view hex)
{
    Sha256Digest digest{};
    for(size_t i = 0; i < digest.size(); ++i)
    {
        digest[i] = static_cast<uint8_t>((hexValue(hex[2 * i]) << 4) | hexValue(hex[2 * i + 1]));
    }
    return digest;
}

/// An error that means the entry or directory went away, which a scan tolerates.
bool isVanished(const std::error_code& ec)
{
    return ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory;
}

/// An error that means the medium or directory refuses writes (C6).
bool isWriteDenied(const std::error_code& ec)
{
    return ec == std::errc::read_only_file_system || ec == std::errc::permission_denied
           || ec == std::errc::operation_not_permitted;
}

void appendHex(std::string& text, uint64_t value)
{
    constexpr std::string_view HEX_DIGITS = "0123456789abcdef";
    std::array<char, 16> digits{};
    size_t count = 0;
    do
    {
        digits[count++] = HEX_DIGITS[static_cast<size_t>(value & 0xF)];
        value >>= 4;
    } while(value != 0);
    while(count > 0)
    {
        text.push_back(digits[--count]);
    }
}

uint64_t mix(uint64_t value)
{
    // splitmix64 finalizer.
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

uint64_t processSeed()
{
    uint64_t seed = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    try
    {
        std::random_device device;
        seed ^= (static_cast<uint64_t>(device()) << 32) | device();
    }
    catch(...)
    {
        // No entropy source: the clock, process ID and counter still make names unique enough,
        // and exclusive create catches the rest.
        return seed;
    }
    return seed;
}

/// A value for the random part of a temp file name. Uniqueness does not depend on it: the name
/// also holds the host, process and thread, and the file is created exclusively.
uint64_t nextRandom()
{
    static const uint64_t s_seed = processSeed();
    static std::atomic<uint64_t> s_counter{0};
    const auto now
        = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    return mix(s_seed ^ mix(s_counter.fetch_add(1, std::memory_order_relaxed) ^ now));
}

/// The file operation behind the calling thread's most recent failed store call, and the system
/// error it reported. Every public method clears it first; failureDetail() reports it.
struct FailedOperation
{
    const char* name = nullptr;
    uint32_t code = 0;
};

thread_local FailedOperation lastFailedOperation;

/// Records that @p operation, the file operation just called, failed.
void noteFailure(const char* operation) noexcept
{
    lastFailedOperation = FailedOperation{operation, file_ops::lastErrorCode()};
}

void clearFailure() noexcept
{
    lastFailedOperation = FailedOperation{};
}

/// Waits at most @p wait for an exclusive lock on @p file.
StoreStatus lockWithin(const FileHandle& file, std::chrono::milliseconds wait)
{
    constexpr std::chrono::milliseconds POLL_INTERVAL{2};
    const auto deadline = std::chrono::steady_clock::now() + wait;
    while(true)
    {
        const auto error = file_ops::tryLockExclusive(file);
        if(error == FileError::OK)
        {
            return StoreStatus::OK;
        }
        if(error != FileError::BUSY)
        {
            noteFailure("tryLockExclusive");
            return StoreStatus::FAILED;
        }
        const auto now = std::chrono::steady_clock::now();
        if(now >= deadline)
        {
            return StoreStatus::TIMEOUT;
        }
        std::this_thread::sleep_for(
            std::min<std::chrono::steady_clock::duration>(POLL_INTERVAL, deadline - now));
    }
}

/// Releases a lock taken with lockWithin() when it goes out of scope.
class HeldLock
{
public:
    explicit HeldLock(const FileHandle& file)
        : _file(file)
    {
    }
    ~HeldLock()
    {
        file_ops::unlockFile(_file);
    }
    HeldLock(const HeldLock&) = delete;
    HeldLock& operator=(const HeldLock&) = delete;

private:
    const FileHandle& _file;
};

#if !defined(_WIN32) || defined(_CPPLIB_VER)
constexpr bool CHILD_CHECKED_BY_SYM_STATUS = true;
#else
constexpr bool CHILD_CHECKED_BY_SYM_STATUS = false;
#endif

/// Calls @p visit for every regular file below @p directory, without following symbolic links.
/// Entries and directories that vanish during the walk are skipped. Returns false if any other
/// error stopped part of the walk.
template <typename Visit>
bool walkFiles(const fs::path& directory, int depth, Visit& visit, bool allowRootSymlink = false)
{
    if(!allowRootSymlink && file_ops::isReparseOrSymlink(directory))
    {
        return true;
    }
    std::error_code ec;
    fs::directory_iterator it(file_ops::filesystemPath(directory), ec);
    bool complete = true;
    while(!ec && it != fs::directory_iterator())
    {
        const auto& entry = *it;
        std::error_code statusError;
        const auto status = entry.symlink_status(statusError);
        if(statusError)
        {
            complete = complete && isVanished(statusError);
        }
        else if(fs::is_directory(status))
        {
            // At the depth limit a directory is skipped, not reported as an error.
            if(depth > 0)
            {
                complete = walkFiles(entry.path(), depth - 1, visit, CHILD_CHECKED_BY_SYM_STATUS)
                           && complete;
            }
        }
        else if(fs::is_regular_file(status))
        {
            visit(entry);
        }
        it.increment(ec);
    }
    return complete && (!ec || isVanished(ec));
}

/// One entry or temp file seen by a scan.
struct ScannedFile
{
    fs::path path;
    uint64_t size = 0;
    fs::file_time_type modified;
};

/// Reads the size and modification time of a walked file. False if it vanished or cannot be
/// read.
bool scanFile(const fs::directory_entry& entry, ScannedFile& out)
{
    std::error_code ec;
    const auto size = entry.file_size(ec);
    if(ec)
    {
        return false;
    }
    const auto modified = entry.last_write_time(ec);
    if(ec)
    {
        return false;
    }
    out.path = entry.path();
    out.size = static_cast<uint64_t>(size);
    out.modified = modified;
    return true;
}

} // namespace

FileCacheStore::FileCacheStore(FileStoreOptions options)
    : _options(std::move(options))
    , _readOnly(_options.readOnly)
{
    try
    {
        _hostName = file_ops::hostName();
    }
    catch(...)
    {
        _hostName.clear();
    }
}

bool FileCacheStore::isValidNamespace(std::string_view nameSpace)
{
    if(nameSpace.empty() || nameSpace.front() == '/' || nameSpace.back() == '/')
    {
        return false;
    }
    char previous = '\0';
    for(const char c : nameSpace)
    {
        const bool component
            = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if(!component && (c != '/' || previous == '/'))
        {
            return false;
        }
        previous = c;
    }
    return true;
}

fs::path FileCacheStore::classDirectory(bool pinned) const
{
    return _options.root / (pinned ? PINNED_DIRECTORY : ROTATING_DIRECTORY);
}

fs::path FileCacheStore::entryPath(const CacheAddress& address) const
{
    if(_options.root.empty() || !isValidNamespace(address.nameSpace))
    {
        return {};
    }
    auto path = classDirectory(address.pinned);
    size_t start = 0;
    while(start <= address.nameSpace.size())
    {
        const auto end = std::min(address.nameSpace.find('/', start), address.nameSpace.size());
        path /= address.nameSpace.substr(start, end - start);
        start = end + 1;
    }
    const auto hex = hipdnn_data_sdk::utilities::toHex(address.digest);
    path /= hex.substr(0, 2);
    path /= hex.substr(2, 2);
    path /= hex;
    return path;
}

std::string FileCacheStore::describe() const
{
    try
    {
        return _options.root.u8string();
    }
    catch(...)
    {
        return {};
    }
}

std::string FileCacheStore::failureDetail() const
{
    const auto failed = lastFailedOperation;
    if(failed.name == nullptr)
    {
        return {};
    }
    try
    {
        std::string text(failed.name);
        text += " failed";
        if(failed.code != 0)
        {
            text += " with system error ";
            text += std::to_string(failed.code);
        }
        return text;
    }
    catch(...)
    {
        return {};
    }
}

bool FileCacheStore::writable() const noexcept
{
    return !_readOnly.load(std::memory_order_relaxed);
}

void FileCacheStore::markReadOnly() noexcept
{
    _readOnly.store(true, std::memory_order_relaxed);
}

StoreCapabilities FileCacheStore::capabilities() const
{
    StoreCapabilities caps;
    caps.writable = writable();
    caps.persistent = true;
    caps.sharedReadSafe = true;
    caps.sharedWriteSafe = false;
    caps.enumerable = true;
    caps.atomicMerge = _options.nodeLocal && caps.writable;
    return caps;
}

StoreStatus FileCacheStore::get(const CacheAddress& address, std::vector<uint8_t>& out)
{
    clearFailure();
    try
    {
        return getImpl(address, out);
    }
    catch(...)
    {
        out.clear();
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::getImpl(const CacheAddress& address, std::vector<uint8_t>& out) const
{
    out.clear();
    const auto entry = entryPath(address);
    if(entry.empty())
    {
        return StoreStatus::FAILED;
    }
    FileHandle file;
    const char* operation = "openForRead";
    auto error = file_ops::openForRead(entry, file);
    if(error == FileError::OK)
    {
        operation = "readAll";
        error = file_ops::readAll(file, MAX_ENTRY_BYTES, out);
    }
    switch(error)
    {
    case FileError::OK:
        return StoreStatus::OK;
    case FileError::NOT_FOUND:
        return StoreStatus::MISS;
    default:
        noteFailure(operation);
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::put(const CacheAddress& address, ConstBytes framed, PutMode mode)
{
    clearFailure();
    try
    {
        return putImpl(address, framed, mode);
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::putImpl(const CacheAddress& address, ConstBytes framed, PutMode mode)
{
    if(!writable())
    {
        return StoreStatus::READ_ONLY;
    }
    const auto entry = entryPath(address);
    if(entry.empty() || framed.size > MAX_ENTRY_BYTES)
    {
        return StoreStatus::FAILED;
    }
    return writeEntry(address, entry, framed, mode);
}

StoreStatus FileCacheStore::createShardDirectories(const CacheAddress& address)
{
    // The root must exist (the core creates it on first write). Each directory below it is
    // created in turn; a missing root shows up as NOT_FOUND on the first one.
    auto directory = classDirectory(address.pinned);
    const auto shard = entryPath(address).parent_path();
    const auto relative = shard.lexically_relative(directory);
    auto next = relative.begin();
    while(true)
    {
        switch(file_ops::makeDirectory(directory))
        {
        case FileError::OK:
            break;
        case FileError::READ_ONLY:
            noteFailure("makeDirectory");
            markReadOnly();
            return StoreStatus::READ_ONLY;
        default:
            noteFailure("makeDirectory");
            return StoreStatus::FAILED;
        }
        if(next == relative.end())
        {
            return StoreStatus::OK;
        }
        directory /= *next;
        ++next;
    }
}

std::string FileCacheStore::tempSuffix() const
{
    std::string suffix;
    suffix.push_back('.');
    suffix += _hostName.empty() ? std::string("host") : _hostName;
    suffix.push_back('.');
    appendHex(suffix, file_ops::processId());
    suffix.push_back('.');
    appendHex(suffix,
              static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id())));
    suffix.push_back('.');
    appendHex(suffix, nextRandom());
    suffix += TEMP_EXTENSION;
    return suffix;
}

StoreStatus FileCacheStore::writeEntry(const CacheAddress& address,
                                       const fs::path& entry,
                                       ConstBytes bytes,
                                       PutMode mode)
{
    // Directories are created only when the first create fails for lack of them, so a write to
    // an existing shard costs no extra calls.
    FileHandle file;
    fs::path temp;
    auto created = false;
    for(int attempt = 0; attempt < CREATE_ATTEMPTS && !created; ++attempt)
    {
        temp = entry;
        temp += tempSuffix();
        switch(file_ops::createExclusive(temp, file))
        {
        case FileError::OK:
            created = true;
            break;
        case FileError::EXISTS:
            break;
        case FileError::NOT_FOUND:
        {
            const auto status = createShardDirectories(address);
            if(status != StoreStatus::OK)
            {
                return status;
            }
            break;
        }
        case FileError::READ_ONLY:
            noteFailure("createExclusive");
            markReadOnly();
            return StoreStatus::READ_ONLY;
        default:
            noteFailure("createExclusive");
            return StoreStatus::FAILED;
        }
    }
    if(!created)
    {
        noteFailure("createExclusive");
        return StoreStatus::FAILED;
    }

    const char* operation = "writeAll";
    auto written = file_ops::writeAll(file, bytes);
    if(written == FileError::OK && (address.pinned || !_options.nodeLocal || _options.syncRotating))
    {
        operation = "syncToStorage";
        written = file_ops::syncToStorage(file);
    }
    if(written != FileError::OK)
    {
        // Noted before the cleanup, whose own calls must not replace the cause.
        noteFailure(operation);
        file.close();
        file_ops::removeFile(temp);
        if(written == FileError::READ_ONLY)
        {
            markReadOnly();
            return StoreStatus::READ_ONLY;
        }
        return StoreStatus::FAILED;
    }
    file.close();

    if(mode == PutMode::REPLACE)
    {
        const auto replaced = file_ops::replaceFile(temp, entry);
        if(replaced == FileError::OK)
        {
            return StoreStatus::OK;
        }
        noteFailure("replaceFile");
        file_ops::removeFile(temp);
        if(replaced == FileError::READ_ONLY)
        {
            markReadOnly();
            return StoreStatus::READ_ONLY;
        }
        // Everything else, including BUSY (on Windows, another process still holding the entry
        // or the temp file open without delete sharing after replaceFile's retries), is a failed
        // write; the core decides whether an equivalent entry already there makes it harmless
        // (§8.8).
        return StoreStatus::FAILED;
    }

    // IF_ABSENT: link() fails if the name exists, so an existing entry is never replaced, even
    // by a concurrent writer (C2). The temp file goes either way; a failure to remove it after
    // a successful link does not fail the put.
    const auto linked = file_ops::linkFile(temp, entry);
    if(linked != FileError::OK && linked != FileError::EXISTS)
    {
        noteFailure("linkFile");
    }
    file_ops::removeFile(temp);
    switch(linked)
    {
    case FileError::OK:
        return StoreStatus::OK;
    case FileError::EXISTS:
        return StoreStatus::EXISTS;
    case FileError::NOT_SUPPORTED:
        return StoreStatus::UNSUPPORTED;
    case FileError::READ_ONLY:
        markReadOnly();
        return StoreStatus::READ_ONLY;
    default:
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::merge(const CacheAddress& address, const MergeResolver& resolve)
{
    clearFailure();
    try
    {
        return mergeImpl(address, resolve);
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::mergeImpl(const CacheAddress& address, const MergeResolver& resolve)
{
    if(!capabilities().atomicMerge)
    {
        return StoreStatus::UNSUPPORTED;
    }
    const auto entry = entryPath(address);
    if(entry.empty() || !resolve)
    {
        return StoreStatus::FAILED;
    }

    // The lock file is created here, by a write, and never by a read (C3).
    const auto lockPath = entry.parent_path() / SHARD_LOCK_NAME;
    FileHandle lockFile;
    auto opened = file_ops::openLockFile(lockPath, lockFile);
    if(opened == FileError::NOT_FOUND)
    {
        const auto status = createShardDirectories(address);
        if(status != StoreStatus::OK)
        {
            return status;
        }
        opened = file_ops::openLockFile(lockPath, lockFile);
    }
    if(opened == FileError::READ_ONLY)
    {
        noteFailure("openLockFile");
        markReadOnly();
        return StoreStatus::READ_ONLY;
    }
    if(opened != FileError::OK)
    {
        noteFailure("openLockFile");
        return StoreStatus::FAILED;
    }

    const auto locked = lockWithin(lockFile, LOCK_WAIT);
    if(locked != StoreStatus::OK)
    {
        return locked;
    }
    const HeldLock held(lockFile);

    std::optional<std::vector<uint8_t>> existing;
    std::vector<uint8_t> bytes;
    switch(getImpl(address, bytes))
    {
    case StoreStatus::OK:
        existing = std::move(bytes);
        break;
    case StoreStatus::MISS:
        break;
    default:
        return StoreStatus::FAILED;
    }

    const auto resolved = resolve(existing);
    if(!resolved)
    {
        return StoreStatus::OK;
    }
    if(resolved->size() > MAX_ENTRY_BYTES)
    {
        return StoreStatus::FAILED;
    }
    return writeEntry(address, entry, ConstBytes(*resolved), PutMode::REPLACE);
}

StoreStatus FileCacheStore::remove(const CacheAddress& address)
{
    clearFailure();
    try
    {
        if(!writable())
        {
            return StoreStatus::READ_ONLY;
        }
        const auto entry = entryPath(address);
        if(entry.empty())
        {
            return StoreStatus::FAILED;
        }
        switch(file_ops::removeFile(entry))
        {
        case FileError::OK:
            return StoreStatus::OK;
        case FileError::NOT_FOUND:
            return StoreStatus::MISS;
        case FileError::READ_ONLY:
            noteFailure("removeFile");
            markReadOnly();
            return StoreStatus::READ_ONLY;
        default:
            noteFailure("removeFile");
            return StoreStatus::FAILED;
        }
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

void FileCacheStore::touch(const CacheAddress& address)
{
    try
    {
        if(!writable())
        {
            return;
        }
        const auto entry = entryPath(address);
        if(entry.empty())
        {
            return;
        }
        std::error_code ec;
        const auto fsEntry = file_ops::filesystemPath(entry);
        const auto modified = fs::last_write_time(fsEntry, ec);
        if(ec)
        {
            return;
        }
        const auto now = fs::file_time_type::clock::now();
        if(now - modified > TOUCH_INTERVAL)
        {
            fs::last_write_time(fsEntry, now, ec);
        }
    }
    catch(...)
    {
        // Best effort (§8.7): a failed refresh only makes the entry look older.
        return;
    }
}

StoreStatus FileCacheStore::enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out)
{
    clearFailure();
    try
    {
        return enumerateImpl(nameSpace, out);
    }
    catch(...)
    {
        out.clear();
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::enumerateImpl(std::string_view nameSpace,
                                          std::vector<Sha256Digest>& out) const
{
    out.clear();
    CacheAddress address;
    address.nameSpace = nameSpace;
    for(const bool pinned : {false, true})
    {
        address.pinned = pinned;
        // The namespace directory is three levels above any entry path in it.
        const auto entry = entryPath(address);
        if(entry.empty())
        {
            return StoreStatus::FAILED;
        }
        const auto namespaceDirectory = entry.parent_path().parent_path().parent_path();

        // Only `<aa>/<bb>/<digest>` below the namespace directory, so a nested namespace's
        // entries are not counted as this one's.
        std::error_code ec;
        fs::directory_iterator first(file_ops::filesystemPath(namespaceDirectory), ec);
        for(; !ec && first != fs::directory_iterator(); first.increment(ec))
        {
            const auto firstName = first->path().filename().u8string();
            std::error_code statusError;
            if(!isShardName(firstName) || !fs::is_directory(first->symlink_status(statusError)))
            {
                continue;
            }
            std::error_code innerError;
            fs::directory_iterator second(first->path(), innerError);
            for(; !innerError && second != fs::directory_iterator(); second.increment(innerError))
            {
                const auto secondName = second->path().filename().u8string();
                if(!isShardName(secondName)
                   || !fs::is_directory(second->symlink_status(statusError)))
                {
                    continue;
                }
                std::error_code fileError;
                fs::directory_iterator file(second->path(), fileError);
                for(; !fileError && file != fs::directory_iterator(); file.increment(fileError))
                {
                    const auto name = file->path().filename().u8string();
                    if(isEntryName(name) && name.compare(0, 2, firstName) == 0
                       && name.compare(2, 2, secondName) == 0
                       && fs::is_regular_file(file->symlink_status(statusError)))
                    {
                        out.push_back(parseDigest(name));
                    }
                }
                if(fileError && !isVanished(fileError))
                {
                    return StoreStatus::FAILED;
                }
            }
            if(innerError && !isVanished(innerError))
            {
                return StoreStatus::FAILED;
            }
        }
        if(ec && !isVanished(ec))
        {
            return StoreStatus::FAILED;
        }
    }
    return StoreStatus::OK;
}

StoreStatus FileCacheStore::usage(StoreUsage& out)
{
    clearFailure();
    try
    {
        return usageImpl(out);
    }
    catch(...)
    {
        out = {};
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::usageImpl(StoreUsage& out) const
{
    out = {};
    if(_options.root.empty())
    {
        return StoreStatus::FAILED;
    }
    bool complete = true;
    for(const bool pinned : {false, true})
    {
        auto& bytes = pinned ? out.pinnedBytes : out.rotatingBytes;
        auto& entries = pinned ? out.pinnedEntries : out.rotatingEntries;
        auto visit = [&](const fs::directory_entry& file) {
            if(!isEntryName(file.path().filename().u8string()))
            {
                return;
            }
            std::error_code sizeError;
            const auto size = file.file_size(sizeError);
            if(!sizeError)
            {
                bytes += static_cast<uint64_t>(size);
                ++entries;
            }
        };
        complete = walkFiles(classDirectory(pinned), MAX_WALK_DEPTH, visit) && complete;
    }
    return complete ? StoreStatus::OK : StoreStatus::FAILED;
}

StoreStatus FileCacheStore::prune(const PruneTarget& target, PruneResult& result)
{
    clearFailure();
    try
    {
        return pruneImpl(target, result);
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus FileCacheStore::pruneImpl(const PruneTarget& target, PruneResult& result)
{
    result = {};
    if(!writable())
    {
        return StoreStatus::READ_ONLY;
    }
    if(_options.root.empty())
    {
        return StoreStatus::FAILED;
    }
    std::error_code ec;
    if(!fs::is_directory(file_ops::filesystemPath(_options.root), ec))
    {
        // Nothing has been written yet. The root is not created here.
        if(ec && !isVanished(ec))
        {
            return StoreStatus::FAILED;
        }
        result.remainingKnown = true;
        return StoreStatus::OK;
    }

    // On a node-local root one prune runs at a time. On a shared root a lock would have to cross
    // nodes (C5), so concurrent prunes run and only cost ENOENT.
    FileHandle lockFile;
    std::optional<HeldLock> held;
    if(_options.nodeLocal)
    {
        switch(file_ops::openLockFile(_options.root / PRUNE_LOCK_NAME, lockFile))
        {
        case FileError::OK:
            break;
        case FileError::READ_ONLY:
            markReadOnly();
            return StoreStatus::READ_ONLY;
        default:
            return StoreStatus::FAILED;
        }
        const auto locked = lockWithin(lockFile, LOCK_WAIT);
        if(locked != StoreStatus::OK)
        {
            return locked;
        }
        held.emplace(lockFile);
    }

    const auto abandonedBefore = fs::file_time_type::clock::now() - ABANDONED_TEMP_AGE;
    auto removeIfAbandoned = [&](const fs::directory_entry& file) {
        ScannedFile scanned;
        if(isTempName(file.path().filename().u8string()) && scanFile(file, scanned)
           && scanned.modified < abandonedBefore)
        {
            file_ops::removeFile(scanned.path);
        }
    };

    // Temp files directly in the root, left by a crashed writer of an earlier layout or tool.
    bool complete = walkFiles(_options.root, 0, removeIfAbandoned, /*allowRootSymlink=*/true);

    std::vector<ScannedFile> pinnedEntries;
    std::vector<ScannedFile> rotatingEntries;
    for(const bool pinned : {false, true})
    {
        auto& entries = pinned ? pinnedEntries : rotatingEntries;
        auto visit = [&](const fs::directory_entry& file) {
            if(isEntryName(file.path().filename().u8string()))
            {
                ScannedFile scanned;
                if(scanFile(file, scanned))
                {
                    entries.push_back(std::move(scanned));
                }
            }
            else
            {
                removeIfAbandoned(file);
            }
        };
        complete = walkFiles(classDirectory(pinned), MAX_WALK_DEPTH, visit) && complete;
    }

    const auto oldestFirst
        = [](const ScannedFile& a, const ScannedFile& b) { return a.modified < b.modified; };
    std::sort(pinnedEntries.begin(), pinnedEntries.end(), oldestFirst);
    std::sort(rotatingEntries.begin(), rotatingEntries.end(), oldestFirst);

    uint64_t pinnedBytes = 0;
    for(const auto& entry : pinnedEntries)
    {
        pinnedBytes += entry.size;
    }
    uint64_t pinnedCount = pinnedEntries.size();
    uint64_t totalBytes = pinnedBytes;
    for(const auto& entry : rotatingEntries)
    {
        totalBytes += entry.size;
    }
    uint64_t totalCount = pinnedCount + rotatingEntries.size();

    // Removes one entry. An entry another process removed first counts as gone but not as
    // removed by this prune. An entry that cannot be removed stays counted and is skipped.
    bool deniedWrite = false;
    const auto evict = [&](const ScannedFile& entry, bool pinned) {
        const auto error = file_ops::removeFile(entry.path);
        if(error != FileError::OK && error != FileError::NOT_FOUND)
        {
            deniedWrite = deniedWrite || error == FileError::READ_ONLY;
            complete = false;
            return;
        }
        if(error == FileError::OK)
        {
            ++result.removedEntries;
            result.removedBytes += entry.size;
        }
        totalBytes -= entry.size;
        --totalCount;
        if(pinned)
        {
            pinnedBytes -= entry.size;
            --pinnedCount;
        }
    };

    size_t nextPinned = 0;
    while((pinnedBytes > target.pinnedMaxBytes || pinnedCount > target.pinnedMaxEntries)
          && nextPinned < pinnedEntries.size() && !deniedWrite)
    {
        evict(pinnedEntries[nextPinned++], true);
    }

    // Pinned entries within their budget stay, even if the total is still over the target.
    size_t nextRotating = 0;
    while((totalBytes > target.maxBytes || totalCount > target.maxEntries)
          && nextRotating < rotatingEntries.size() && !deniedWrite)
    {
        evict(rotatingEntries[nextRotating++], false);
    }

    result.remaining.pinnedBytes = pinnedBytes;
    result.remaining.pinnedEntries = pinnedCount;
    result.remaining.rotatingBytes = totalBytes - pinnedBytes;
    result.remaining.rotatingEntries = totalCount - pinnedCount;
    result.remainingKnown = complete;
    if(deniedWrite)
    {
        // C6: a store refused a write once reports itself read-only from then on.
        markReadOnly();
        return StoreStatus::READ_ONLY;
    }
    return complete ? StoreStatus::OK : StoreStatus::FAILED;
}

StoreStatus FileCacheStore::clear()
{
    clearFailure();
    try
    {
        if(!writable())
        {
            return StoreStatus::READ_ONLY;
        }
        if(_options.root.empty())
        {
            return StoreStatus::FAILED;
        }
        bool complete = true;
        bool denied = false;
        for(const bool pinned : {false, true})
        {
            const auto directory = classDirectory(pinned);
            if(file_ops::isReparseOrSymlink(directory))
            {
                // Never traverse a symlinked or NTFS-junctioned class directory; unlink only the
                // link/reparse point itself so external target files cannot be deleted.
                std::error_code removeLinkEc;
                fs::remove(file_ops::filesystemPath(directory), removeLinkEc);
                if(removeLinkEc && !isVanished(removeLinkEc))
                {
                    complete = false;
                    denied = denied || isWriteDenied(removeLinkEc);
                }
                continue;
            }
            auto unlinkVisit = [&](const fs::directory_entry& file) {
                const auto err = file_ops::removeFile(file.path());
                if(err != FileError::OK && err != FileError::NOT_FOUND)
                {
                    denied = denied || err == FileError::READ_ONLY;
                    complete = false;
                }
            };
            complete = walkFiles(directory, MAX_WALK_DEPTH + 1, unlinkVisit) && complete;

            std::error_code ec;
            fs::remove_all(file_ops::filesystemPath(directory), ec);
            complete = complete && (!ec || isVanished(ec));
            if(isWriteDenied(ec))
            {
#if defined(_WIN32)
                // On Windows, ERROR_ACCESS_DENIED can come from a file pending deletion by another
                // process, so probe writability directly unless removeFile already saw READ_ONLY.
                if(!denied)
                {
                    FileHandle probe;
                    const auto probePath = directory / ("clear-probe" + tempSuffix());
                    const auto created = file_ops::createExclusive(probePath, probe);
                    if(created == FileError::OK)
                    {
                        probe.close();
                        file_ops::removeFile(probePath);
                    }
                    denied = denied || created == FileError::READ_ONLY;
                }
#else
                denied = true;
#endif
            }
        }
        if(denied)
        {
            markReadOnly();
            return StoreStatus::READ_ONLY;
        }
        return complete ? StoreStatus::OK : StoreStatus::FAILED;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

} // namespace hipdnn_backend::cache
