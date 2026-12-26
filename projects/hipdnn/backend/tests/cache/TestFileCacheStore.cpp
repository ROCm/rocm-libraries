// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CacheStoreHelperValues.hpp"
#include "cache/CachePlacement.hpp"
#include "cache/FileCacheStore.hpp"
#include "cache/FileOps.hpp"

#include <hipdnn_data_sdk/utilities/Sha256.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
// Brings in <windows.h> under the NOMINMAX / WIN32_LEAN_AND_MEAN guard.
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <aclapi.h>
#endif

using namespace hipdnn_backend::cache;
namespace fs = std::filesystem;

namespace
{

constexpr std::string_view CODE_NAMESPACE = "plugins/hip_kernel/code";
constexpr std::string_view RECORD_NAMESPACE = "selection";

Sha256Digest digestOf(std::string_view text)
{
    return hipdnn_data_sdk::utilities::sha256(text);
}

CacheAddress makeAddress(std::string_view nameSpace, std::string_view key, bool pinned = false)
{
    CacheAddress address;
    address.nameSpace = nameSpace;
    address.digest = digestOf(key);
    address.pinned = pinned;
    return address;
}

std::vector<uint8_t> bytesOf(std::string_view text)
{
    return {text.begin(), text.end()};
}

/// Every regular file below @p directory whose name ends with @p suffix.
std::vector<fs::path> filesEndingWith(const fs::path& directory, std::string_view suffix)
{
    std::vector<fs::path> found;
    std::error_code ec;
    for(fs::recursive_directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec))
    {
        const auto name = it->path().filename().string();
        if(it->is_regular_file() && name.size() >= suffix.size()
           && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
        {
            found.push_back(it->path());
        }
    }
    return found;
}

#if defined(__linux__)
/// Every path below @p directory, sorted.
std::vector<fs::path> treeOf(const fs::path& directory)
{
    std::vector<fs::path> paths;
    for(const auto& entry : fs::recursive_directory_iterator(directory))
    {
        paths.push_back(entry.path());
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}
#endif

void setAge(const fs::path& file, std::chrono::minutes age)
{
    fs::last_write_time(file, fs::file_time_type::clock::now() - age);
}

void writeFile(const fs::path& file, std::string_view text)
{
    std::ofstream stream(file, std::ios::binary);
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
}

/// True if @p directory's file system supports hard links, which IF_ABSENT needs.
bool supportsHardLinks(const fs::path& directory)
{
    const auto source = directory / "probe-link-source";
    const auto target = directory / "probe-link-target";
    writeFile(source, "x");
    std::error_code ec;
    fs::create_hard_link(source, target, ec);
    const bool supported = !ec;
    fs::remove(source, ec);
    fs::remove(target, ec);
    return supported;
}

/// True if @p directory's file system gives local flock semantics: a second descriptor cannot
/// take a lock the first holds. merge() and prune() on a node-local root rely on it.
bool supportsFlock([[maybe_unused]] const fs::path& directory)
{
#if defined(__linux__)
    const auto file = directory / "probe.lock";
    const int first = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    const int second = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    const bool supported = first >= 0 && second >= 0 && ::flock(first, LOCK_EX | LOCK_NB) == 0
                           && ::flock(second, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK;
    if(first >= 0)
    {
        ::close(first);
    }
    if(second >= 0)
    {
        ::close(second);
    }
    std::error_code ec;
    fs::remove(file, ec);
    return supported;
#else
    return true;
#endif
}

} // namespace

class TestFileCacheStore : public ::testing::Test
{
protected:
    void SetUp() override
    {
        std::random_device device;
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        _base = fs::temp_directory_path()
                / ("hipdnn_TestFileCacheStore_" + std::string(info->name()) + "_"
                   + std::to_string(device()) + std::to_string(device()));
        fs::create_directories(_base);
        _hasHardLinks = supportsHardLinks(_base);
        _hasFlock = supportsFlock(_base);
        _root = _base / "root";
        fs::create_directory(_root);
    }

    void TearDown() override
    {
        // Tests may leave directories read-only; give them back to the owner before removing.
        std::error_code ec;
        fs::permissions(_root, fs::perms::owner_all, fs::perm_options::add, ec);
        for(fs::recursive_directory_iterator it(_root, ec), end; !ec && it != end; it.increment(ec))
        {
            std::error_code statusError;
            if(it->is_directory(statusError) && !it->is_symlink(statusError))
            {
                fs::permissions(
                    it->path(), fs::perms::owner_all, fs::perm_options::add, statusError);
            }
        }
        fs::remove_all(_base, ec);
    }

    FileStoreOptions options() const
    {
        FileStoreOptions result;
        result.root = _root;
        return result;
    }

    FileStoreOptions relocatedOptions() const
    {
#if defined(__linux__)
        // The shared test runner may have a permissive umask.
        fs::permissions(_base, fs::perms::owner_all);
#endif
        auto result = options();
        result.root = _base / detail::relocatedDirectoryName();
        result.relocated = true;
        return result;
    }

    fs::path _base;
    fs::path _root;
    bool _hasHardLinks = false;
    bool _hasFlock = false;
};

TEST_F(TestFileCacheStore, PutGetRoundTrip)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    const auto value = bytesOf("framed entry bytes");

    EXPECT_EQ(store.put(address, value, PutMode::REPLACE), StoreStatus::OK);

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, value);
}

TEST_F(TestFileCacheStore, LayoutSplitsClassNamespaceAndShards)
{
    FileCacheStore store(options());
    const auto rotating = makeAddress(CODE_NAMESPACE, "key");
    const auto pinned = makeAddress(RECORD_NAMESPACE, "key", true);
    const auto hex = hipdnn_data_sdk::utilities::toHex(rotating.digest);

    EXPECT_EQ(store.entryPath(rotating),
              _root / "rotating" / "plugins" / "hip_kernel" / "code" / hex.substr(0, 2)
                  / hex.substr(2, 2) / hex);
    EXPECT_EQ(store.entryPath(pinned),
              _root / "pinned" / "selection" / hex.substr(0, 2) / hex.substr(2, 2) / hex);

    ASSERT_EQ(store.put(rotating, bytesOf("r"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(pinned, bytesOf("p"), PutMode::REPLACE), StoreStatus::OK);
    EXPECT_TRUE(fs::is_regular_file(store.entryPath(rotating)));
    EXPECT_TRUE(fs::is_regular_file(store.entryPath(pinned)));
#if defined(__linux__)
    // Every directory the store creates is private to the user (§9.3).
    for(auto directory = store.entryPath(rotating).parent_path(); directory != _root;
        directory = directory.parent_path())
    {
        SCOPED_TRACE(directory.string());
        EXPECT_EQ(fs::status(directory).permissions()
                      & (fs::perms::group_all | fs::perms::others_all),
                  fs::perms::none);
    }
#endif
}

TEST_F(TestFileCacheStore, IfAbsentKeepsFirstValue)
{
    if(!_hasHardLinks)
    {
        GTEST_SKIP() << "the temp directory's file system has no hard links";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");

    EXPECT_EQ(store.put(address, bytesOf("first"), PutMode::IF_ABSENT), StoreStatus::OK);
    EXPECT_EQ(store.put(address, bytesOf("second"), PutMode::IF_ABSENT), StoreStatus::EXISTS);

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("first"));
}

TEST_F(TestFileCacheStore, ConcurrentIfAbsentHasOneWinner)
{
    if(!_hasHardLinks)
    {
        GTEST_SKIP() << "the temp directory's file system has no hard links";
    }
    constexpr int THREAD_COUNT = 8;
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "contended");

    std::atomic<int> ready{0};
    std::vector<StoreStatus> statuses(THREAD_COUNT, StoreStatus::FAILED);
    std::vector<std::thread> threads;
    threads.reserve(THREAD_COUNT);
    for(int i = 0; i < THREAD_COUNT; ++i)
    {
        threads.emplace_back([&, i] {
            // Start every put at once, so they race on link().
            ready.fetch_add(1);
            while(ready.load() < THREAD_COUNT)
            {
                std::this_thread::yield();
            }
            statuses[static_cast<size_t>(i)]
                = store.put(address, bytesOf("value " + std::to_string(i)), PutMode::IF_ABSENT);
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    const auto winners = std::count(statuses.begin(), statuses.end(), StoreStatus::OK);
    const auto losers = std::count(statuses.begin(), statuses.end(), StoreStatus::EXISTS);
    EXPECT_EQ(winners, 1);
    EXPECT_EQ(losers, THREAD_COUNT - 1);

    const auto winner = std::find(statuses.begin(), statuses.end(), StoreStatus::OK);
    ASSERT_NE(winner, statuses.end());
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("value " + std::to_string(winner - statuses.begin())));
    EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
}

TEST_F(TestFileCacheStore, ReplaceOverwrites)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");

    EXPECT_EQ(store.put(address, bytesOf("first"), PutMode::REPLACE), StoreStatus::OK)
        << store.failureDetail();
    EXPECT_EQ(store.put(address, bytesOf("second"), PutMode::REPLACE), StoreStatus::OK)
        << store.failureDetail();

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("second"));
}

TEST_F(TestFileCacheStore, BackToBackReplacesInNewDirectoriesSucceed)
{
    // ReplaceOverwrites, repeated. On the Windows CI runners the second rename now and then
    // failed with "path not found" while both files existed, in about 1 of 30 rounds when
    // replaceFile() did not retry that error, so 200 rounds catch a regression in nearly every
    // run.
    constexpr int ROUNDS = 200;
    for(int round = 0; round < ROUNDS; ++round)
    {
        SCOPED_TRACE(round);
        auto storeOptions = options();
        storeOptions.root = _root / std::to_string(round);
        ASSERT_TRUE(fs::create_directory(storeOptions.root));
        FileCacheStore store(storeOptions);
        const auto address = makeAddress(CODE_NAMESPACE, "key");

        ASSERT_EQ(store.put(address, bytesOf("first"), PutMode::REPLACE), StoreStatus::OK)
            << store.failureDetail();
        ASSERT_EQ(store.put(address, bytesOf("second"), PutMode::REPLACE), StoreStatus::OK)
            << store.failureDetail();
        std::vector<uint8_t> out;
        ASSERT_EQ(store.get(address, out), StoreStatus::OK);
        ASSERT_EQ(out, bytesOf("second"));
    }
}

TEST_F(TestFileCacheStore, GetMissCreatesNothing)
{
    auto missingRoot = options();
    missingRoot.root = _base / "absent";
    FileCacheStore absent(missingRoot);
    std::vector<uint8_t> out{1, 2, 3};

    EXPECT_EQ(absent.get(makeAddress(CODE_NAMESPACE, "key"), out), StoreStatus::MISS);
    EXPECT_TRUE(out.empty());
    EXPECT_FALSE(fs::exists(missingRoot.root));

    FileCacheStore store(options());
    EXPECT_EQ(store.get(makeAddress(CODE_NAMESPACE, "key"), out), StoreStatus::MISS);
    EXPECT_TRUE(fs::is_empty(_root));
}

TEST_F(TestFileCacheStore, PutWithMissingRootFailsAndCreatesNothing)
{
    auto missingRoot = options();
    missingRoot.root = _base / "absent";
    FileCacheStore store(missingRoot);

    EXPECT_EQ(store.put(makeAddress(CODE_NAMESPACE, "key"), bytesOf("v"), PutMode::REPLACE),
              StoreStatus::FAILED);
    EXPECT_FALSE(fs::exists(missingRoot.root));
    EXPECT_TRUE(store.capabilities().writable);
}

TEST_F(TestFileCacheStore, RelocatedStoreWaitsForRootPreparation)
{
    const auto relocated = relocatedOptions();
    FileCacheStore store(relocated);
    const auto address = makeAddress(CODE_NAMESPACE, "late");
    std::vector<uint8_t> bytes{1};
    EXPECT_EQ(store.get(address, bytes), StoreStatus::MISS);
    EXPECT_TRUE(bytes.empty());
    EXPECT_EQ(store.put(address, bytesOf("value"), PutMode::REPLACE), StoreStatus::FAILED);
    StoreUsage usage;
    EXPECT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.rotatingEntries, 0u);
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::OK);
    EXPECT_TRUE(result.remainingKnown);
    EXPECT_FALSE(fs::exists(relocated.root));

    ASSERT_EQ(createRelocatedDirectory(relocated.root), DirectoryState::DIRECTORY);
    ASSERT_EQ(store.put(address, bytesOf("value"), PutMode::REPLACE), StoreStatus::OK);
    EXPECT_EQ(store.get(address, bytes), StoreStatus::OK);
    EXPECT_EQ(bytes, bytesOf("value"));
}

TEST_F(TestFileCacheStore, RelocatedStoreRefusesLinkThatAppearedBeforeFirstAccess)
{
    const auto relocated = relocatedOptions();
    FileCacheStore store(relocated);
    FileCacheStore victim(options());
    const auto address = makeAddress(CODE_NAMESPACE, "existing");
    ASSERT_EQ(victim.put(address, bytesOf("outside"), PutMode::REPLACE), StoreStatus::OK);
    const auto entry = victim.entryPath(address);
    setAge(entry, std::chrono::hours(3));
    const auto before = fs::last_write_time(entry);
    std::error_code ec;
    fs::create_directory_symlink(_root, relocated.root, ec);
    if(ec)
    {
        GTEST_SKIP() << "cannot create a directory symlink: " << ec.message();
    }

    std::vector<uint8_t> bytes{1};
    EXPECT_EQ(store.get(address, bytes), StoreStatus::FAILED);
    EXPECT_TRUE(bytes.empty());
    EXPECT_EQ(store.put(address, bytesOf("new"), PutMode::REPLACE), StoreStatus::FAILED);
    EXPECT_EQ(store.merge(address,
                          [](const auto&) {
                              ADD_FAILURE() << "resolver saw an untrusted root";
                              return std::nullopt;
                          }),
              StoreStatus::FAILED);
    store.touch(address);
    EXPECT_EQ(fs::last_write_time(entry), before);
    EXPECT_EQ(store.remove(address), StoreStatus::FAILED);
    std::vector<Sha256Digest> digests;
    EXPECT_EQ(store.enumerate(CODE_NAMESPACE, digests), StoreStatus::FAILED);
    EXPECT_TRUE(digests.empty());
    StoreUsage usage;
    EXPECT_EQ(store.usage(usage), StoreStatus::FAILED);
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::FAILED);
    EXPECT_EQ(store.clear(), StoreStatus::FAILED);
    EXPECT_FALSE(fs::exists(_root / FileCacheStore::PRUNE_LOCK_NAME));
    EXPECT_FALSE(fs::exists(entry.parent_path() / FileCacheStore::SHARD_LOCK_NAME));
    ASSERT_EQ(victim.get(address, bytes), StoreStatus::OK);
    EXPECT_EQ(bytes, bytesOf("outside"));
}

TEST_F(TestFileCacheStore, InvalidNamespacesRejected)
{
    FileCacheStore store(options());
    for(const std::string_view nameSpace : {"",
                                            "/code",
                                            "code/",
                                            "plugins//code",
                                            "Code",
                                            "a/./b",
                                            "a/../b",
                                            "..",
                                            ".",
                                            "a b",
                                            "a.b",
                                            "a\\b"})
    {
        SCOPED_TRACE(std::string(nameSpace));
        EXPECT_FALSE(FileCacheStore::isValidNamespace(nameSpace));
        const auto address = makeAddress(nameSpace, "key");
        std::vector<uint8_t> out;
        std::vector<Sha256Digest> digests;
        EXPECT_TRUE(store.entryPath(address).empty());
        EXPECT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::FAILED);
        EXPECT_EQ(store.get(address, out), StoreStatus::FAILED);
        EXPECT_EQ(store.remove(address), StoreStatus::FAILED);
        EXPECT_EQ(store.enumerate(nameSpace, digests), StoreStatus::FAILED);
    }
    EXPECT_TRUE(fs::is_empty(_root));

    EXPECT_TRUE(FileCacheStore::isValidNamespace("plugins/hip_kernel/code"));
    EXPECT_TRUE(FileCacheStore::isValidNamespace("a-b_c9"));
}

TEST_F(TestFileCacheStore, PutLeavesNoTempFile)
{
    if(!_hasHardLinks)
    {
        GTEST_SKIP() << "the temp directory's file system has no hard links";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");

    EXPECT_EQ(store.put(address, bytesOf("a"), PutMode::REPLACE), StoreStatus::OK);
    EXPECT_EQ(store.put(address, bytesOf("b"), PutMode::REPLACE), StoreStatus::OK);
    EXPECT_EQ(store.put(address, bytesOf("c"), PutMode::IF_ABSENT), StoreStatus::EXISTS);
    EXPECT_EQ(store.put(makeAddress(CODE_NAMESPACE, "other"), bytesOf("d"), PutMode::IF_ABSENT),
              StoreStatus::OK);

    EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
}

TEST_F(TestFileCacheStore, FailedReplaceRemovesTempFile)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    // A non-empty directory under the entry's name makes the final rename fail.
    const auto entry = store.entryPath(address);
    fs::create_directories(entry);
    writeFile(entry / "occupant", "x");

    EXPECT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::FAILED);
    EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
    EXPECT_TRUE(fs::is_directory(entry));
    EXPECT_TRUE(store.capabilities().writable);
}

TEST_F(TestFileCacheStore, FailureDetailNamesTheFailedCallAndItsSystemError)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    const auto entry = store.entryPath(address);
    fs::create_directories(entry);
    writeFile(entry / "occupant", "x");

    // The rename fails; the cleanup that removes the temp file afterwards succeeds and must not
    // replace the cause.
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::FAILED);
    const auto detail = store.failureDetail();
    const std::string prefix = "replaceFile failed with system error ";
    EXPECT_EQ(detail.substr(0, prefix.size()), prefix) << detail;
    EXPECT_GT(detail.size(), prefix.size()) << detail;

    // The next call starts over.
    EXPECT_EQ(store.put(makeAddress(CODE_NAMESPACE, "other"), bytesOf("w"), PutMode::REPLACE),
              StoreStatus::OK);
    EXPECT_EQ(store.failureDetail(), "");
}

TEST_F(TestFileCacheStore, RemoveDeletesEntry)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);

    EXPECT_EQ(store.remove(address), StoreStatus::OK);
    EXPECT_EQ(store.remove(address), StoreStatus::MISS);
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::MISS);
}

TEST_F(TestFileCacheStore, GetRefusesOversizedFile)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    // Sparse, so the test writes nothing.
    fs::resize_file(store.entryPath(address), FileCacheStore::MAX_ENTRY_BYTES + 1);

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::FAILED);
    EXPECT_TRUE(out.empty());
}

TEST_F(TestFileCacheStore, EnumerateListsBothClassesOnly)
{
    FileCacheStore store(options());
    const auto rotating = makeAddress("ns", "a");
    const auto pinned = makeAddress("ns", "b", true);
    ASSERT_EQ(store.put(rotating, bytesOf("1"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(pinned, bytesOf("2"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(makeAddress("ns/nested", "c"), bytesOf("3"), PutMode::REPLACE),
              StoreStatus::OK);
    ASSERT_EQ(store.put(makeAddress("other", "d"), bytesOf("4"), PutMode::REPLACE),
              StoreStatus::OK);
    const auto shard = store.entryPath(rotating).parent_path();
    writeFile(shard / "not-an-entry", "x");
    writeFile(shard / (hipdnn_data_sdk::utilities::toHex(rotating.digest) + ".host.1.2.3.tmp"),
              "x");

    std::vector<Sha256Digest> digests;
    EXPECT_EQ(store.enumerate("ns", digests), StoreStatus::OK);
    const std::set<Sha256Digest> found(digests.begin(), digests.end());
    EXPECT_EQ(digests.size(), 2u);
    EXPECT_EQ(found, (std::set<Sha256Digest>{rotating.digest, pinned.digest}));

    EXPECT_EQ(store.enumerate("absent", digests), StoreStatus::OK);
    EXPECT_TRUE(digests.empty());
}

TEST_F(TestFileCacheStore, UsageCountsEntriesByClass)
{
    FileCacheStore store(options());
    ASSERT_EQ(store.put(makeAddress("ns", "a"), bytesOf("abc"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(makeAddress("ns", "b"), bytesOf("abcde"), PutMode::REPLACE),
              StoreStatus::OK);
    const auto pinned = makeAddress("records", "c", true);
    ASSERT_EQ(store.put(pinned, bytesOf("abcdefg"), PutMode::REPLACE), StoreStatus::OK);
    const auto shard = store.entryPath(pinned).parent_path();
    writeFile(shard / "stray.tmp", "temp bytes");
    writeFile(shard / FileCacheStore::SHARD_LOCK_NAME, "");

    StoreUsage usage;
    EXPECT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.rotatingBytes, 8u);
    EXPECT_EQ(usage.rotatingEntries, 2u);
    EXPECT_EQ(usage.pinnedBytes, 7u);
    EXPECT_EQ(usage.pinnedEntries, 1u);
}

TEST_F(TestFileCacheStore, PruneRemovesOnlyAbandonedTempFiles)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    const auto shard = store.entryPath(address).parent_path();
    const auto digest = store.entryPath(address).filename().string();
    const auto abandoned = shard / (digest + ".host-1.a.2.3.tmp");
    const auto fresh = shard / (digest + ".host.4.5.6.tmp");
    writeFile(abandoned, "old");
    writeFile(fresh, "new");
    setAge(abandoned, std::chrono::hours(25));
    setAge(fresh, std::chrono::hours(23));

    auto otherDigest = digest;
    otherDigest[0] = digest[0] == '0' ? '1' : '0';
    const std::vector<fs::path> unrelated{
        _root / "application.tmp",
        _root / abandoned.filename(),
        shard.parent_path() / abandoned.filename(),
        shard / "entry.host.1.2.3.tmp",
        shard / (otherDigest + ".host.1.2.3.tmp"),
        shard / (digest + ".tmp"),
        shard / (digest + ".host.1.2.tmp"),
        shard / (digest + ".host.1.2.3.4.tmp"),
        shard / (digest + ".host.1.xyz.3.tmp"),
        shard / (digest + "..1.2.3.tmp"),
    };
    for(const auto& file : unrelated)
    {
        writeFile(file, "unrelated");
        setAge(file, std::chrono::hours(25));
    }

    const PruneTarget target{1000, 1000, 1000, 1000};
    PruneResult result;
    EXPECT_EQ(store.prune(target, result), StoreStatus::OK);
    EXPECT_FALSE(fs::exists(abandoned));
    EXPECT_TRUE(fs::exists(fresh));
    for(const auto& file : unrelated)
    {
        EXPECT_TRUE(fs::exists(file)) << file;
    }
    EXPECT_TRUE(fs::exists(store.entryPath(address)));
    EXPECT_EQ(result.removedEntries, 0u);
    EXPECT_EQ(result.removedBytes, 0u);
}

TEST_F(TestFileCacheStore, PruneEvictsRotatingOldestFirstThenPinned)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto pinned = makeAddress(RECORD_NAMESPACE, "pinned", true);
    const auto oldest = makeAddress(CODE_NAMESPACE, "oldest");
    const auto middle = makeAddress(CODE_NAMESPACE, "middle");
    const auto newest = makeAddress(CODE_NAMESPACE, "newest");
    for(const auto* address : {&pinned, &oldest, &middle, &newest})
    {
        ASSERT_EQ(store.put(*address, bytesOf("0123456789"), PutMode::REPLACE), StoreStatus::OK);
    }
    // The pinned entry is the oldest of all, but rotating entries go first.
    setAge(store.entryPath(pinned), std::chrono::hours(10));
    setAge(store.entryPath(oldest), std::chrono::hours(3));
    setAge(store.entryPath(middle), std::chrono::hours(2));
    setAge(store.entryPath(newest), std::chrono::hours(1));

    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{1000, 3, 1000, 1000}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1u);
    EXPECT_EQ(result.removedBytes, 10u);
    EXPECT_FALSE(fs::exists(store.entryPath(oldest)));
    EXPECT_TRUE(fs::exists(store.entryPath(middle)));
    EXPECT_TRUE(fs::exists(store.entryPath(pinned)));

    // A byte cap: 30 bytes remain, 15 allowed, so two rotating entries go and the pinned stays.
    EXPECT_EQ(store.prune(PruneTarget{15, 1000, 1000, 1000}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 2u);
    EXPECT_FALSE(fs::exists(store.entryPath(middle)));
    EXPECT_FALSE(fs::exists(store.entryPath(newest)));
    EXPECT_TRUE(fs::exists(store.entryPath(pinned)));

    // With no rotating entry left, a pinned entry within its budget stays even though the total
    // is still over (§8.7); only a smaller pinned budget evicts it.
    EXPECT_EQ(store.prune(PruneTarget{0, 0, 1000, 1000}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 0u);
    EXPECT_TRUE(fs::exists(store.entryPath(pinned)));
    ASSERT_TRUE(result.remainingKnown);
    EXPECT_EQ(result.remaining.pinnedEntries, 1u);
    EXPECT_EQ(result.remaining.rotatingEntries, 0u);
    EXPECT_EQ(store.prune(PruneTarget{0, 0, 0, 0}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1u);
    EXPECT_FALSE(fs::exists(store.entryPath(pinned)));
}

TEST_F(TestFileCacheStore, PruneKeepsPinnedWithinBudgetAndEvictsBeyondIt)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto rotating = makeAddress(CODE_NAMESPACE, "rotating");
    const auto oldPinned = makeAddress(RECORD_NAMESPACE, "old", true);
    const auto midPinned = makeAddress(RECORD_NAMESPACE, "mid", true);
    const auto newPinned = makeAddress(RECORD_NAMESPACE, "new", true);
    for(const auto* address : {&rotating, &oldPinned, &midPinned, &newPinned})
    {
        ASSERT_EQ(store.put(*address, bytesOf("0123456789"), PutMode::REPLACE), StoreStatus::OK);
    }
    setAge(store.entryPath(rotating), std::chrono::hours(1));
    setAge(store.entryPath(oldPinned), std::chrono::hours(5));
    setAge(store.entryPath(midPinned), std::chrono::hours(4));
    setAge(store.entryPath(newPinned), std::chrono::hours(3));

    // Within the pinned budget: nothing pinned goes.
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{1000, 1000, 30, 3}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 0u);

    // Beyond it: the oldest pinned entries go until one is left; the rotating entry stays.
    EXPECT_EQ(store.prune(PruneTarget{1000, 1000, 1000, 1}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 2u);
    EXPECT_FALSE(fs::exists(store.entryPath(oldPinned)));
    EXPECT_FALSE(fs::exists(store.entryPath(midPinned)));
    EXPECT_TRUE(fs::exists(store.entryPath(newPinned)));
    EXPECT_TRUE(fs::exists(store.entryPath(rotating)));
}

TEST_F(TestFileCacheStore, TouchedEntrySurvivesPrune)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto touched = makeAddress(CODE_NAMESPACE, "touched");
    const auto untouched = makeAddress(CODE_NAMESPACE, "untouched");
    ASSERT_EQ(store.put(touched, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(untouched, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    setAge(store.entryPath(touched), std::chrono::hours(3));
    setAge(store.entryPath(untouched), std::chrono::hours(3));

    store.touch(touched);

    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{1000, 1, 1000, 1000}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1u);
    EXPECT_TRUE(fs::exists(store.entryPath(touched)));
    EXPECT_FALSE(fs::exists(store.entryPath(untouched)));
}

TEST_F(TestFileCacheStore, PruneOnMissingRootIsEmpty)
{
    auto missingRoot = options();
    missingRoot.root = _base / "absent";
    FileCacheStore store(missingRoot);

    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::OK);
    EXPECT_FALSE(fs::exists(missingRoot.root));
}

TEST_F(TestFileCacheStore, TouchRefreshesOnlyOldEntries)
{
    FileCacheStore store(options());
    const auto old = makeAddress(CODE_NAMESPACE, "old");
    const auto fresh = makeAddress(CODE_NAMESPACE, "fresh");
    ASSERT_EQ(store.put(old, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(fresh, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    setAge(store.entryPath(old), std::chrono::hours(2));
    setAge(store.entryPath(fresh), std::chrono::minutes(10));
    const auto freshTime = fs::last_write_time(store.entryPath(fresh));

    store.touch(old);
    store.touch(fresh);
    store.touch(makeAddress(CODE_NAMESPACE, "missing"));

    const auto age = fs::file_time_type::clock::now() - fs::last_write_time(store.entryPath(old));
    EXPECT_LT(age, std::chrono::minutes(1));
    EXPECT_EQ(fs::last_write_time(store.entryPath(fresh)), freshTime);
}

TEST_F(TestFileCacheStore, MergeSeesExistingValueAndStoresResult)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(RECORD_NAMESPACE, "key", true);

    std::optional<std::vector<uint8_t>> seen{bytesOf("unset")};
    EXPECT_EQ(store.merge(address,
                          [&](const std::optional<std::vector<uint8_t>>& existing) {
                              seen = existing;
                              return std::optional<std::vector<uint8_t>>(bytesOf("first"));
                          }),
              StoreStatus::OK);
    EXPECT_FALSE(seen.has_value());

    EXPECT_EQ(store.merge(address,
                          [&](const std::optional<std::vector<uint8_t>>& existing) {
                              seen = existing;
                              return std::optional<std::vector<uint8_t>>(bytesOf("second"));
                          }),
              StoreStatus::OK);
    EXPECT_EQ(seen, bytesOf("first"));

    // A resolver that returns nothing keeps the existing entry.
    EXPECT_EQ(store.merge(address,
                          [](const std::optional<std::vector<uint8_t>>&) {
                              return std::optional<std::vector<uint8_t>>();
                          }),
              StoreStatus::OK);
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("second"));
    EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
}

TEST_F(TestFileCacheStore, MergeUnsupportedOnSharedRoot)
{
    auto shared = options();
    shared.nodeLocal = false;
    FileCacheStore store(shared);
    EXPECT_FALSE(store.capabilities().atomicMerge);

    bool called = false;
    EXPECT_EQ(store.merge(makeAddress(RECORD_NAMESPACE, "key"),
                          [&](const std::optional<std::vector<uint8_t>>&) {
                              called = true;
                              return std::optional<std::vector<uint8_t>>(bytesOf("v"));
                          }),
              StoreStatus::UNSUPPORTED);
    EXPECT_FALSE(called);
    EXPECT_TRUE(fs::is_empty(_root));
}

TEST_F(TestFileCacheStore, CapabilitiesAndDescribe)
{
    const FileCacheStore store(options());
    const auto caps = store.capabilities();
    EXPECT_TRUE(caps.writable);
    EXPECT_TRUE(caps.persistent);
    EXPECT_TRUE(caps.sharedReadSafe);
    EXPECT_FALSE(caps.sharedWriteSafe);
    EXPECT_TRUE(caps.enumerable);
    EXPECT_TRUE(caps.atomicMerge);
    EXPECT_EQ(store.describe(), _root.u8string());
}

TEST_F(TestFileCacheStore, ReadOnlyOptionRefusesWrites)
{
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    {
        FileCacheStore writer(options());
        ASSERT_EQ(writer.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    }
    auto readOnly = options();
    readOnly.readOnly = true;
    FileCacheStore store(readOnly);

    EXPECT_FALSE(store.capabilities().writable);
    EXPECT_FALSE(store.capabilities().atomicMerge);
    EXPECT_EQ(store.put(address, bytesOf("w"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    EXPECT_EQ(store.remove(address), StoreStatus::READ_ONLY);
    EXPECT_EQ(store.clear(), StoreStatus::READ_ONLY);
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::READ_ONLY);

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("v"));
}

TEST_F(TestFileCacheStore, ClearRemovesEntriesAndKeepsRoot)
{
    FileCacheStore store(options());
    const auto rotating = makeAddress(CODE_NAMESPACE, "a");
    const auto pinned = makeAddress(RECORD_NAMESPACE, "b", true);
    ASSERT_EQ(store.put(rotating, bytesOf("1"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(store.put(pinned, bytesOf("2"), PutMode::REPLACE), StoreStatus::OK);

    EXPECT_EQ(store.clear(), StoreStatus::OK);

    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(rotating, out), StoreStatus::MISS);
    EXPECT_EQ(store.get(pinned, out), StoreStatus::MISS);
    StoreUsage usage;
    EXPECT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.rotatingEntries + usage.pinnedEntries, 0u);
    EXPECT_TRUE(fs::is_directory(_root));

    // The store keeps working after a clear.
    EXPECT_EQ(store.put(rotating, bytesOf("3"), PutMode::REPLACE), StoreStatus::OK);
}

namespace
{

/// Takes the store's exclusive lock on @p file through its own handle, as another process would.
class ForeignLock
{
public:
    explicit ForeignLock(const fs::path& file)
    {
        _locked = file_ops::openLockFile(file, _file) == file_ops::FileError::OK
                  && file_ops::tryLockExclusive(_file) == file_ops::FileError::OK;
    }

    bool locked() const
    {
        return _locked;
    }

private:
    file_ops::FileHandle _file;
    bool _locked = false;
};

} // namespace

TEST_F(TestFileCacheStore, MergeTimesOutWhileLockHeld)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(RECORD_NAMESPACE, "key", true);
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    const ForeignLock lock(store.entryPath(address).parent_path()
                           / FileCacheStore::SHARD_LOCK_NAME);
    ASSERT_TRUE(lock.locked());

    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(store.merge(address,
                          [](const std::optional<std::vector<uint8_t>>&) {
                              return std::optional<std::vector<uint8_t>>(bytesOf("w"));
                          }),
              StoreStatus::TIMEOUT);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));
}

TEST_F(TestFileCacheStore, PruneTimesOutWhileLockHeld)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const ForeignLock lock(_root / FileCacheStore::PRUNE_LOCK_NAME);
    ASSERT_TRUE(lock.locked());

    PruneResult result;
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::TIMEOUT);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(5));

    // A shared root takes no prune lock.
    auto shared = options();
    shared.nodeLocal = false;
    FileCacheStore sharedStore(shared);
    EXPECT_EQ(sharedStore.prune(PruneTarget{}, result), StoreStatus::OK);
}

TEST_F(TestFileCacheStore, SymlinkedRootWorks)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    const auto link = _base / "link";
    std::error_code linkError;
    fs::create_directory_symlink(_root, link, linkError);
    if(linkError)
    {
        // Windows needs Developer Mode or SeCreateSymbolicLinkPrivilege.
        GTEST_SKIP() << "cannot create a directory symlink: " << linkError.message();
    }
    auto linked = options();
    linked.root = link;
    FileCacheStore store(linked);
    const auto address = makeAddress(CODE_NAMESPACE, "key");

    EXPECT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("v"));
    EXPECT_TRUE(fs::is_regular_file(FileCacheStore(options()).entryPath(address)));

    std::vector<Sha256Digest> digests;
    EXPECT_EQ(store.enumerate(CODE_NAMESPACE, digests), StoreStatus::OK);
    EXPECT_EQ(digests.size(), 1u);
    StoreUsage usage;
    EXPECT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.rotatingEntries, 1u);
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{0, 0, 0, 0}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1u);
    EXPECT_EQ(store.clear(), StoreStatus::OK);
    EXPECT_TRUE(fs::is_symlink(link));
}

TEST_F(TestFileCacheStore, ClearAndGetRefuseClassDirectoryLinksAndEntrySymlinks)
{
    const auto outsideDir = _base / "outside_victim";
    fs::create_directories(outsideDir);
    const auto canary = outsideDir / "canary.bin";
    {
        std::ofstream out(canary, std::ios::binary);
        out << "DO_NOT_DELETE";
    }

    fs::create_directories(_root);
    const auto rotatingLink = _root / "rotating";
    bool createdClassLink = false;
    {
        std::error_code ec;
        fs::create_directory_symlink(outsideDir, rotatingLink, ec);
        createdClassLink = !ec;
    }
#if defined(_WIN32)
    if(!createdClassLink)
    {
        const std::wstring cmd = L"cmd.exe /c mklink /J \"" + rotatingLink.wstring() + L"\" \""
                                 + outsideDir.wstring() + L"\" >nul 2>&1";
        createdClassLink = (::_wsystem(cmd.c_str()) == 0) && fs::exists(rotatingLink);
    }
#endif
    if(createdClassLink)
    {
        FileCacheStore store(options());
        EXPECT_EQ(store.clear(), StoreStatus::OK);
        EXPECT_TRUE(fs::is_regular_file(canary)) << "clear() deleted files outside the cache root!";
        EXPECT_FALSE(file_ops::isReparseOrSymlink(rotatingLink));
    }

    // Replace a valid entry file with a file symlink to canary: openForRead/get must refuse it.
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "symlink_entry");
    ASSERT_EQ(store.put(address, bytesOf("legit"), PutMode::REPLACE), StoreStatus::OK);
    const auto entryPath = store.entryPath(address);
    ASSERT_EQ(file_ops::removeFile(entryPath), file_ops::FileError::OK);
    std::error_code fileLinkEc;
    fs::create_symlink(canary, entryPath, fileLinkEc);
    if(!fileLinkEc)
    {
        file_ops::FileHandle fh;
        EXPECT_NE(file_ops::openForRead(entryPath, fh), file_ops::FileError::OK);
        setAge(canary, std::chrono::hours(2));
        const auto before = fs::last_write_time(canary);
        store.touch(address);
        EXPECT_EQ(fs::last_write_time(canary), before);
        std::vector<uint8_t> out;
        EXPECT_EQ(store.get(address, out), StoreStatus::FAILED);
        EXPECT_TRUE(out.empty());
        EXPECT_TRUE(fs::is_regular_file(canary));
    }
}

#if defined(__linux__)

namespace
{

/// Sets every directory from @p directory down to mode @p mode, deepest first.
void setTreeMode(const fs::path& directory, mode_t mode)
{
    std::vector<fs::path> directories{directory};
    for(const auto& entry : fs::recursive_directory_iterator(directory))
    {
        if(entry.is_directory() && !entry.is_symlink())
        {
            directories.push_back(entry.path());
        }
    }
    std::for_each(directories.rbegin(), directories.rend(), [mode](const fs::path& path) {
        ASSERT_EQ(::chmod(path.c_str(), mode), 0) << path;
    });
}

} // namespace

TEST_F(TestFileCacheStore, RelocatedStoreRejectsNonPrivateRootBeforeCreatingShards)
{
    const auto relocated = relocatedOptions();
    ASSERT_TRUE(fs::create_directory(relocated.root));
    ASSERT_EQ(::chmod(relocated.root.c_str(), 0777), 0);
    FileCacheStore store(relocated);
    const auto address = makeAddress(CODE_NAMESPACE, "unsafe");
    EXPECT_EQ(store.put(address, bytesOf("value"), PutMode::REPLACE), StoreStatus::FAILED);
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::FAILED);
    EXPECT_TRUE(fs::is_empty(relocated.root));
}

TEST_F(TestFileCacheStore, RelocatedStorePinsExistingRootAcrossReplacement)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    const auto relocated = relocatedOptions();
    ASSERT_EQ(createRelocatedDirectory(relocated.root), DirectoryState::DIRECTORY);
    auto ordinary = relocated;
    ordinary.relocated = false;
    FileCacheStore byName(ordinary);
    const auto address = makeAddress(CODE_NAMESPACE, "existing");
    ASSERT_EQ(byName.put(address, bytesOf("original"), PutMode::REPLACE), StoreStatus::OK);
    FileCacheStore store(relocated);

    // Even a replacement with the right owner and permissions must not redirect the first read.
    const auto moved = _base / "moved";
    fs::rename(relocated.root, moved);
    ASSERT_EQ(createRelocatedDirectory(relocated.root), DirectoryState::DIRECTORY);
    ASSERT_EQ(byName.put(address, bytesOf("replacement"), PutMode::REPLACE), StoreStatus::OK);
    const auto other = makeAddress(CODE_NAMESPACE, "replacement-only");
    ASSERT_EQ(byName.put(other, bytesOf("other"), PutMode::REPLACE), StoreStatus::OK);
    const auto before = treeOf(relocated.root);
    std::vector<uint8_t> bytes;
    ASSERT_EQ(store.get(address, bytes), StoreStatus::OK);
    EXPECT_EQ(bytes, bytesOf("original"));
    EXPECT_EQ(store.get(other, bytes), StoreStatus::MISS);
    std::vector<Sha256Digest> digests;
    ASSERT_EQ(store.enumerate(CODE_NAMESPACE, digests), StoreStatus::OK);
    EXPECT_EQ(digests, std::vector<Sha256Digest>{address.digest});
    StoreUsage usage;
    ASSERT_EQ(store.usage(usage), StoreStatus::OK);
    EXPECT_EQ(usage.rotatingEntries, 1u);
    EXPECT_EQ(usage.rotatingBytes, 8u);

    const auto pinned = makeAddress(RECORD_NAMESPACE, "new", true);
    ASSERT_EQ(store.put(pinned, bytesOf("record"), PutMode::REPLACE), StoreStatus::OK);
    EXPECT_EQ(byName.get(pinned, bytes), StoreStatus::MISS);
    EXPECT_EQ(store.remove(pinned), StoreStatus::OK);
    const auto entry = moved / store.entryPath(address).lexically_relative(relocated.root);
    setAge(entry, std::chrono::hours(2));
    const auto oldTime = fs::last_write_time(entry);
    store.touch(address);
    EXPECT_GT(fs::last_write_time(entry), oldTime);
    PruneResult result;
    ASSERT_EQ(store.prune(PruneTarget{}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1u);
    EXPECT_FALSE(fs::exists(entry));
    EXPECT_TRUE(fs::exists(moved / FileCacheStore::PRUNE_LOCK_NAME));
    ASSERT_EQ(store.clear(), StoreStatus::OK);
    EXPECT_FALSE(fs::exists(moved / "rotating"));
    EXPECT_EQ(treeOf(relocated.root), before);
    ASSERT_EQ(byName.get(address, bytes), StoreStatus::OK);
    EXPECT_EQ(bytes, bytesOf("replacement"));
}

TEST_F(TestFileCacheStore, RelocatedMergeStaysUnderLockWhenResolverReplacesRoot)
{
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    const auto relocated = relocatedOptions();
    FileCacheStore store(relocated);
    ASSERT_EQ(createRelocatedDirectory(relocated.root), DirectoryState::DIRECTORY);
    const auto address = makeAddress(RECORD_NAMESPACE, "record", true);
    ASSERT_EQ(store.put(address, bytesOf("before"), PutMode::REPLACE), StoreStatus::OK);
    const auto merged = store.merge(address, [&](const auto& existing) {
        EXPECT_EQ(existing, bytesOf("before"));
        fs::rename(relocated.root, _base / "moved");
        fs::create_directory_symlink(_root, relocated.root);
        return bytesOf("after");
    });
    ASSERT_EQ(merged, StoreStatus::OK);
    EXPECT_TRUE(fs::is_empty(_root));
    std::vector<uint8_t> bytes;
    ASSERT_EQ(store.get(address, bytes), StoreStatus::OK);
    EXPECT_EQ(bytes, bytesOf("after"));
}

TEST_F(TestFileCacheStore, RelocatedStoreNeverRebindsAfterDeletion)
{
    const auto relocated = relocatedOptions();
    ASSERT_EQ(createRelocatedDirectory(relocated.root), DirectoryState::DIRECTORY);
    FileCacheStore store(relocated);
    ASSERT_TRUE(fs::remove(relocated.root));
    ASSERT_EQ(createRelocatedDirectory(relocated.root), DirectoryState::DIRECTORY);
    const auto address = makeAddress(CODE_NAMESPACE, "after-deletion");
    EXPECT_EQ(store.put(address, bytesOf("value"), PutMode::REPLACE), StoreStatus::FAILED);
    EXPECT_TRUE(fs::is_empty(relocated.root));
}

TEST_F(TestFileCacheStore, LockFileSymlinksCannotCreateExternalFiles)
{
    FileCacheStore store(options());
    const auto address = makeAddress(RECORD_NAMESPACE, "key", true);
    ASSERT_EQ(store.put(address, bytesOf("first"), PutMode::REPLACE), StoreStatus::OK);
    const auto shard = store.entryPath(address).parent_path();
    const auto outside = _base / "outside";
    fs::create_symlink(outside, shard / FileCacheStore::SHARD_LOCK_NAME);
    fs::create_symlink(outside, _root / FileCacheStore::PRUNE_LOCK_NAME);
    EXPECT_EQ(store.merge(address, [](const auto&) { return bytesOf("other"); }),
              StoreStatus::FAILED);
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{}, result), StoreStatus::FAILED);
    EXPECT_FALSE(fs::exists(outside));
    EXPECT_TRUE(fs::exists(store.entryPath(address)));
}

TEST_F(TestFileCacheStore, FileSizeLimitFailsWriteWithoutSignallingOrReplacingEntry)
{
    // The limit and signal disposition are process-wide. Run only in a freshly exec'd child,
    // so a regression reports SIGXFSZ as a test failure rather than killing the test runner.
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const auto exercise = [&] {
        FileCacheStore store(options());
        const auto address = makeAddress(CODE_NAMESPACE, "limited");
        struct rlimit limit
        {
        };
        if(::getrlimit(RLIMIT_FSIZE, &limit) != 0 || std::signal(SIGXFSZ, SIG_DFL) == SIG_ERR)
        {
            return false;
        }
        limit.rlim_cur = 4;
        if(::setrlimit(RLIMIT_FSIZE, &limit) != 0
           || store.put(address, bytesOf("four"), PutMode::REPLACE) != StoreStatus::OK
           || store.put(address, bytesOf("large"), PutMode::REPLACE) != StoreStatus::FAILED)
        {
            return false;
        }
        // A second write relative to an existing offset must not write a partial prefix.
        const auto path = _base / "partial";
        file_ops::FileHandle file;
        if(file_ops::createExclusive(path, file) != file_ops::FileError::OK
           || file_ops::writeAll(file, bytesOf("ab")) != file_ops::FileError::OK
           || file_ops::writeAll(file, bytesOf("cde")) != file_ops::FileError::TOO_LARGE
           || fs::file_size(path) != 2u)
        {
            return false;
        }
        std::vector<uint8_t> bytes;
        return store.get(address, bytes) == StoreStatus::OK && bytes == bytesOf("four")
               && filesEndingWith(_root, ".tmp").empty()
               && store.put(address, bytesOf("ok"), PutMode::REPLACE) == StoreStatus::OK;
    };
    // EXPECT_EXIT expands to a switch without a default case.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wswitch-default"
    EXPECT_EXIT(
        {
            const bool success = exercise();
            fs::remove_all(_base); // The child has its own fixture and bypasses TearDown().
            std::_Exit(success ? 0 : 1);
        },
        testing::ExitedWithCode(0),
        "");
#pragma clang diagnostic pop
}

TEST_F(TestFileCacheStore, ReadOnlyRootTurnsStoreReadOnly)
{
    if(::geteuid() == 0)
    {
        GTEST_SKIP() << "root ignores directory permissions";
    }
    FileCacheStore store(options());
    // A pinned entry written before the root turns read-only; the rotating tree does not exist
    // yet, so the next rotating put must create a directory in the root.
    const auto existing = makeAddress(RECORD_NAMESPACE, "existing", true);
    const auto fresh = makeAddress(CODE_NAMESPACE, "fresh");
    ASSERT_EQ(store.put(existing, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    ASSERT_EQ(::chmod(_root.c_str(), 0500), 0);

    EXPECT_EQ(store.put(fresh, bytesOf("v"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    EXPECT_FALSE(store.capabilities().writable);
    EXPECT_FALSE(store.capabilities().atomicMerge);

    // Read-only from then on, even after the medium becomes writable again (C6).
    ASSERT_EQ(::chmod(_root.c_str(), 0700), 0);
    EXPECT_EQ(store.put(fresh, bytesOf("v"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    EXPECT_FALSE(fs::exists(_root / "rotating"));
}

TEST_F(TestFileCacheStore, RefusedRemoveTurnsStoreReadOnly)
{
    if(::geteuid() == 0)
    {
        GTEST_SKIP() << "root ignores directory permissions";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "entry");
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    const auto shard = store.entryPath(address).parent_path();
    ASSERT_EQ(::chmod(shard.c_str(), 0500), 0);

    EXPECT_EQ(store.remove(address), StoreStatus::READ_ONLY);
    // C6: still read-only after the directory becomes writable again.
    ASSERT_EQ(::chmod(shard.c_str(), 0700), 0);
    EXPECT_FALSE(store.capabilities().writable);
    EXPECT_EQ(store.put(makeAddress(CODE_NAMESPACE, "other"), bytesOf("v"), PutMode::REPLACE),
              StoreStatus::READ_ONLY);
}

TEST_F(TestFileCacheStore, RefusedPruneTurnsStoreReadOnly)
{
    if(::geteuid() == 0)
    {
        GTEST_SKIP() << "root ignores directory permissions";
    }
    if(!_hasFlock)
    {
        GTEST_SKIP() << "the temp directory's file system has no local flock";
    }
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "entry");
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    const auto shard = store.entryPath(address).parent_path();
    ASSERT_EQ(::chmod(shard.c_str(), 0500), 0);

    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{0, 0, 0, 0}, result), StoreStatus::READ_ONLY);
    ASSERT_EQ(::chmod(shard.c_str(), 0700), 0);
    EXPECT_FALSE(store.capabilities().writable);
    EXPECT_TRUE(fs::exists(store.entryPath(address)));
}

TEST_F(TestFileCacheStore, RefusedClearTurnsStoreReadOnly)
{
    if(::geteuid() == 0)
    {
        GTEST_SKIP() << "root ignores directory permissions";
    }
    {
        FileCacheStore store(options());
        const auto address = makeAddress(CODE_NAMESPACE, "entry");
        ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
        setTreeMode(_root / "rotating", 0500);

        EXPECT_EQ(store.clear(), StoreStatus::READ_ONLY);
        setTreeMode(_root / "rotating", 0700);
        EXPECT_FALSE(store.capabilities().writable);
    }
    {
        FileCacheStore shardLocked(options());
        const auto address = makeAddress(CODE_NAMESPACE, "shard_entry");
        ASSERT_EQ(shardLocked.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
        const auto shard = shardLocked.entryPath(address).parent_path();
        ASSERT_EQ(::chmod(shard.c_str(), 0500), 0);

        EXPECT_EQ(shardLocked.clear(), StoreStatus::READ_ONLY);
        ASSERT_EQ(::chmod(shard.c_str(), 0700), 0);
        EXPECT_FALSE(shardLocked.capabilities().writable);
    }
    {
        FileCacheStore rootLocked(options());
        const auto address = makeAddress(RECORD_NAMESPACE, "pinned_entry", true);
        ASSERT_EQ(rootLocked.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
        ASSERT_EQ(::chmod(_root.c_str(), 0500), 0);

        EXPECT_EQ(rootLocked.clear(), StoreStatus::READ_ONLY);
        ASSERT_EQ(::chmod(_root.c_str(), 0700), 0);
        EXPECT_FALSE(rootLocked.capabilities().writable);
    }
}

TEST_F(TestFileCacheStore, GetOnReadOnlyRootReadsAndCreatesNothing)
{
    if(::geteuid() == 0)
    {
        GTEST_SKIP() << "root ignores directory permissions";
    }
    const auto existing = makeAddress(RECORD_NAMESPACE, "existing", true);
    {
        FileCacheStore writer(options());
        ASSERT_EQ(writer.put(existing, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    }
    setTreeMode(_root, 0500);
    const auto before = treeOf(_root);

    FileCacheStore store(options());
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(existing, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("v"));
    EXPECT_EQ(store.get(makeAddress(RECORD_NAMESPACE, "missing", true), out), StoreStatus::MISS);
    EXPECT_EQ(store.get(makeAddress(CODE_NAMESPACE, "missing"), out), StoreStatus::MISS);
    store.touch(existing);

    EXPECT_EQ(treeOf(_root), before);
}

#endif // __linux__

#if defined(_WIN32)

namespace
{

/// Opens @p file for reading with only @p share access granted to others, as an antivirus
/// scanner, an indexer or a std::ifstream (no delete sharing) would.
file_ops::FileHandle openSharing(const fs::path& file, DWORD share)
{
    return file_ops::FileHandle(::CreateFileW(
        file.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
}

/// Opens @p directory and marks it for a legacy (non-POSIX) delete, so its name stays, pending
/// deletion, for as long as the returned handle is open.
file_ops::FileHandle holdDeletePending(const fs::path& directory)
{
    file_ops::FileHandle handle(
        ::CreateFileW(directory.c_str(),
                      DELETE | FILE_READ_ATTRIBUTES,
                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                      nullptr,
                      OPEN_EXISTING,
                      FILE_FLAG_BACKUP_SEMANTICS,
                      nullptr));
    FILE_DISPOSITION_INFO info{TRUE};
    if(handle.valid()
       && ::SetFileInformationByHandle(handle.get(), FileDispositionInfo, &info, sizeof(info))
              == FALSE)
    {
        handle.close();
    }
    return handle;
}

/// Denies the current user every right that writes into @p directory or below it, and restores
/// the directory's own access list when destroyed.
class ScopedWriteDenial
{
public:
    explicit ScopedWriteDenial(const fs::path& directory)
        : _directory(directory)
    {
        PACL original = nullptr;
        if(::GetNamedSecurityInfoW(_directory.c_str(),
                                   SE_FILE_OBJECT,
                                   DACL_SECURITY_INFORMATION,
                                   nullptr,
                                   nullptr,
                                   &original,
                                   nullptr,
                                   &_descriptor)
           != ERROR_SUCCESS)
        {
            return;
        }
        _original = original;
        EXPLICIT_ACCESSW deny{};
        deny.grfAccessPermissions = FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY | FILE_WRITE_DATA
                                    | FILE_APPEND_DATA | FILE_WRITE_ATTRIBUTES | FILE_WRITE_EA
                                    | FILE_DELETE_CHILD | DELETE;
        deny.grfAccessMode = DENY_ACCESS;
        deny.grfInheritance = SUB_CONTAINERS_AND_OBJECTS_INHERIT;
        deny.Trustee.TrusteeForm = TRUSTEE_IS_NAME;
        deny.Trustee.ptstrName = const_cast<wchar_t*>(L"CURRENT_USER");
        PACL denied = nullptr;
        _applied = ::SetEntriesInAclW(1, &deny, original, &denied) == ERROR_SUCCESS
                   && ::SetNamedSecurityInfoW(const_cast<wchar_t*>(_directory.c_str()),
                                              SE_FILE_OBJECT,
                                              DACL_SECURITY_INFORMATION,
                                              nullptr,
                                              nullptr,
                                              denied,
                                              nullptr)
                          == ERROR_SUCCESS;
        ::LocalFree(denied);
    }

    ~ScopedWriteDenial()
    {
        restore();
        ::LocalFree(_descriptor);
    }

    ScopedWriteDenial(const ScopedWriteDenial&) = delete;
    ScopedWriteDenial& operator=(const ScopedWriteDenial&) = delete;

    bool applied() const
    {
        return _applied;
    }

    void restore()
    {
        if(_applied)
        {
            // Restoring the directory's list also drops the inherited deny from its children.
            ::SetNamedSecurityInfoW(const_cast<wchar_t*>(_directory.c_str()),
                                    SE_FILE_OBJECT,
                                    DACL_SECURITY_INFORMATION
                                        | UNPROTECTED_DACL_SECURITY_INFORMATION,
                                    nullptr,
                                    nullptr,
                                    _original,
                                    nullptr);
            _applied = false;
        }
    }

private:
    fs::path _directory;
    PSECURITY_DESCRIPTOR _descriptor = nullptr;
    PACL _original = nullptr;
    bool _applied = false;
};

} // namespace

TEST_F(TestFileCacheStore, ReplaceSucceedsWhileAStoreReaderHoldsTheEntry)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    ASSERT_EQ(store.put(address, bytesOf("old value"), PutMode::REPLACE), StoreStatus::OK);

    // The store's readers share delete access, so the POSIX rename replaces the name and the
    // reader keeps the whole old file.
    file_ops::FileHandle reader;
    ASSERT_EQ(file_ops::openForRead(store.entryPath(address), reader), file_ops::FileError::OK);
    EXPECT_EQ(store.put(address, bytesOf("new value"), PutMode::REPLACE), StoreStatus::OK);

    std::vector<uint8_t> held;
    EXPECT_EQ(file_ops::readAll(reader, FileCacheStore::MAX_ENTRY_BYTES, held),
              file_ops::FileError::OK);
    EXPECT_EQ(held, bytesOf("old value"));
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(address, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("new value"));
    EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
}

TEST_F(TestFileCacheStore, ReplaceFailsCleanlyWhileAForeignReaderDeniesDeleteSharing)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    for(const DWORD share : {static_cast<DWORD>(FILE_SHARE_READ | FILE_SHARE_WRITE),
                             static_cast<DWORD>(FILE_SHARE_READ),
                             static_cast<DWORD>(0)})
    {
        SCOPED_TRACE(share);
        ASSERT_EQ(store.put(address, bytesOf("old value"), PutMode::REPLACE), StoreStatus::OK)
            << store.failureDetail();
        {
            const auto foreign = openSharing(store.entryPath(address), share);
            ASSERT_TRUE(foreign.valid());

            // A sharing violation that outlasts replaceFile()'s retries is a failed write: no
            // hang, no torn entry, no temp file, and the store stays writable.
            EXPECT_EQ(store.put(address, bytesOf("new value"), PutMode::REPLACE),
                      StoreStatus::FAILED);
            EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
            EXPECT_TRUE(store.capabilities().writable);
            if((share & FILE_SHARE_READ) != 0)
            {
                std::vector<uint8_t> out;
                EXPECT_EQ(store.get(address, out), StoreStatus::OK);
                EXPECT_EQ(out, bytesOf("old value"));
            }
        }
        EXPECT_EQ(store.put(address, bytesOf("new value"), PutMode::REPLACE), StoreStatus::OK)
            << store.failureDetail();
    }
}

TEST_F(TestFileCacheStore, ReplaceRetriesWhileAForeignHandleBrieflyDeniesDeleteSharing)
{
    // Antivirus scanners and indexers open a file just written for a moment, without delete
    // sharing. A replace that meets such a handle on either file must succeed once it closes.
    // The handle closes about 5 ms after the replace starts: after its first attempt, which
    // follows at once, and well inside the retry window.
    const auto source = _root / "source";
    const auto destination = _root / "destination";
    for(const bool holdSource : {false, true})
    {
        SCOPED_TRACE(holdSource ? "source held" : "destination held");
        writeFile(destination, "old value");
        writeFile(source, "new value");
        auto foreign = openSharing(holdSource ? source : destination,
                                   static_cast<DWORD>(FILE_SHARE_READ | FILE_SHARE_WRITE));
        ASSERT_TRUE(foreign.valid());

        std::thread scanner([&foreign] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            foreign.close();
        });
        const auto replaced = file_ops::replaceFile(source, destination);
        scanner.join();

        EXPECT_EQ(replaced, file_ops::FileError::OK)
            << "system error " << file_ops::lastErrorCode();
        EXPECT_FALSE(fs::exists(source));
        file_ops::FileHandle reader;
        ASSERT_EQ(file_ops::openForRead(destination, reader), file_ops::FileError::OK);
        std::vector<uint8_t> out;
        EXPECT_EQ(file_ops::readAll(reader, FileCacheStore::MAX_ENTRY_BYTES, out),
                  file_ops::FileError::OK);
        EXPECT_EQ(out, bytesOf("new value"));
    }
}

TEST_F(TestFileCacheStore, ACreateThroughAPendingDeleteDoesNotTurnStoreReadOnly)
{
    // A clear() in another process deletes directories while this one writes; Windows reports a
    // create through a name pending deletion as access denied.
    for(const bool shardPending : {true, false})
    {
        SCOPED_TRACE(shardPending ? "shard pending" : "shard's parent pending");
        FileCacheStore store(options());
        const auto address = makeAddress(CODE_NAMESPACE, shardPending ? "shard" : "parent");
        ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
        ASSERT_EQ(store.remove(address), StoreStatus::OK);
        auto pending = store.entryPath(address).parent_path();
        if(!shardPending)
        {
            ASSERT_TRUE(fs::remove(pending));
            pending = pending.parent_path();
        }
        {
            const auto held = holdDeletePending(pending);
            ASSERT_TRUE(held.valid());

            EXPECT_EQ(store.put(address, bytesOf("w"), PutMode::REPLACE), StoreStatus::FAILED);
            EXPECT_TRUE(store.capabilities().writable);
        }
        EXPECT_EQ(store.put(address, bytesOf("x"), PutMode::REPLACE), StoreStatus::OK);
    }
}

TEST_F(TestFileCacheStore, RemovalsThroughAPendingDeleteDoNotTurnStoreReadOnly)
{
    // Another deleter got there first: removing, evicting or clearing a name pending deletion
    // is access denied on Windows, and must count as gone, not as a read-only medium.
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    {
        const auto held = holdDeletePending(store.entryPath(address));
        ASSERT_TRUE(held.valid());
        EXPECT_EQ(store.remove(address), StoreStatus::MISS);
        PruneResult result;
        EXPECT_NE(store.prune(PruneTarget{0, 0, 0, 0}, result), StoreStatus::READ_ONLY);
        EXPECT_NE(store.clear(), StoreStatus::READ_ONLY);
        EXPECT_TRUE(store.capabilities().writable);
    }
    EXPECT_EQ(store.put(address, bytesOf("w"), PutMode::REPLACE), StoreStatus::OK);
}

TEST_F(TestFileCacheStore, WriteDeniedRootTurnsStoreReadOnly)
{
    FileCacheStore store(options());
    // As ReadOnlyRootTurnsStoreReadOnly on Linux, with an access list instead of a mode.
    const auto existing = makeAddress(RECORD_NAMESPACE, "existing", true);
    const auto fresh = makeAddress(CODE_NAMESPACE, "fresh");
    ASSERT_EQ(store.put(existing, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    ScopedWriteDenial denial(_root);
    ASSERT_TRUE(denial.applied());

    EXPECT_EQ(store.put(fresh, bytesOf("v"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    EXPECT_FALSE(store.capabilities().writable);
    std::vector<uint8_t> out;
    EXPECT_EQ(store.get(existing, out), StoreStatus::OK);
    EXPECT_EQ(out, bytesOf("v"));
    EXPECT_EQ(store.get(fresh, out), StoreStatus::MISS);

    // Read-only from then on, even after the medium becomes writable again (C6).
    denial.restore();
    EXPECT_EQ(store.put(fresh, bytesOf("v"), PutMode::REPLACE), StoreStatus::READ_ONLY);
    // Nothing is written after the latch. (How deep the denied write got before it was refused
    // depends on how the account's rights combine with the access list, so an empty shard
    // directory may exist; the entry may not.)
    EXPECT_FALSE(fs::exists(store.entryPath(fresh)));
}

TEST_F(TestFileCacheStore, AReadOnlyAttributeDoesNotPinAnEntry)
{
    FileCacheStore store(options());
    const auto address = makeAddress(CODE_NAMESPACE, "key");
    const auto entry = store.entryPath(address);
    const auto makeReadOnly
        = [&] { ASSERT_NE(::SetFileAttributesW(entry.c_str(), FILE_ATTRIBUTE_READONLY), FALSE); };

    // rename() and unlink() ignore a file's mode on POSIX; the Windows attribute must not
    // block replacing, removing or evicting an entry either.
    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    makeReadOnly();
    EXPECT_EQ(store.put(address, bytesOf("w"), PutMode::REPLACE), StoreStatus::OK);
    makeReadOnly();
    EXPECT_EQ(store.remove(address), StoreStatus::OK);

    ASSERT_EQ(store.put(address, bytesOf("v"), PutMode::REPLACE), StoreStatus::OK);
    makeReadOnly();
    PruneResult result;
    EXPECT_EQ(store.prune(PruneTarget{0, 0, 0, 0}, result), StoreStatus::OK);
    EXPECT_EQ(result.removedEntries, 1u);
    EXPECT_FALSE(fs::exists(entry));
    EXPECT_TRUE(store.capabilities().writable);
}

#endif // _WIN32

#if defined(HIPDNN_CACHE_STORE_HELPER_NAME)

namespace
{

/// The writer helper, which ships beside the test binary. Only its file name is compiled in, so
/// the test also runs from an install tree.
fs::path helperPath()
{
#if defined(_WIN32)
    std::wstring self(MAX_PATH, L'\0');
    while(true)
    {
        const DWORD length
            = ::GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if(length == 0)
        {
            return {};
        }
        if(length < self.size())
        {
            self.resize(length);
            break;
        }
        self.resize(self.size() * 2);
    }
    return fs::path(self).parent_path() / HIPDNN_CACHE_STORE_HELPER_NAME;
#else
    std::error_code ec;
    const auto self = fs::read_symlink("/proc/self/exe", ec);
    return ec ? fs::path() : self.parent_path() / HIPDNN_CACHE_STORE_HELPER_NAME;
#endif
}

/// Helper processes started with CreateProcessW, or with posix_spawn, which is safe in a
/// multithreaded process: the child execs at once and never runs code that could wait on
/// another thread's lock. Every started child is killed if still running and reaped when this
/// goes out of scope, so no exit path leaves a writer behind.
class HelperProcesses
{
public:
    HelperProcesses() = default;
    ~HelperProcesses()
    {
        killAndReap();
    }
    HelperProcesses(const HelperProcesses&) = delete;
    HelperProcesses& operator=(const HelperProcesses&) = delete;

    bool spawn(const fs::path& program, const std::vector<fs::path>& args)
    {
#if defined(_WIN32)
        // Paths cannot hold a double quote, so quoting each argument is enough.
        std::wstring commandLine = L"\"" + program.native() + L"\"";
        for(const auto& arg : args)
        {
            commandLine += L" \"" + arg.native() + L"\"";
        }
        STARTUPINFOW startupInfo{};
        startupInfo.cb = sizeof(startupInfo);
        PROCESS_INFORMATION processInfo{};
        if(::CreateProcessW(program.c_str(),
                            commandLine.data(),
                            nullptr,
                            nullptr,
                            FALSE,
                            0,
                            nullptr,
                            nullptr,
                            &startupInfo,
                            &processInfo)
           == FALSE)
        {
            return false;
        }
        ::CloseHandle(processInfo.hThread);
        _children.push_back({processInfo.hProcess, -1});
        return true;
#else
        std::string programName = program.string();
        std::vector<std::string> argStorage;
        argStorage.reserve(args.size());
        for(const auto& arg : args)
        {
            argStorage.push_back(arg.string());
        }
        std::vector<char*> argv{programName.data()};
        for(auto& arg : argStorage)
        {
            argv.push_back(arg.data());
        }
        argv.push_back(nullptr);
        pid_t pid = -1;
        if(::posix_spawn(&pid, programName.c_str(), nullptr, nullptr, argv.data(), environ) != 0)
        {
            return false;
        }
        _children.push_back({pid, -1});
        return true;
#endif
    }

    /// Reaps children that have exited, without waiting. Returns how many are still running.
    size_t poll()
    {
        size_t running = 0;
        for(auto& child : _children)
        {
            if(child.exitCode != -1)
            {
                continue;
            }
#if defined(_WIN32)
            DWORD code = 0;
            if(::WaitForSingleObject(child.process, 0) == WAIT_OBJECT_0
               && ::GetExitCodeProcess(child.process, &code) != FALSE)
            {
                child.exitCode = static_cast<int>(code);
                ::CloseHandle(child.process);
            }
#else
            int status = 0;
            if(::waitpid(child.process, &status, WNOHANG) == child.process)
            {
                child.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : 128;
            }
#endif
            else
            {
                ++running;
            }
        }
        return running;
    }

    void killAndReap()
    {
        for(auto& child : _children)
        {
            if(child.exitCode == -1)
            {
#if defined(_WIN32)
                ::TerminateProcess(child.process, 128);
                ::WaitForSingleObject(child.process, INFINITE);
                ::CloseHandle(child.process);
#else
                ::kill(child.process, SIGKILL);
                int status = 0;
                while(::waitpid(child.process, &status, 0) < 0 && errno == EINTR)
                {
                }
#endif
                child.exitCode = 128;
            }
        }
    }

    std::vector<int> exitCodes() const
    {
        std::vector<int> codes;
        codes.reserve(_children.size());
        for(const auto& child : _children)
        {
            codes.push_back(child.exitCode);
        }
        return codes;
    }

private:
    struct Child
    {
#if defined(_WIN32)
        HANDLE process;
#else
        pid_t process;
#endif
        int exitCode;
    };
    std::vector<Child> _children;
};

} // namespace

TEST_F(TestFileCacheStore, ConcurrentWritersLeaveWholeValues)
{
    namespace helper = hipdnn_backend::cache::test_helper;
    constexpr auto DEADLINE = std::chrono::seconds(20);

    const auto program = helperPath();
    ASSERT_TRUE(fs::exists(program))
        << "the writer helper is not beside the test binary: " << program;

    HelperProcesses writers;
    for(int writer = 0; writer < helper::WRITER_COUNT; ++writer)
    {
        ASSERT_TRUE(writers.spawn(program,
                                  {_root,
                                   fs::path(std::to_string(writer)),
                                   fs::path(std::to_string(helper::WRITES_PER_WRITER))}))
            << "spawning writer " << writer << " failed";
    }

    // Read while the writers replace the entry: every read is a whole written value or a miss.
    FileCacheStore reader(options());
    const auto address = helper::contendedAddress();
    const auto deadline = std::chrono::steady_clock::now() + DEADLINE;
    size_t reads = 0;
    size_t badReads = 0;
    std::vector<uint8_t> out;
    do
    {
        const auto status = reader.get(address, out);
        ++reads;
        if(status != StoreStatus::MISS
           && (status != StoreStatus::OK || !helper::isWrittenValue(out)))
        {
            ++badReads;
        }
    } while(writers.poll() > 0 && std::chrono::steady_clock::now() < deadline);
    const bool timedOut = writers.poll() > 0;
    writers.killAndReap();

    EXPECT_FALSE(timedOut) << "writers still running after " << DEADLINE.count() << " s";
    EXPECT_GT(reads, 0u);
    EXPECT_EQ(badReads, 0u);
    for(const int code : writers.exitCodes())
    {
#if defined(_WIN32)
        // A rename onto a name another writer is renaming onto at that moment can be refused,
        // which the store reports as a failed write; one of the writers wins either way. A
        // writer whose every write failed (3), or that broke (2), is still an error.
        EXPECT_TRUE(code == 0 || code == 1) << code;
#else
        // POSIX rename replaces atomically, so no write fails.
        EXPECT_EQ(code, 0);
#endif
    }
    EXPECT_EQ(reader.get(address, out), StoreStatus::OK);
    EXPECT_TRUE(helper::isWrittenValue(out));
    EXPECT_TRUE(filesEndingWith(_root, ".tmp").empty());
}

#endif // HIPDNN_CACHE_STORE_HELPER_NAME
