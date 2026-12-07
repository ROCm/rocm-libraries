// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"
#include "cache/MemoryCacheStore.hpp"
#include "cache/UnifiedCache.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

/// @file TestCodeIdentity.cpp
/// @brief RFC 0026 §7.1: identities of the code behind cached values, computed from file
/// contents and remembered per file so large libraries are hashed once per node.
namespace hipdnn_backend::cache
{
namespace
{

namespace fs = std::filesystem;

class TestCodeIdentity : public ::testing::Test
{
protected:
    void SetUp() override
    {
        static std::atomic<int> s_counter{0};
        std::random_device device;
        _dir = fs::temp_directory_path()
               / ("hipdnn_test_codeidentity_" + std::to_string(device()) + "_"
                  + std::to_string(s_counter++));
        fs::create_directories(_dir);
    }

    void TearDown() override
    {
        std::error_code ignored;
        fs::remove_all(_dir, ignored);
    }

    /// A cache over one in-memory node store; caches made from one fixture share that store
    /// like processes on a node share L1.
    std::unique_ptr<UnifiedCache> makeCache()
    {
        CacheConfig config;
        config.root = "/test/root";
        Placement placement;
        placement.l1Root = config.root;
        return std::make_unique<UnifiedCache>(
            [config] { return config; },
            [placement](const CacheConfig&) { return placement; },
            [this](const Placement&) {
                // Each cache gets its own handle on the shared store.
                return std::unique_ptr<ICacheStore>(std::make_unique<ForwardingStore>(_l1));
            },
            [](const fs::path&, bool, bool) { return DirectoryState::DIRECTORY; });
    }

    fs::path writeFile(const std::string& name, const std::vector<uint8_t>& bytes) const
    {
        const auto path = _dir / name;
        fs::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        return path;
    }

    fs::path writeFile(const std::string& name, const std::string& text) const
    {
        return writeFile(name, std::vector<uint8_t>(text.begin(), text.end()));
    }

    /// Forwards to a store owned elsewhere.
    class ForwardingStore final : public ICacheStore
    {
    public:
        explicit ForwardingStore(std::shared_ptr<ICacheStore> inner)
            : _inner(std::move(inner))
        {
        }
        std::string describe() const override
        {
            return _inner->describe();
        }
        StoreCapabilities capabilities() const override
        {
            return _inner->capabilities();
        }
        StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override
        {
            return _inner->get(address, out);
        }
        StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override
        {
            return _inner->put(address, framed, mode);
        }
        StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override
        {
            return _inner->merge(address, resolve);
        }
        StoreStatus remove(const CacheAddress& address) override
        {
            return _inner->remove(address);
        }
        void touch(const CacheAddress& address) override
        {
            _inner->touch(address);
        }
        StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) override
        {
            return _inner->enumerate(nameSpace, out);
        }
        StoreStatus usage(StoreUsage& out) override
        {
            return _inner->usage(out);
        }
        StoreStatus prune(const PruneTarget& target, PruneResult& result) override
        {
            return _inner->prune(target, result);
        }
        StoreStatus clear() override
        {
            return _inner->clear();
        }

    private:
        std::shared_ptr<ICacheStore> _inner;
    };

    fs::path _dir;
    std::shared_ptr<ICacheStore> _l1 = std::make_shared<MemoryCacheStore>();
};

void putLittleEndian(std::vector<uint8_t>& out, size_t offset, uint64_t value, size_t count)
{
    for(size_t i = 0; i < count; ++i)
    {
        out[offset + i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

/// One ELF note: name, type and descriptor, each part padded to @p alignment.
std::vector<uint8_t> note(const std::string& name,
                          uint32_t type,
                          const std::vector<uint8_t>& description,
                          size_t alignment)
{
    const auto padded
        = [alignment](size_t size) { return (size + alignment - 1) / alignment * alignment; };
    const auto nameSize = name.size() + 1;
    std::vector<uint8_t> out(12 + padded(nameSize) + padded(description.size()), 0);
    putLittleEndian(out, 0, nameSize, 4);
    putLittleEndian(out, 4, description.size(), 4);
    putLittleEndian(out, 8, type, 4);
    std::copy(name.begin(), name.end(), out.begin() + 12);
    std::copy(description.begin(),
              description.end(),
              out.begin() + static_cast<std::ptrdiff_t>(12 + padded(nameSize)));
    return out;
}

struct NoteSegment
{
    std::vector<uint8_t> notes;
    uint64_t alignment = 4;
};

/// A little-endian ELF file holding only a header, program headers and note segments.
std::vector<uint8_t> elfWithNotes(bool is64, const std::vector<NoteSegment>& segments)
{
    const size_t headerSize = is64 ? 64 : 52;
    const size_t entrySize = is64 ? 56 : 32;
    size_t payloadOffset = headerSize + entrySize * segments.size();
    std::vector<uint8_t> out(payloadOffset, 0);
    out[0] = 0x7F;
    out[1] = 'E';
    out[2] = 'L';
    out[3] = 'F';
    out[4] = is64 ? 2 : 1;
    out[5] = 1;
    out[6] = 1;
    putLittleEndian(out, 16, 3, 2); // ET_DYN
    if(is64)
    {
        putLittleEndian(out, 32, headerSize, 8);
        putLittleEndian(out, 52, headerSize, 2);
        putLittleEndian(out, 54, entrySize, 2);
        putLittleEndian(out, 56, segments.size(), 2);
    }
    else
    {
        putLittleEndian(out, 28, headerSize, 4);
        putLittleEndian(out, 40, headerSize, 2);
        putLittleEndian(out, 42, entrySize, 2);
        putLittleEndian(out, 44, segments.size(), 2);
    }
    for(size_t i = 0; i < segments.size(); ++i)
    {
        const auto entry = headerSize + i * entrySize;
        const auto& segment = segments[i];
        putLittleEndian(out, entry, 4, 4); // PT_NOTE
        if(is64)
        {
            putLittleEndian(out, entry + 8, payloadOffset, 8);
            putLittleEndian(out, entry + 32, segment.notes.size(), 8);
            putLittleEndian(out, entry + 40, segment.notes.size(), 8);
            putLittleEndian(out, entry + 48, segment.alignment, 8);
        }
        else
        {
            putLittleEndian(out, entry + 4, payloadOffset, 4);
            putLittleEndian(out, entry + 16, segment.notes.size(), 4);
            putLittleEndian(out, entry + 20, segment.notes.size(), 4);
            putLittleEndian(out, entry + 28, segment.alignment, 4);
        }
        out.insert(out.end(), segment.notes.begin(), segment.notes.end());
        payloadOffset += segment.notes.size();
    }
    return out;
}

const std::vector<uint8_t> BUILD_ID = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45, 0x67};
constexpr uint32_t NT_GNU_BUILD_ID = 3;
constexpr uint32_t NT_GNU_PROPERTY_TYPE_0 = 5;

TEST_F(TestCodeIdentity, FileDigestIsTheSha256OfTheBytes)
{
    const auto file = writeFile("lib.so", "library bytes");
    const auto digest = fileDigest(*makeCache(), file);
    ASSERT_TRUE(digest.has_value());
    EXPECT_EQ(*digest, hipdnn_data_sdk::utilities::sha256("library bytes"));
}

TEST_F(TestCodeIdentity, AFileIsHashedOncePerNode)
{
    const auto file = writeFile("lib.so", "library bytes");
    const auto first = fileDigest(*makeCache(), file);

    // Another process on the node finds the digest in L1 instead of reading the file again.
    auto other = makeCache();
    const auto second = fileDigest(*other, file);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(second, first);
    EXPECT_EQ(other->counters("identity/files").hitsL1, 1U);
    EXPECT_EQ(other->counters("identity/files").produced, 0U);
}

TEST_F(TestCodeIdentity, ARewrittenFileGetsANewDigest)
{
    const auto file = writeFile("lib.so", "first version");
    ASSERT_TRUE(fileDigest(*makeCache(), file).has_value());

    // Same size, so only the modification time and contents tell the versions apart.
    writeFile("lib.so", "other version");
    fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(5));
    const auto digest = fileDigest(*makeCache(), file);
    ASSERT_TRUE(digest.has_value());
    EXPECT_EQ(*digest, hipdnn_data_sdk::utilities::sha256("other version"));
}

TEST_F(TestCodeIdentity, AMissingFileHasNoDigest)
{
    EXPECT_FALSE(fileDigest(*makeCache(), _dir / "missing.so").has_value());
}

TEST_F(TestCodeIdentity, ElfBuildIdIsReadFromAnyNoteSegment)
{
    for(const bool is64 : {true, false})
    {
        // An 8-byte aligned property note ahead of the build ID, as newer linkers emit.
        const std::vector<NoteSegment> segments
            = {{note("GNU", NT_GNU_PROPERTY_TYPE_0, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 8), 8},
               {note("GNU", NT_GNU_BUILD_ID, BUILD_ID, 4), 4}};
        const auto file = writeFile(is64 ? "elf64.so" : "elf32.so", elfWithNotes(is64, segments));
        EXPECT_EQ(elfBuildId(file), BUILD_ID) << (is64 ? "ELF64" : "ELF32");
    }
}

TEST_F(TestCodeIdentity, FilesWithoutABuildIdHaveNone)
{
    // Another vendor's note with the build-ID type, an ELF without notes, not an ELF file, a
    // big-endian ELF, and program headers past the end of the file.
    const auto otherVendor = writeFile(
        "other.so", elfWithNotes(true, {{note("XYZ", NT_GNU_BUILD_ID, BUILD_ID, 4), 4}}));
    const auto noNotes = writeFile("plain.so", elfWithNotes(true, {}));
    const auto text = writeFile("text.so", "not an ELF file at all");
    auto bigEndianBytes = elfWithNotes(true, {{note("GNU", NT_GNU_BUILD_ID, BUILD_ID, 4), 4}});
    bigEndianBytes[5] = 2;
    const auto bigEndian = writeFile("big.so", bigEndianBytes);
    auto truncatedBytes = elfWithNotes(true, {{note("GNU", NT_GNU_BUILD_ID, BUILD_ID, 4), 4}});
    truncatedBytes.resize(70);
    const auto truncated = writeFile("truncated.so", truncatedBytes);

    for(const auto& file : {otherVendor, noNotes, text, bigEndian, truncated, _dir / "missing.so"})
    {
        EXPECT_FALSE(elfBuildId(file).has_value()) << file;
    }
}

TEST_F(TestCodeIdentity, TheRevisionFallbackPrefersTheBuildIdOverTheBytes)
{
    auto cache = makeCache();
    const auto withId = writeFile(
        "plugin.so", elfWithNotes(true, {{note("GNU", NT_GNU_BUILD_ID, BUILD_ID, 4), 4}}));
    EXPECT_EQ(libraryRevisionFallback(*cache, withId), "build-id:deadbeef01234567");

    const auto withoutId = writeFile("plugin.dll", "a library without a build ID");
    EXPECT_EQ(libraryRevisionFallback(*cache, withoutId),
              "sha256:" + hipdnn_data_sdk::utilities::sha256Hex("a library without a build ID"));

    EXPECT_FALSE(libraryRevisionFallback(*cache, _dir / "missing.so").has_value());
}

TEST_F(TestCodeIdentity, TheCompilerFingerprintFollowsContentsNotTheInstallPrefix)
{
    auto cache = makeCache();
    const std::vector<fs::path> install = {writeFile("a/lib/libamd_comgr.so.3", "comgr"),
                                           writeFile("a/lib/libhiprtc.so.7", "hiprtc")};
    const std::vector<fs::path> elsewhere = {writeFile("b/lib/libamd_comgr.so.3", "comgr"),
                                             writeFile("b/lib/libhiprtc.so.7", "hiprtc")};
    const auto first = compilerFingerprintOf(*cache, install);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(compilerFingerprintOf(*cache, elsewhere), first)
        << "the same toolchain under another prefix must share entries";

    const std::vector<fs::path> patched = {writeFile("c/lib/libamd_comgr.so.3", "comgr, patched"),
                                           writeFile("c/lib/libhiprtc.so.7", "hiprtc")};
    const auto changed = compilerFingerprintOf(*cache, patched);
    ASSERT_TRUE(changed.has_value());
    EXPECT_NE(*changed, *first) << "a changed compiler must miss every code object";

    const std::vector<fs::path> incomplete = {install[0], _dir / "a/lib/missing.so"};
    EXPECT_FALSE(compilerFingerprintOf(*cache, incomplete).has_value())
        << "an unknown identity keeps code in process memory (§7.1)";
}

#if defined(__linux__)
TEST_F(TestCodeIdentity, CompilerFilesAreTheOnesBesideTheLoadedHipRuntime)
{
    const auto files = compilerFiles();
    ASSERT_TRUE(files.has_value()) << "comgr and hipRTC were not found beside libamdhip64";
    ASSERT_GE(files->size(), 3U);
    const auto nameOf = [&](size_t index) { return (*files)[index].filename().string(); };
    EXPECT_EQ(nameOf(0).rfind("libamd_comgr.so", 0), 0U) << nameOf(0);
    EXPECT_EQ(nameOf(1).rfind("libhiprtc.so", 0), 0U) << nameOf(1);
    EXPECT_EQ(nameOf(2).rfind("libhiprtc-builtins.so", 0), 0U) << nameOf(2);
    for(const auto& file : *files)
    {
        EXPECT_TRUE(fs::is_regular_file(file)) << file;
    }
    EXPECT_EQ((*files)[0].parent_path(), (*files)[1].parent_path());
}
#endif

} // namespace
} // namespace hipdnn_backend::cache
