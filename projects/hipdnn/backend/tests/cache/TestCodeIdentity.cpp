// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"
#include "cache/MemoryCacheStore.hpp"
#include "cache/UnifiedCache.hpp"

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <algorithm>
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

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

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
    const auto descOffset = padded(12 + nameSize);
    std::vector<uint8_t> out(padded(descOffset + description.size()), 0);
    putLittleEndian(out, 0, nameSize, 4);
    putLittleEndian(out, 4, description.size(), 4);
    putLittleEndian(out, 8, type, 4);
    std::copy(name.begin(), name.end(), out.begin() + 12);
    std::copy(description.begin(),
              description.end(),
              out.begin() + static_cast<std::ptrdiff_t>(descOffset));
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
constexpr uint32_t ELF_NT_GNU_BUILD_ID = 3;
constexpr uint32_t ELF_NT_GNU_PROPERTY_TYPE_0 = 5;

/// Minimal little-endian ELF32/ELF64 image holding a PT_LOAD + PT_DYNAMIC segment with
/// DT_NEEDED, DT_RUNPATH and DT_RPATH entries.
std::vector<uint8_t> elfWithDynamic(bool is64,
                                    const std::vector<std::string>& needed,
                                    const std::optional<std::string>& runpath = std::nullopt,
                                    const std::optional<std::string>& rpath = std::nullopt)
{
    const size_t headerSize = is64 ? 64U : 52U;
    const size_t entrySize = is64 ? 56U : 32U;
    const size_t dynEntrySize = is64 ? 16U : 8U;
    const size_t fieldSize = is64 ? 8U : 4U;

    std::vector<uint8_t> strtab(1, 0);
    const auto addString = [&strtab](const std::string& text) {
        const uint64_t offset = strtab.size();
        strtab.insert(strtab.end(), text.begin(), text.end());
        strtab.push_back(0);
        return offset;
    };

    std::vector<std::pair<uint64_t, uint64_t>> dynEntries;
    dynEntries.reserve(needed.size() + (rpath.has_value() ? 1U : 0U)
                       + (runpath.has_value() ? 1U : 0U));
    for(const auto& soname : needed)
    {
        dynEntries.emplace_back(1U, addString(soname)); // DT_NEEDED
    }
    if(rpath.has_value())
    {
        dynEntries.emplace_back(15U, addString(*rpath)); // DT_RPATH
    }
    if(runpath.has_value())
    {
        dynEntries.emplace_back(29U, addString(*runpath)); // DT_RUNPATH
    }

    const uint64_t strtabSize = strtab.size();
    while((strtab.size() % 8U) != 0U)
    {
        strtab.push_back(0);
    }

    constexpr uint64_t BASE_VADDR = 0x10000U;
    const size_t payloadOffset = headerSize + 2U * entrySize;
    const uint64_t strtabVaddr = BASE_VADDR;

    dynEntries.insert(dynEntries.begin(), {10U, strtabSize}); // DT_STRSZ
    dynEntries.insert(dynEntries.begin(), {5U, strtabVaddr}); // DT_STRTAB
    dynEntries.emplace_back(0U, 0U); // DT_NULL

    std::vector<uint8_t> dynBytes(dynEntries.size() * dynEntrySize, 0);
    for(size_t i = 0; i < dynEntries.size(); ++i)
    {
        putLittleEndian(dynBytes, i * dynEntrySize, dynEntries[i].first, fieldSize);
        putLittleEndian(dynBytes, i * dynEntrySize + fieldSize, dynEntries[i].second, fieldSize);
    }

    const size_t dynOffset = payloadOffset + strtab.size();
    const uint64_t dynVaddr = BASE_VADDR + strtab.size();
    const size_t totalLoadBytes = strtab.size() + dynBytes.size();

    std::vector<uint8_t> out(payloadOffset, 0);
    out[0] = 0x7F;
    out[1] = 'E';
    out[2] = 'L';
    out[3] = 'F';
    out[4] = is64 ? 2 : 1;
    out[5] = 1;
    out[6] = 1;
    putLittleEndian(out, 16, 3, 2); // ET_DYN

    const auto writePhdr
        = [&](size_t index, uint32_t pType, uint64_t offset, uint64_t vaddr, uint64_t filesz) {
              const size_t ph = headerSize + index * entrySize;
              putLittleEndian(out, ph, pType, 4);
              if(is64)
              {
                  putLittleEndian(out, ph + 8, offset, 8);
                  putLittleEndian(out, ph + 16, vaddr, 8);
                  putLittleEndian(out, ph + 32, filesz, 8);
                  putLittleEndian(out, ph + 40, filesz, 8);
                  putLittleEndian(out, ph + 48, 8, 8);
              }
              else
              {
                  putLittleEndian(out, ph + 4, offset, 4);
                  putLittleEndian(out, ph + 8, vaddr, 4);
                  putLittleEndian(out, ph + 16, filesz, 4);
                  putLittleEndian(out, ph + 20, filesz, 4);
                  putLittleEndian(out, ph + 28, 4, 4);
              }
          };

    if(is64)
    {
        putLittleEndian(out, 32, headerSize, 8);
        putLittleEndian(out, 52, headerSize, 2);
        putLittleEndian(out, 54, entrySize, 2);
        putLittleEndian(out, 56, 2, 2);
    }
    else
    {
        putLittleEndian(out, 28, headerSize, 4);
        putLittleEndian(out, 40, headerSize, 2);
        putLittleEndian(out, 42, entrySize, 2);
        putLittleEndian(out, 44, 2, 2);
    }

    writePhdr(0, 1U, payloadOffset, BASE_VADDR, totalLoadBytes); // PT_LOAD
    writePhdr(1, 2U, dynOffset, dynVaddr, dynBytes.size()); // PT_DYNAMIC

    out.insert(out.end(), strtab.begin(), strtab.end());
    out.insert(out.end(), dynBytes.begin(), dynBytes.end());
    return out;
}

/// Minimal PE32 / PE32+ image carrying one `.rdata` section with an RSDS CodeView record.
std::vector<uint8_t> peWithCodeView(bool isPe64, const std::array<uint8_t, 16>& guid, uint32_t age)
{
    constexpr size_t PE_OFFSET = 0x80;
    const size_t optionalSize = isPe64 ? 240U : 224U;
    const size_t sectionTableOffset = PE_OFFSET + 24U + optionalSize;
    const size_t sectionRawOffset = 0x200U;
    constexpr uint32_t SECTION_RVA = 0x1000U;
    constexpr uint32_t DEBUG_DIR_SIZE = 28U;
    constexpr uint32_t RSDS_SIZE = 28U; // "RSDS" + GUID(16) + Age(4) + "a.pdb\0"
    const uint32_t sectionRawSize = DEBUG_DIR_SIZE + RSDS_SIZE;

    std::vector<uint8_t> out(sectionRawOffset + sectionRawSize, 0);
    out[0] = 'M';
    out[1] = 'Z';
    putLittleEndian(out, 0x3C, PE_OFFSET, 4);
    out[PE_OFFSET + 0] = 'P';
    out[PE_OFFSET + 1] = 'E';
    putLittleEndian(out, PE_OFFSET + 6, 1, 2); // NumberOfSections
    putLittleEndian(out, PE_OFFSET + 20, optionalSize, 2);

    const size_t opt = PE_OFFSET + 24U;
    putLittleEndian(out, opt, isPe64 ? 0x20BU : 0x10BU, 2);
    putLittleEndian(out, opt + (isPe64 ? 108U : 92U), 16U, 4); // NumberOfRvaAndSizes
    const size_t debugDataDir = opt + (isPe64 ? 112U : 96U) + size_t{6} * 8U;
    putLittleEndian(out, debugDataDir, SECTION_RVA, 4);
    putLittleEndian(out, debugDataDir + 4U, DEBUG_DIR_SIZE, 4);

    putLittleEndian(out, sectionTableOffset + 8U, sectionRawSize, 4); // VirtualSize
    putLittleEndian(out, sectionTableOffset + 12U, SECTION_RVA, 4); // VirtualAddress
    putLittleEndian(out, sectionTableOffset + 16U, sectionRawSize, 4); // SizeOfRawData
    putLittleEndian(out, sectionTableOffset + 20U, sectionRawOffset, 4); // PointerToRawData

    const size_t dbg = sectionRawOffset;
    putLittleEndian(out, dbg + 12U, 2U, 4); // IMAGE_DEBUG_TYPE_CODEVIEW
    putLittleEndian(out, dbg + 16U, RSDS_SIZE, 4);
    putLittleEndian(out, dbg + 20U, SECTION_RVA + DEBUG_DIR_SIZE, 4);
    putLittleEndian(out, dbg + 24U, sectionRawOffset + DEBUG_DIR_SIZE, 4);

    const size_t cv = sectionRawOffset + DEBUG_DIR_SIZE;
    out[cv + 0] = 'R';
    out[cv + 1] = 'S';
    out[cv + 2] = 'D';
    out[cv + 3] = 'S';
    std::copy(guid.begin(), guid.end(), out.begin() + static_cast<std::ptrdiff_t>(cv + 4U));
    putLittleEndian(out, cv + 20U, age, 4);
    out[cv + 24U] = 'a';
    return out;
}
TEST_F(TestCodeIdentity, FileDigestSpecIsRotatingAndLocalOnly)
{
    const auto spec = fileDigestSpec();
    EXPECT_EQ(spec.name, "identity/files");
    EXPECT_FALSE(spec.pinned);
    EXPECT_TRUE(spec.localOnly);
}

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
            = {{note("GNU", ELF_NT_GNU_PROPERTY_TYPE_0, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 8),
                8},
               {note("GNU", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}};
        const auto file = writeFile(is64 ? "elf64.so" : "elf32.so", elfWithNotes(is64, segments));
        EXPECT_EQ(elfBuildId(file), BUILD_ID) << (is64 ? "ELF64" : "ELF32");
    }
}

TEST_F(TestCodeIdentity, FilesWithoutABuildIdHaveNone)
{
    // Another vendor's note with the build-ID type, an ELF without notes, not an ELF file, a
    // big-endian ELF, and program headers past the end of the file.
    const auto otherVendor = writeFile(
        "other.so", elfWithNotes(true, {{note("XYZ", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}}));
    const auto noNotes = writeFile("plain.so", elfWithNotes(true, {}));
    const auto text = writeFile("text.so", "not an ELF file at all");
    auto bigEndianBytes = elfWithNotes(true, {{note("GNU", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}});
    bigEndianBytes[5] = 2;
    const auto bigEndian = writeFile("big.so", bigEndianBytes);
    auto truncatedBytes = elfWithNotes(true, {{note("GNU", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}});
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
        "plugin.so", elfWithNotes(true, {{note("GNU", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}}));
    EXPECT_EQ(libraryRevisionFallback(*cache, withId), "build-id:deadbeef01234567");

    const auto withoutId = writeFile("plugin.dll", "a library without a build ID");
    EXPECT_EQ(libraryRevisionFallback(*cache, withoutId),
              "sha256:" + hipdnn_data_sdk::utilities::sha256Hex("a library without a build ID"));

    EXPECT_FALSE(libraryRevisionFallback(*cache, _dir / "missing.so").has_value());
}

TEST_F(TestCodeIdentity, StampedRevisionFallbackRejectsModifiedReplacedOrRemovedLibrary)
{
    auto cache = makeCache();
    const auto elfBytes = elfWithNotes(true, {{note("GNU", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}});
    const auto library = writeFile("stamped_plugin.so", elfBytes);
    const auto initialStamp = stampOf(library);
    ASSERT_TRUE(initialStamp.has_value());
    EXPECT_EQ(libraryRevisionFallback(*cache, library, *initialStamp), "build-id:deadbeef01234567");

    // Rewriting the file on disk changes its FileStamp (size / mtime), invalidating initialStamp.
    writeFile("stamped_plugin.so", "replaced_plugin_bytes_with_different_length");
    EXPECT_FALSE(libraryRevisionFallback(*cache, library, *initialStamp).has_value());

    const auto secondStamp = stampOf(library);
    ASSERT_TRUE(secondStamp.has_value());
    EXPECT_NE(*secondStamp, *initialStamp);
    EXPECT_TRUE(libraryRevisionFallback(*cache, library, *secondStamp).has_value());

    // Removing the file after stampOf also fails closed.
    fs::remove(library);
    EXPECT_FALSE(libraryRevisionFallback(*cache, library, *secondStamp).has_value());
}

TEST_F(TestCodeIdentity, ElfDynamicInfoReadsNeededAndPrefersRunpathOverRpath)
{
    for(const bool is64 : {true, false})
    {
        const auto withBoth = writeFile(is64 ? "dyn64.so" : "dyn32.so",
                                        elfWithDynamic(is64,
                                                       {"libLLVM-20.so", "libclang-cpp.so.20"},
                                                       "$ORIGIN/../llvm/lib:/opt/rocm/llvm/lib",
                                                       "/legacy/rpath"));
        const auto info = elfDynamicInfo(withBoth);
        ASSERT_TRUE(info.has_value()) << (is64 ? "ELF64" : "ELF32");
        const std::vector<std::string> expectedNeeded = {"libLLVM-20.so", "libclang-cpp.so.20"};
        const std::vector<std::string> expectedRunpaths
            = {"$ORIGIN/../llvm/lib", "/opt/rocm/llvm/lib"};
        EXPECT_EQ(info->needed, expectedNeeded);
        EXPECT_EQ(info->runpaths, expectedRunpaths);

        const auto rpathOnly
            = writeFile(is64 ? "rpath64.so" : "rpath32.so",
                        elfWithDynamic(is64, {"libLLVM-20.so"}, std::nullopt, "$ORIGIN/rpath"));
        const auto rpathInfo = elfDynamicInfo(rpathOnly);
        ASSERT_TRUE(rpathInfo.has_value());
        EXPECT_EQ(rpathInfo->runpaths, std::vector<std::string>{"$ORIGIN/rpath"});
    }

    const auto noDynamic = writeFile("static.so", elfWithNotes(true, {}));
    const auto emptyInfo = elfDynamicInfo(noDynamic);
    ASSERT_TRUE(emptyInfo.has_value());
    EXPECT_TRUE(emptyInfo->needed.empty());
    EXPECT_TRUE(emptyInfo->runpaths.empty());

    const auto notElf = writeFile("plain.txt", "not an elf");
    EXPECT_FALSE(elfDynamicInfo(notElf).has_value());
}

TEST_F(TestCodeIdentity, PeCodeViewIdSurvivesAuthenticodeAppendedBytes)
{
    const std::array<uint8_t, 16> guid = {0x01,
                                          0x23,
                                          0x45,
                                          0x67,
                                          0x89,
                                          0xAB,
                                          0xCD,
                                          0xEF,
                                          0x10,
                                          0x20,
                                          0x30,
                                          0x40,
                                          0x50,
                                          0x60,
                                          0x70,
                                          0x80};
    for(const bool isPe64 : {true, false})
    {
        auto pe = peWithCodeView(isPe64, guid, 1U);
        const auto unsignedDll = writeFile(isPe64 ? "u64.dll" : "u32.dll", pe);
        const auto id = peCodeViewId(unsignedDll);
        ASSERT_TRUE(id.has_value());
        EXPECT_EQ(id->size(), 20U);

        // Appending signature bytes changes file SHA-256 without changing the CodeView record.
        pe.insert(pe.end(), {0xDE, 0xAD, 0xBE, 0xEF});
        const auto signedDll = writeFile(isPe64 ? "s64.dll" : "s32.dll", pe);
        auto cache = makeCache();
        EXPECT_EQ(libraryRevisionFallback(*cache, unsignedDll),
                  libraryRevisionFallback(*cache, signedDll));
        EXPECT_EQ(libraryRevisionFallback(*cache, signedDll)->rfind("pe-cv:", 0), 0U);
    }
}

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

/// Compiler inputs for two libraries at @p comgr and @p hiprtc, with no bitcode.
CompilerInputs libraries(const fs::path& comgr, const fs::path& hiprtc)
{
    CompilerInputs inputs;
    inputs.libraries = {{"amd_comgr", comgr}, {"hiprtc", hiprtc}};
    return inputs;
}

TEST_F(TestCodeIdentity, TheCompilerFingerprintFollowsContentsNotTheInstallPrefix)
{
    auto cache = makeCache();
    const auto install = libraries(writeFile("a/lib/libamd_comgr.so.3", "comgr"),
                                   writeFile("a/lib/libhiprtc.so.7", "hiprtc"));
    const auto elsewhere = libraries(writeFile("b/lib/libamd_comgr.so.3", "comgr"),
                                     writeFile("b/lib/libhiprtc.so.7", "hiprtc"));
    const auto first = compilerFingerprintOf(*cache, install, {});
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(compilerFingerprintOf(*cache, elsewhere, {}), first)
        << "the same toolchain under another prefix must share entries";

    const auto patched = libraries(writeFile("c/lib/libamd_comgr.so.3", "comgr, patched"),
                                   writeFile("c/lib/libhiprtc.so.7", "hiprtc"));
    const auto changed = compilerFingerprintOf(*cache, patched, {});
    ASSERT_TRUE(changed.has_value());
    EXPECT_NE(*changed, *first) << "a changed compiler must miss every code object";

    const auto incomplete = libraries(install.libraries[0].path, _dir / "a/lib/missing.so");
    EXPECT_FALSE(compilerFingerprintOf(*cache, incomplete, {}).has_value())
        << "an unknown identity keeps code in process memory (§7.1)";
}

TEST_F(TestCodeIdentity, VersionedAndBareLibraryNamesGiveTheSameFingerprint)
{
    auto cache = makeCache();
    const auto versioned = libraries(writeFile("a/libamd_comgr.so.3.0.70100", "comgr"),
                                     writeFile("a/libhiprtc.so.7.1.70100", "hiprtc"));
    const auto bare = libraries(writeFile("b/libamd_comgr.so.3", "comgr"),
                                writeFile("b/libhiprtc.so.7", "hiprtc"));
    const auto first = compilerFingerprintOf(*cache, versioned, {});
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(compilerFingerprintOf(*cache, bare, {}), first);
}

TEST_F(TestCodeIdentity, ALibraryWithABuildIdIsIdentifiedByItNotItsBytes)
{
    auto cache = makeCache();
    const auto hiprtc = writeFile("hiprtc/libhiprtc.so.7", "hiprtc without a build ID");
    auto comgrBytes = elfWithNotes(true, {{note("GNU", ELF_NT_GNU_BUILD_ID, BUILD_ID, 4), 4}});
    const auto first = compilerFingerprintOf(
        *cache, libraries(writeFile("a/libamd_comgr.so.3", comgrBytes), hiprtc), {});
    ASSERT_TRUE(first.has_value());

    // Different bytes, same build ID: the same compiler.
    comgrBytes.push_back(0x42);
    EXPECT_EQ(compilerFingerprintOf(
                  *cache, libraries(writeFile("b/libamd_comgr.so.3", comgrBytes), hiprtc), {}),
              first);

    // A library without a build ID falls back to its bytes.
    const auto comgr = writeFile("c/libamd_comgr.so.3", comgrBytes);
    const auto otherHiprtc = writeFile("hiprtc2/libhiprtc.so.7", "hiprtc, patched");
    EXPECT_NE(compilerFingerprintOf(*cache, libraries(comgr, otherHiprtc), {}), first);
}

TEST_F(TestCodeIdentity, TheBitcodeSourceAndFilesAreInTheFingerprint)
{
    auto cache = makeCache();
    auto inputs = libraries(writeFile("lib/libamd_comgr.so.3", "comgr"),
                            writeFile("lib/libhiprtc.so.7", "hiprtc"));
    const auto none = compilerFingerprintOf(*cache, inputs, {});

    inputs.bitcode.source = "llvm/amdgcn/bitcode";
    inputs.bitcode.files = {writeFile("lib/llvm/amdgcn/bitcode/ocml.bc", "ocml")};
    const auto withBitcode = compilerFingerprintOf(*cache, inputs, {});
    ASSERT_TRUE(none.has_value());
    ASSERT_TRUE(withBitcode.has_value());
    EXPECT_NE(*withBitcode, *none);

    inputs.bitcode.source = "HIP_DEVICE_LIB_PATH";
    EXPECT_NE(compilerFingerprintOf(*cache, inputs, {}), withBitcode)
        << "the directory the bitcode came from is recorded";
}

#if !defined(_WIN32)
TEST_F(TestCodeIdentity, BitcodeIsFoundInTheWheelLayoutFirst)
{
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH", "");
    const auto libraryDirectory = _dir / "lib";
    writeFile("lib/llvm/amdgcn/bitcode/ocml.bc", "wheel ocml");
    writeFile("lib/llvm/amdgcn/bitcode/ockl.bc", "wheel ockl");
    writeFile("lib/llvm/amdgcn/bitcode/readme.txt", "not bitcode");
    writeFile("amdgcn/bitcode/ocml.bc", "classic ocml");

    const auto bitcode = findDeviceBitcode(libraryDirectory);
    ASSERT_TRUE(bitcode.has_value());
    EXPECT_EQ(bitcode->source, "llvm/amdgcn/bitcode");
    const std::vector<fs::path> expected = {libraryDirectory / "llvm/amdgcn/bitcode/ockl.bc",
                                            libraryDirectory / "llvm/amdgcn/bitcode/ocml.bc"};
    EXPECT_EQ(bitcode->files, expected);
}

TEST_F(TestCodeIdentity, BitcodeFallsBackToTheClassicLayout)
{
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH", "");
    fs::create_directories(_dir / "lib");
    const auto classic = writeFile("amdgcn/bitcode/ocml.bc", "classic ocml");

    const auto bitcode = findDeviceBitcode(_dir / "lib");
    ASSERT_TRUE(bitcode.has_value());
    EXPECT_EQ(bitcode->source, "amdgcn/bitcode");
    EXPECT_EQ(bitcode->files, std::vector<fs::path>{classic});
}
#endif

TEST_F(TestCodeIdentity, HipDeviceLibPathWinsOverTheInstalledBitcode)
{
    const auto custom = writeFile("custom/ocml.bc", "custom ocml");
    writeFile("lib/llvm/amdgcn/bitcode/ocml.bc", "wheel ocml");
    writeFile("amdgcn/bitcode/ocml.bc", "classic ocml");
    const ScopedEnvironmentVariableSetter customPath("HIP_DEVICE_LIB_PATH",
                                                     (_dir / "custom").string());

    const auto bitcode = findDeviceBitcode(_dir / "lib");
    ASSERT_TRUE(bitcode.has_value());
    EXPECT_EQ(bitcode->source, "HIP_DEVICE_LIB_PATH");
    EXPECT_EQ(bitcode->files, std::vector<fs::path>{custom});
}

TEST_F(TestCodeIdentity, InvalidHipDeviceLibPathFailsClosedWithoutFallingBack)
{
    writeFile("lib/llvm/amdgcn/bitcode/ocml.bc", "wheel ocml");
    const ScopedEnvironmentVariableSetter badPath("HIP_DEVICE_LIB_PATH",
                                                  (_dir / "does_not_exist").string());
    EXPECT_FALSE(findDeviceBitcode(_dir / "lib").has_value());
}

#if defined(__linux__)
TEST_F(TestCodeIdentity, UnreadableBitcodeDirectoryFailsClosed)
{
    if(::geteuid() == 0)
    {
        GTEST_SKIP() << "root reads mode-0000 directories";
    }
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH", "");
    writeFile("lib/llvm/amdgcn/bitcode/ocml.bc", "wheel ocml");
    const auto bitcodeDir = _dir / "lib/llvm/amdgcn/bitcode";
    fs::permissions(bitcodeDir, fs::perms::none);
    const auto result = findDeviceBitcode(_dir / "lib");
    fs::permissions(bitcodeDir, fs::perms::owner_all);
    EXPECT_FALSE(result.has_value());
}
#endif

TEST_F(TestCodeIdentity, MissingBitcodeIsRecordedAsNone)
{
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH", "");
    fs::create_directories(_dir / "lib");
    const auto bitcode = findDeviceBitcode(_dir / "lib");
    ASSERT_TRUE(bitcode.has_value());
    EXPECT_EQ(bitcode->source, "none");
    EXPECT_TRUE(bitcode->files.empty());
}

TEST_F(TestCodeIdentity, CodegenEnvironmentChangesTheFingerprintButLoggingDoesNot)
{
    auto cache = makeCache();
    const auto inputs = libraries(writeFile("lib/libamd_comgr.so.3", "comgr"),
                                  writeFile("lib/libhiprtc.so.7", "hiprtc"));
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH");
    const ScopedEnvironmentVariableSetter noLlvm("LLVM_PATH");
    const ScopedEnvironmentVariableSetter noConfig("CLANG_CONFIG_PATH");
    const ScopedEnvironmentVariableSetter noTemps("AMD_COMGR_SAVE_LLVM_TEMPS");
    const ScopedEnvironmentVariableSetter noDriver("AMD_COMGR_DRIVER_OPTIONS_APPEND");
    const ScopedEnvironmentVariableSetter noCompile("HIPRTC_COMPILE_OPTIONS_APPEND");
    const ScopedEnvironmentVariableSetter noLink("HIPRTC_LINK_OPTIONS_APPEND");
    const ScopedEnvironmentVariableSetter wgp("GPU_ENABLE_WGP_MODE", "");
    const ScopedEnvironmentVariableSetter logLevel("AMD_COMGR_LOG_LEVEL", "");
    const auto baseline = compilerFingerprintOf(*cache, inputs, compilerEnvironment().entries);
    ASSERT_TRUE(baseline.has_value());

    const ScopedEnvironmentVariableSetter logging("AMD_COMGR_LOG_LEVEL", "3");
    const ScopedEnvironmentVariableSetter saveTemps("AMD_COMGR_SAVE_TEMPS", "1");
    EXPECT_EQ(compilerFingerprintOf(*cache, inputs, compilerEnvironment().entries), baseline);

    const ScopedEnvironmentVariableSetter cuMode("GPU_ENABLE_WGP_MODE", "0");
    const auto environment = compilerEnvironment().entries;
    EXPECT_NE(std::find(environment.begin(), environment.end(), "GPU_ENABLE_WGP_MODE=0"),
              environment.end());
    EXPECT_NE(compilerFingerprintOf(*cache, inputs, environment), baseline);

    const ScopedEnvironmentVariableSetter noDefaultCfg("CLANG_NO_DEFAULT_CONFIG", "1");
    const auto cfgEnv = compilerEnvironment().entries;
    EXPECT_NE(std::find(cfgEnv.begin(), cfgEnv.end(), "CLANG_NO_DEFAULT_CONFIG=1"), cfgEnv.end());
    EXPECT_NE(compilerFingerprintOf(*cache, inputs, cfgEnv),
              compilerFingerprintOf(*cache, inputs, environment));
}

#if defined(__linux__)
TEST_F(TestCodeIdentity, AtomicUpgradeNeverAttributesMappedCompilerToReplacement)
{
    const auto path = writeFile("libhiprtc.so.7", "mapped compiler");
    const int fd = ::open(path.c_str(), O_RDONLY);
    ASSERT_GE(fd, 0);
    void* mapping = ::mmap(nullptr, 1, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    ASSERT_NE(mapping, MAP_FAILED);
    const auto unmap = [](void* address) { ::munmap(address, 1); };
    const std::unique_ptr<void, decltype(unmap)> guard(mapping, unmap);
    const auto address = reinterpret_cast<uintptr_t>(mapping);
    const auto stamp = mappedLibraryStamp(path, address);
    ASSERT_TRUE(stamp.has_value());
    auto cache = makeCache();
    auto inputs = libraries(writeFile("libamd_comgr.so.3", "comgr"), path);
    inputs.libraries.back().mappedStamp = stamp;
    ASSERT_TRUE(compilerFingerprintOf(*cache, inputs, {}).has_value());

    fs::rename(writeFile("replacement", "other compiler!"), path);
    EXPECT_FALSE(mappedLibraryStamp(path, address).has_value());
    EXPECT_FALSE(compilerFingerprintOf(*cache, inputs, {}).has_value());
}

TEST_F(TestCodeIdentity, ProcessFingerprintResamplesOptionsAfterSuccess)
{
    ScopedEnvironmentVariableSetter options("HIPRTC_COMPILE_OPTIONS_APPEND");
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH");
    const ScopedEnvironmentVariableSetter noLlvm("LLVM_PATH");
    const ScopedEnvironmentVariableSetter noConfig("CLANG_CONFIG_PATH");
    const ScopedEnvironmentVariableSetter noTemps("AMD_COMGR_SAVE_LLVM_TEMPS");
    const ScopedEnvironmentVariableSetter noDriver("AMD_COMGR_DRIVER_OPTIONS_APPEND");
    const ScopedEnvironmentVariableSetter noLink("HIPRTC_LINK_OPTIONS_APPEND");
    const auto baseline = compilerFingerprint();
    ASSERT_TRUE(baseline.has_value());
    options.setValue("-ffast-math");
    const auto fast = compilerFingerprint();
    ASSERT_TRUE(fast.has_value());
    EXPECT_NE(fast, baseline);
    options.setValue("--config=mutable.cfg");
    EXPECT_FALSE(compilerFingerprint().has_value());
    options.setValue("");
    EXPECT_EQ(compilerFingerprint(), baseline);
}

TEST_F(TestCodeIdentity, CompilerFilesAreTheOnesBesideTheLoadedHipRuntime)
{
    const auto inputs = compilerFiles();
    ASSERT_TRUE(inputs.has_value()) << "comgr and hipRTC were not found beside libamdhip64";
    const auto& found = inputs->libraries;
    ASSERT_GE(found.size(), 3U);
    EXPECT_EQ(found[0].logicalName, "amd_comgr");
    EXPECT_EQ(found[1].logicalName, "hiprtc");
    EXPECT_EQ(found[2].logicalName, "hiprtc-builtins");
    const auto nameOf = [&](size_t index) { return found[index].path.filename().string(); };
    EXPECT_EQ(nameOf(0).rfind("libamd_comgr.so", 0), 0U) << nameOf(0);
    EXPECT_EQ(nameOf(1).rfind("libhiprtc.so", 0), 0U) << nameOf(1);
    EXPECT_EQ(nameOf(2).rfind("libhiprtc-builtins.so", 0), 0U) << nameOf(2);
    for(const auto& library : found)
    {
        EXPECT_TRUE(fs::is_regular_file(library.path)) << library.path;
    }
    for(const auto& file : inputs->bitcode.files)
    {
        EXPECT_TRUE(fs::is_regular_file(file)) << file;
    }
    EXPECT_EQ(found[0].path.parent_path(), found[1].path.parent_path());
}

TEST_F(TestCodeIdentity, CompilerFilesResolvesDynamicLlvmAndSplitToolchainDirectories)
{
    const ScopedEnvironmentVariableSetter noOverride("HIP_DEVICE_LIB_PATH", "");
    const ScopedEnvironmentVariableSetter noLdPath("LD_LIBRARY_PATH", "");

    const auto hipPath = writeFile("hip/lib/libamdhip64.so.7", elfWithDynamic(true, {}));
    const auto hiprtcPath
        = writeFile("hiprtc/lib/libhiprtc.so.7",
                    elfWithDynamic(true, {"libclang-cpp.so.20"}, "$ORIGIN/../../comgr/llvm/lib"));
    const auto builtinsPath
        = writeFile("hiprtc/lib/libhiprtc-builtins.so.7", elfWithDynamic(true, {}));
    const auto comgrPath = writeFile(
        "comgr/lib/libamd_comgr.so.3",
        elfWithDynamic(true, {"libLLVM-20.so", "libclang-cpp.so.20"}, "$ORIGIN/../llvm/lib"));
    const auto llvmPath = writeFile("comgr/llvm/lib/libLLVM-20.so", elfWithDynamic(true, {}));
    const auto clangCppPath
        = writeFile("comgr/llvm/lib/libclang-cpp.so.20", elfWithDynamic(true, {}));
    const auto unrelatedLlvm = writeFile("unrelated/libLLVM-18.so", elfWithDynamic(true, {}));
    const auto bitcodePath = writeFile("comgr/amdgcn/bitcode/ocml.bc", "synthetic ocml");

    const auto inputs = compilerFiles({hipPath, hiprtcPath, comgrPath, unrelatedLlvm});
    ASSERT_TRUE(inputs.has_value());
    ASSERT_EQ(inputs->libraries.size(), 5U);
    EXPECT_EQ(inputs->libraries[0].logicalName, "amd_comgr");
    EXPECT_EQ(inputs->libraries[0].path, fs::canonical(comgrPath));
    EXPECT_EQ(inputs->libraries[1].logicalName, "hiprtc");
    EXPECT_EQ(inputs->libraries[1].path, fs::canonical(hiprtcPath));
    EXPECT_EQ(inputs->libraries[2].logicalName, "hiprtc-builtins");
    EXPECT_EQ(inputs->libraries[2].path, fs::canonical(builtinsPath));
    EXPECT_EQ(inputs->libraries[3].logicalName, "clang-cpp");
    EXPECT_EQ(inputs->libraries[3].path, fs::canonical(clangCppPath));
    EXPECT_EQ(inputs->libraries[4].logicalName, "llvm");
    EXPECT_EQ(inputs->libraries[4].path, fs::canonical(llvmPath));
    EXPECT_EQ(inputs->bitcode.source, "amdgcn/bitcode");
    EXPECT_EQ(
        inputs->bitcode.files,
        std::vector<fs::path>{comgrPath.parent_path().parent_path() / "amdgcn/bitcode/ocml.bc"});
    (void)bitcodePath;

    // An unresolvable DT_NEEDED LLVM DSO fails closed instead of omitting it.
    const auto brokenComgr = writeFile(
        "broken_comgr/lib/libamd_comgr.so.3",
        elfWithDynamic(true, {"libLLVM-99999-missing-hipdnn-test.so"}, "$ORIGIN/../llvm/lib"));
    EXPECT_FALSE(compilerFiles({hipPath, hiprtcPath, brokenComgr}).has_value());
}
#endif

TEST_F(TestCodeIdentity, EightByteAlignedMultiNoteSegmentParsesBuildIdAfterPropertyNote)
{
    const std::vector<uint8_t> propDesc(16, 0x11);
    const std::vector<uint8_t> expectedId{0xde, 0xad, 0xbe, 0xef, 0x01, 0x23, 0x45,
                                          0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc,
                                          0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
    auto combined = note("GNU", 5U, propDesc, 8);
    const auto idNote = note("GNU", 3U, expectedId, 8);
    combined.insert(combined.end(), idNote.begin(), idNote.end());

    const auto path = writeFile("eight_align_notes.so", elfWithNotes(true, {{combined, 8}}));
    EXPECT_EQ(elfBuildId(path), expectedId);

#if defined(__linux__)
    const auto inputs = compilerFiles();
    if(inputs && !inputs->libraries.empty())
    {
        const auto dyn = elfDynamicInfo(inputs->libraries.front().path);
        ASSERT_TRUE(dyn.has_value());
        EXPECT_FALSE(dyn->needed.empty());
    }
#endif
}

} // namespace
} // namespace hipdnn_backend::cache
