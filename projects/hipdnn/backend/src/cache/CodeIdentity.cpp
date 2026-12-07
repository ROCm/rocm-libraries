// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"

#include "cache/UnifiedCache.hpp"

#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <mutex>
#include <system_error>

namespace hipdnn_backend::cache
{

namespace
{

using hipdnn_data_sdk::utilities::Sha256;
using hipdnn_data_sdk::utilities::cache::CacheKeyBuilder;

/// Digests of files, by path and stamp. Pinned: a digest of comgr costs about half a second.
NamespaceSpec fileDigestSpec()
{
    NamespaceSpec spec;
    spec.name = "identity/files";
    spec.pinned = true;
    return spec;
}

std::optional<Sha256Digest> hashFile(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    if(!in)
    {
        return std::nullopt;
    }
    Sha256 hasher;
    std::vector<char> buffer(size_t{1} << 20U);
    while(in)
    {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = in.gcount();
        if(count > 0)
        {
            hasher.update(reinterpret_cast<const uint8_t*>(buffer.data()),
                          static_cast<size_t>(count));
        }
    }
    if(in.bad())
    {
        return std::nullopt;
    }
    return hasher.finish();
}

std::string hexOf(const uint8_t* data, size_t size)
{
    constexpr std::string_view HEX_DIGITS = "0123456789abcdef";
    std::string text;
    text.reserve(size * 2);
    for(size_t i = 0; i < size; ++i)
    {
        text.push_back(HEX_DIGITS[static_cast<size_t>(data[i] >> 4U)]);
        text.push_back(HEX_DIGITS[static_cast<size_t>(data[i] & 0xFU)]);
    }
    return text;
}

uint64_t littleEndian(const uint8_t* bytes, size_t count)
{
    uint64_t value = 0;
    for(size_t i = count; i-- > 0;)
    {
        value = (value << 8U) | bytes[i];
    }
    return value;
}

uint64_t alignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) & ~(alignment - 1);
}

constexpr uint64_t PT_NOTE = 4;
constexpr uint64_t NT_GNU_BUILD_ID = 3;
/// Larger note segments are not plausible and are not read.
constexpr uint64_t MAX_NOTE_SEGMENT_BYTES = uint64_t{1} << 20U;
constexpr uint64_t MAX_PROGRAM_HEADERS = 4096;

/// Finds a GNU build-ID note in one note segment.
std::optional<std::vector<uint8_t>> buildIdInNotes(const std::vector<uint8_t>& notes,
                                                   uint64_t alignment)
{
    uint64_t position = 0;
    while(position + 12 <= notes.size())
    {
        const auto nameSize = littleEndian(&notes[position], 4);
        const auto descriptionSize = littleEndian(&notes[position + 4], 4);
        const auto type = littleEndian(&notes[position + 8], 4);
        const auto nameStart = position + 12;
        if(nameSize > notes.size() || descriptionSize > notes.size())
        {
            return std::nullopt;
        }
        const auto descriptionStart = nameStart + alignUp(nameSize, alignment);
        if(descriptionStart + descriptionSize > notes.size())
        {
            return std::nullopt;
        }
        if(type == NT_GNU_BUILD_ID && nameSize == 4 && descriptionSize > 0
           && std::memcmp(&notes[nameStart], "GNU", 4) == 0)
        {
            const auto first = notes.begin() + static_cast<std::ptrdiff_t>(descriptionStart);
            return std::vector<uint8_t>(first,
                                        first + static_cast<std::ptrdiff_t>(descriptionSize));
        }
        position = descriptionStart + alignUp(descriptionSize, alignment);
    }
    return std::nullopt;
}

} // namespace

std::optional<Sha256Digest> fileDigest(UnifiedCache& cache, const std::filesystem::path& file)
{
    try
    {
        std::error_code error;
        const auto absolute = std::filesystem::canonical(file, error);
        if(error)
        {
            return std::nullopt;
        }
        const auto stamp = stampOf(absolute);
        if(!stamp)
        {
            return std::nullopt;
        }
        const auto key = CacheKeyBuilder("hipdnn.file_digest.v1")
                             .addString(absolute.u8string())
                             .addUnsigned(stamp->device)
                             .addUnsigned(stamp->inode)
                             .addUnsigned(stamp->size)
                             .addUnsigned(static_cast<uint64_t>(stamp->modifiedNanoseconds))
                             .take();
        const auto value = cache.getOrCreate(
            fileDigestSpec(), key, [&]() -> std::optional<std::vector<uint8_t>> {
                const auto digest = hashFile(absolute);
                // A file rewritten while it was read must not be remembered under the
                // stamp it had before.
                const auto after = stampOf(absolute);
                if(!digest || !after || !(*after == *stamp))
                {
                    return std::nullopt;
                }
                return std::vector<uint8_t>(digest->begin(), digest->end());
            });
        if(!value || value->size() != sizeof(Sha256Digest))
        {
            return std::nullopt;
        }
        Sha256Digest digest{};
        std::copy(value->begin(), value->end(), digest.begin());
        return digest;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::optional<std::vector<uint8_t>> elfBuildId(const std::filesystem::path& file)
{
    try
    {
        std::ifstream in(file, std::ios::binary);
        if(!in)
        {
            return std::nullopt;
        }
        const auto readAt = [&in](uint64_t offset, size_t size, uint8_t* out) {
            in.clear();
            in.seekg(static_cast<std::streamoff>(offset));
            in.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(size));
            return in.gcount() == static_cast<std::streamsize>(size);
        };

        std::array<uint8_t, 64> header{};
        if(!readAt(0, 16, header.data()) || header[0] != 0x7F || header[1] != 'E'
           || header[2] != 'L' || header[3] != 'F')
        {
            return std::nullopt;
        }
        // ELFCLASS32 or ELFCLASS64, ELFDATA2LSB only.
        const bool is64 = header[4] == 2;
        if((header[4] != 1 && !is64) || header[5] != 1)
        {
            return std::nullopt;
        }
        if(!readAt(0, is64 ? 64 : 52, header.data()))
        {
            return std::nullopt;
        }
        const auto programHeaders
            = is64 ? littleEndian(&header[32], 8) : littleEndian(&header[28], 4);
        const auto entrySize = is64 ? littleEndian(&header[54], 2) : littleEndian(&header[42], 2);
        const auto entryCount = is64 ? littleEndian(&header[56], 2) : littleEndian(&header[44], 2);
        if(entrySize < (is64 ? 56U : 32U) || entryCount > MAX_PROGRAM_HEADERS)
        {
            return std::nullopt;
        }

        std::vector<uint8_t> entry(entrySize);
        for(uint64_t index = 0; index < entryCount; ++index)
        {
            if(!readAt(programHeaders + index * entrySize, entry.size(), entry.data()))
            {
                return std::nullopt;
            }
            if(littleEndian(entry.data(), 4) != PT_NOTE)
            {
                continue;
            }
            const auto offset = is64 ? littleEndian(&entry[8], 8) : littleEndian(&entry[4], 4);
            const auto size = is64 ? littleEndian(&entry[32], 8) : littleEndian(&entry[16], 4);
            const auto alignment = is64 ? littleEndian(&entry[48], 8) : littleEndian(&entry[28], 4);
            if(size == 0 || size > MAX_NOTE_SEGMENT_BYTES)
            {
                continue;
            }
            std::vector<uint8_t> notes(size);
            if(!readAt(offset, notes.size(), notes.data()))
            {
                continue;
            }
            // Notes are 4-byte aligned, or 8-byte in a segment aligned to 8.
            if(auto id = buildIdInNotes(notes, alignment == 8 ? 8 : 4))
            {
                return id;
            }
        }
        return std::nullopt;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::optional<std::string> libraryRevisionFallback(UnifiedCache& cache,
                                                   const std::filesystem::path& library)
{
    if(const auto id = elfBuildId(library))
    {
        return "build-id:" + hexOf(id->data(), id->size());
    }
    if(const auto digest = fileDigest(cache, library))
    {
        return "sha256:" + hexOf(digest->data(), digest->size());
    }
    return std::nullopt;
}

std::optional<Sha256Digest> compilerFingerprintOf(UnifiedCache& cache,
                                                  const std::vector<std::filesystem::path>& files)
{
    try
    {
        CacheKeyBuilder builder("hipdnn.compiler_fingerprint.v1");
        builder.addUnsigned(files.size());
        for(const auto& file : files)
        {
            const auto digest = fileDigest(cache, file);
            if(!digest)
            {
                return std::nullopt;
            }
            builder.addString(file.filename().u8string()).addDigest(*digest);
        }
        const auto& bytes = builder.bytes();
        return hipdnn_data_sdk::utilities::sha256(bytes.data(), bytes.size());
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::optional<Sha256Digest> compilerFingerprint()
{
    static std::once_flag s_once;
    static std::optional<Sha256Digest> s_fingerprint;
    std::call_once(s_once, [] {
        if(const auto files = compilerFiles())
        {
            s_fingerprint = compilerFingerprintOf(UnifiedCache::instance(), *files);
        }
    });
    return s_fingerprint;
}

} // namespace hipdnn_backend::cache
