// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"

#include "cache/UnifiedCache.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheKeyBuilder.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <mutex>
#include <system_error>

namespace hipdnn_backend::cache
{

NamespaceSpec fileDigestSpec()
{
    NamespaceSpec spec;
    spec.name = "identity/files";
    spec.pinned = false;
    spec.localOnly = true;
    return spec;
}

namespace
{

using hipdnn_data_sdk::utilities::Sha256;
using hipdnn_data_sdk::utilities::cache::CacheKeyBuilder;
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

// Not PT_NOTE and NT_GNU_BUILD_ID: <elf.h>, which <sys/auxv.h> pulls in, defines those as macros.
constexpr uint64_t ELF_PT_LOAD = 1;
constexpr uint64_t ELF_PT_DYNAMIC = 2;
constexpr uint64_t ELF_PT_NOTE = 4;
constexpr uint64_t ELF_NT_GNU_BUILD_ID = 3;
constexpr uint64_t ELF_DT_NULL = 0;
constexpr uint64_t ELF_DT_NEEDED = 1;
constexpr uint64_t ELF_DT_STRTAB = 5;
constexpr uint64_t ELF_DT_STRSZ = 10;
constexpr uint64_t ELF_DT_RPATH = 15;
constexpr uint64_t ELF_DT_RUNPATH = 29;
/// Larger note or dynamic string segments are not plausible and are not read.
constexpr uint64_t MAX_NOTE_SEGMENT_BYTES = uint64_t{1} << 20U;
constexpr uint64_t MAX_DYNAMIC_SEGMENT_BYTES = uint64_t{4} << 20U;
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
        if(nameSize > notes.size() - 12 || descriptionSize > notes.size())
        {
            return std::nullopt;
        }
        const auto descriptionStart = position + alignUp(12 + nameSize, alignment);
        if(descriptionStart > notes.size() || descriptionSize > notes.size() - descriptionStart)
        {
            return std::nullopt;
        }
        if(type == ELF_NT_GNU_BUILD_ID && nameSize == 4 && descriptionSize > 0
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
                             .addUnsigned(stamp->modifiedNanoseconds)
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
            if(littleEndian(entry.data(), 4) != ELF_PT_NOTE)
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

std::optional<ElfDynamicInfo> elfDynamicInfo(const std::filesystem::path& file)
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

        struct LoadSegment
        {
            uint64_t offset = 0;
            uint64_t vaddr = 0;
            uint64_t filesz = 0;
        };
        std::vector<LoadSegment> loads;
        uint64_t dynOffset = 0;
        uint64_t dynSize = 0;
        bool hasDynamic = false;

        std::vector<uint8_t> entry(entrySize);
        for(uint64_t index = 0; index < entryCount; ++index)
        {
            if(!readAt(programHeaders + index * entrySize, entry.size(), entry.data()))
            {
                return std::nullopt;
            }
            const auto pType = littleEndian(entry.data(), 4);
            const auto offset = is64 ? littleEndian(&entry[8], 8) : littleEndian(&entry[4], 4);
            const auto vaddr = is64 ? littleEndian(&entry[16], 8) : littleEndian(&entry[8], 4);
            const auto filesz = is64 ? littleEndian(&entry[32], 8) : littleEndian(&entry[16], 4);
            if(pType == ELF_PT_LOAD && filesz > 0)
            {
                loads.push_back({offset, vaddr, filesz});
            }
            else if(pType == ELF_PT_DYNAMIC)
            {
                dynOffset = offset;
                dynSize = filesz;
                hasDynamic = true;
            }
        }

        ElfDynamicInfo out;
        if(!hasDynamic || dynSize == 0)
        {
            return out;
        }
        if(dynSize > MAX_DYNAMIC_SEGMENT_BYTES)
        {
            return std::nullopt;
        }

        std::vector<uint8_t> dynBytes(dynSize);
        if(!readAt(dynOffset, dynBytes.size(), dynBytes.data()))
        {
            return std::nullopt;
        }

        const size_t dynEntrySize = is64 ? 16U : 8U;
        const size_t fieldSize = is64 ? 8U : 4U;
        std::vector<uint64_t> neededOffsets;
        std::vector<uint64_t> runpathOffsets;
        std::vector<uint64_t> rpathOffsets;
        uint64_t strtabVaddr = 0;
        uint64_t strtabSize = 0;
        bool hasStrtab = false;

        for(size_t pos = 0; pos + dynEntrySize <= dynBytes.size(); pos += dynEntrySize)
        {
            const auto tag = littleEndian(&dynBytes[pos], fieldSize);
            const auto val = littleEndian(&dynBytes[pos + fieldSize], fieldSize);
            if(tag == ELF_DT_NULL)
            {
                break;
            }
            if(tag == ELF_DT_NEEDED)
            {
                neededOffsets.push_back(val);
            }
            else if(tag == ELF_DT_STRTAB)
            {
                strtabVaddr = val;
                hasStrtab = true;
            }
            else if(tag == ELF_DT_STRSZ)
            {
                strtabSize = val;
            }
            else if(tag == ELF_DT_RUNPATH)
            {
                runpathOffsets.push_back(val);
            }
            else if(tag == ELF_DT_RPATH)
            {
                rpathOffsets.push_back(val);
            }
        }

        const auto& pathOffsets = !runpathOffsets.empty() ? runpathOffsets : rpathOffsets;
        if(neededOffsets.empty() && pathOffsets.empty())
        {
            return out;
        }
        if(!hasStrtab || strtabSize == 0 || strtabSize > MAX_DYNAMIC_SEGMENT_BYTES)
        {
            return std::nullopt;
        }

        std::optional<uint64_t> strtabFileOffset;
        uint64_t maxReadable = 0;
        for(const auto& seg : loads)
        {
            if(strtabVaddr >= seg.vaddr && strtabVaddr < seg.vaddr + seg.filesz)
            {
                const auto delta = strtabVaddr - seg.vaddr;
                strtabFileOffset = seg.offset + delta;
                maxReadable = seg.filesz - delta;
                break;
            }
        }
        if(!strtabFileOffset || strtabSize > maxReadable)
        {
            return std::nullopt;
        }

        std::vector<char> strtab(strtabSize);
        if(!readAt(*strtabFileOffset, strtab.size(), reinterpret_cast<uint8_t*>(strtab.data())))
        {
            return std::nullopt;
        }
        const auto readString = [&strtab](uint64_t offset) -> std::optional<std::string> {
            if(offset >= strtab.size())
            {
                return std::nullopt;
            }
            const auto* start = strtab.data() + offset;
            const auto* nul
                = static_cast<const char*>(std::memchr(start, '\0', strtab.size() - offset));
            if(nul == nullptr)
            {
                return std::nullopt;
            }
            return std::string(start, static_cast<size_t>(nul - start));
        };

        for(const auto off : neededOffsets)
        {
            if(auto s = readString(off); s && !s->empty())
            {
                out.needed.push_back(std::move(*s));
            }
        }
        for(const auto off : pathOffsets)
        {
            auto raw = readString(off);
            if(!raw)
            {
                continue;
            }
            size_t pos = 0;
            while(pos <= raw->size())
            {
                const auto end = std::min(raw->find(':', pos), raw->size());
                auto entryPath = raw->substr(pos, end - pos);
                if(!entryPath.empty())
                {
                    out.runpaths.push_back(std::move(entryPath));
                }
                pos = end + 1;
            }
        }
        return out;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::optional<std::vector<uint8_t>> peCodeViewId(const std::filesystem::path& file)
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

        std::array<uint8_t, 64> dos{};
        if(!readAt(0, dos.size(), dos.data()) || dos[0] != 'M' || dos[1] != 'Z')
        {
            return std::nullopt;
        }
        const uint64_t peOffset = littleEndian(&dos[0x3C], 4);
        std::array<uint8_t, 24> peHeader{};
        if(!readAt(peOffset, peHeader.size(), peHeader.data()) || peHeader[0] != 'P'
           || peHeader[1] != 'E' || peHeader[2] != 0 || peHeader[3] != 0)
        {
            return std::nullopt;
        }
        const uint64_t sectionCount = littleEndian(&peHeader[6], 2);
        const uint64_t optionalSize = littleEndian(&peHeader[20], 2);
        constexpr uint64_t MAX_PE_SECTIONS = 512;
        if(sectionCount == 0 || sectionCount > MAX_PE_SECTIONS || optionalSize < 96
           || optionalSize > 4096)
        {
            return std::nullopt;
        }

        std::vector<uint8_t> optional(optionalSize);
        const uint64_t optionalOffset = peOffset + peHeader.size();
        if(!readAt(optionalOffset, optional.size(), optional.data()))
        {
            return std::nullopt;
        }
        const uint64_t magic = littleEndian(optional.data(), 2);
        const bool isPe64 = magic == 0x20BU;
        if(!isPe64 && magic != 0x10BU)
        {
            return std::nullopt;
        }
        const size_t rvaCountOffset = isPe64 ? 108U : 92U;
        const size_t dataDirOffset = isPe64 ? 112U : 96U;
        constexpr size_t DEBUG_DIR_INDEX = 6U;
        if(optional.size() < dataDirOffset + (DEBUG_DIR_INDEX + 1U) * 8U)
        {
            return std::nullopt;
        }
        const uint64_t rvaCount = littleEndian(&optional[rvaCountOffset], 4);
        if(rvaCount <= DEBUG_DIR_INDEX)
        {
            return std::nullopt;
        }
        const uint64_t debugRva = littleEndian(&optional[dataDirOffset + DEBUG_DIR_INDEX * 8U], 4);
        const uint64_t debugSize
            = littleEndian(&optional[dataDirOffset + DEBUG_DIR_INDEX * 8U + 4U], 4);
        constexpr uint64_t DEBUG_ENTRY_BYTES = 28U;
        constexpr uint64_t MAX_DEBUG_DIR_BYTES = 65536U;
        if(debugRva == 0 || debugSize < DEBUG_ENTRY_BYTES || debugSize > MAX_DEBUG_DIR_BYTES)
        {
            return std::nullopt;
        }

        std::vector<uint8_t> sections(sectionCount * 40U);
        if(!readAt(optionalOffset + optionalSize, sections.size(), sections.data()))
        {
            return std::nullopt;
        }
        const auto rvaToOffset
            = [&sections, sectionCount](uint64_t rva, uint64_t length) -> std::optional<uint64_t> {
            for(uint64_t i = 0; i < sectionCount; ++i)
            {
                const uint8_t* sec = &sections[i * 40U];
                const uint64_t virtualAddress = littleEndian(&sec[12], 4);
                const uint64_t rawSize = littleEndian(&sec[16], 4);
                const uint64_t rawPointer = littleEndian(&sec[20], 4);
                if(rva >= virtualAddress && (rva - virtualAddress) <= rawSize
                   && length <= rawSize - (rva - virtualAddress))
                {
                    return rawPointer + (rva - virtualAddress);
                }
            }
            return std::nullopt;
        };

        const auto debugFileOffset = rvaToOffset(debugRva, debugSize);
        if(!debugFileOffset)
        {
            return std::nullopt;
        }
        std::vector<uint8_t> debugDir(debugSize);
        if(!readAt(*debugFileOffset, debugDir.size(), debugDir.data()))
        {
            return std::nullopt;
        }

        constexpr uint64_t IMAGE_DEBUG_TYPE_CODEVIEW_ID = 2U;
        constexpr size_t RSDS_HEADER_BYTES = 24U; // "RSDS" (4) + GUID (16) + Age (4)
        const uint64_t entryCount = debugSize / DEBUG_ENTRY_BYTES;
        for(uint64_t i = 0; i < entryCount; ++i)
        {
            const uint8_t* entry = &debugDir[i * DEBUG_ENTRY_BYTES];
            if(littleEndian(&entry[12], 4) != IMAGE_DEBUG_TYPE_CODEVIEW_ID)
            {
                continue;
            }
            const uint64_t dataSize = littleEndian(&entry[16], 4);
            const uint64_t dataRva = littleEndian(&entry[20], 4);
            const uint64_t dataPtr = littleEndian(&entry[24], 4);
            if(dataSize < RSDS_HEADER_BYTES || dataSize > MAX_DEBUG_DIR_BYTES)
            {
                continue;
            }
            uint64_t cvOffset = dataPtr;
            if(cvOffset == 0)
            {
                const auto mapped = rvaToOffset(dataRva, RSDS_HEADER_BYTES);
                if(!mapped)
                {
                    continue;
                }
                cvOffset = *mapped;
            }
            std::array<uint8_t, RSDS_HEADER_BYTES> rsds{};
            if(!readAt(cvOffset, rsds.size(), rsds.data()) || rsds[0] != 'R' || rsds[1] != 'S'
               || rsds[2] != 'D' || rsds[3] != 'S')
            {
                continue;
            }
            std::vector<uint8_t> id(rsds.begin() + 4, rsds.end());
            if(std::any_of(id.begin(), id.end(), [](uint8_t b) { return b != 0; }))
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
    if(const auto cv = peCodeViewId(library))
    {
        return "pe-cv:" + hexOf(cv->data(), cv->size());
    }
    if(const auto digest = fileDigest(cache, library))
    {
        return "sha256:" + hexOf(digest->data(), digest->size());
    }
    return std::nullopt;
}

std::optional<std::string> libraryRevisionFallback(UnifiedCache& cache,
                                                   const std::filesystem::path& library,
                                                   const FileStamp& expectedStamp)
{
    if(!(stampOf(library) == expectedStamp))
    {
        return std::nullopt;
    }
    auto revision = libraryRevisionFallback(cache, library);
    if(!revision || !(stampOf(library) == expectedStamp))
    {
        return std::nullopt;
    }
    return revision;
}

std::optional<DeviceBitcode> findDeviceBitcode(const std::filesystem::path& libraryDirectory)
{
    namespace fs = std::filesystem;
    try
    {
        const auto listBitcode = [](const std::string& source,
                                    const fs::path& directory) -> std::optional<DeviceBitcode> {
            std::error_code error;
            if(!fs::is_directory(directory, error) || error)
            {
                return std::nullopt;
            }
            DeviceBitcode out;
            out.source = source;
            for(fs::directory_iterator it(directory, error), end; !error && it != end;
                it.increment(error))
            {
                if(it->path().extension() == ".bc")
                {
                    out.files.push_back(it->path());
                }
            }
            if(error)
            {
                return std::nullopt;
            }
            std::sort(out.files.begin(), out.files.end());
            return out;
        };

#ifdef _WIN32
        const auto overridePath
            = fs::path(hipdnn_data_sdk::utilities::getSecureEnvW(L"HIP_DEVICE_LIB_PATH"));
#else
        const auto overridePath
            = fs::path(hipdnn_data_sdk::utilities::getSecureEnv("HIP_DEVICE_LIB_PATH"));
#endif
        if(!overridePath.empty())
        {
            // Clang's RocmInstallationDetector never falls back when HIP_DEVICE_LIB_PATH is set.
            return listBitcode("HIP_DEVICE_LIB_PATH", overridePath);
        }

        std::vector<std::pair<std::string, fs::path>> candidates;
#ifdef _WIN32
        candidates.emplace_back("lib/llvm/amdgcn/bitcode",
                                libraryDirectory.parent_path() / "lib" / "llvm" / "amdgcn"
                                    / "bitcode");
#else
        candidates.emplace_back("llvm/amdgcn/bitcode",
                                libraryDirectory / "llvm" / "amdgcn" / "bitcode");
#endif
        candidates.emplace_back("amdgcn/bitcode",
                                libraryDirectory.parent_path() / "amdgcn" / "bitcode");

        for(const auto& [name, directory] : candidates)
        {
            std::error_code existsError;
            const bool present = fs::exists(directory, existsError);
            if(existsError)
            {
                return std::nullopt;
            }
            if(!present)
            {
                continue;
            }
            return listBitcode(name, directory);
        }
        return DeviceBitcode{};
    }
    catch(...)
    {
        return std::nullopt;
    }
}

std::vector<std::string> compilerEnvironment()
{
    // Variables that change generated code without changing a file (RFC 0026 §7.1), in a fixed
    // order. Where each is read upstream:
    //   AMD_COMGR_DRIVER_OPTIONS_APPEND   comgr/src/comgr-env.cpp:245
    //   AMD_COMGR_USE_EMBEDDED_LIBCXX     comgr/src/comgr-env.cpp:250
    //   GPU_ENABLE_WGP_MODE               clr/rocclr/utils/flags.hpp:150, used by
    //                                     clr/hipamd/src/hiprtc/hiprtcInternal.cpp:56 (-mcumode)
    //   HIPRTC_COMPILE_OPTIONS_APPEND     clr/rocclr/utils/flags.hpp:232, used by
    //                                     clr/hipamd/src/hiprtc/hiprtcInternal.hpp:132
    //   HIPRTC_LINK_OPTIONS_APPEND        clr/rocclr/utils/flags.hpp:234, used by
    //                                     clr/hipamd/src/hip_comgr_helper.hpp:236
    // HIP_DEVICE_LIB_PATH is covered by the bitcode it selects (findDeviceBitcode). Pure install
    // roots (HIP_PATH, ROCM_PATH) are left out so identical toolchains under different prefixes
    // share a fingerprint, whereas LLVM_PATH, CLANG_NO_DEFAULT_CONFIG, CLANG_CONFIG_PATH, and
    // AMD_COMGR_SAVE_LLVM_TEMPS alter driver/toolchain resolution or emitted sections and are
    // included below. Logging, cache, VFS and timing variables (AMD_COMGR_SAVE_TEMPS,
    // AMD_COMGR_LOG_LEVEL, AMD_COMGR_CACHE*, AMD_COMGR_USE_VFS, AMD_COMGR_TIME_STATISTICS,
    // AMD_LOG_LEVEL, ...) do not change output and are left out.
    static constexpr std::array<const char*, 9> NAMES = {"AMD_COMGR_DRIVER_OPTIONS_APPEND",
                                                         "AMD_COMGR_USE_EMBEDDED_LIBCXX",
                                                         "AMD_COMGR_SAVE_LLVM_TEMPS",
                                                         "GPU_ENABLE_WGP_MODE",
                                                         "HIPRTC_COMPILE_OPTIONS_APPEND",
                                                         "HIPRTC_LINK_OPTIONS_APPEND",
                                                         "LLVM_PATH",
                                                         "CLANG_NO_DEFAULT_CONFIG",
                                                         "CLANG_CONFIG_PATH"};
    std::vector<std::string> inputs;
    for(const char* name : NAMES)
    {
        const auto value = hipdnn_data_sdk::utilities::getSecureEnv(name);
        if(!value.empty())
        {
            inputs.push_back(std::string(name) + "=" + value);
        }
    }
    return inputs;
}

std::optional<Sha256Digest> compilerFingerprintOf(UnifiedCache& cache,
                                                  const CompilerInputs& inputs,
                                                  const std::vector<std::string>& environment)
{
    try
    {
        CacheKeyBuilder builder("hipdnn.compiler_fingerprint.v2");
        builder.addUnsigned(inputs.libraries.size());
        for(const auto& library : inputs.libraries)
        {
            // "build-id:<hex>" on ELF, "pe-cv:<hex>" on PE/RSDS, else "sha256:<hex>".
            const auto identity = libraryRevisionFallback(cache, library.path);
            if(!identity)
            {
                return std::nullopt;
            }
            builder.addString(library.logicalName).addString(*identity);
        }
        builder.addString(inputs.bitcode.source).addUnsigned(inputs.bitcode.files.size());
        for(const auto& file : inputs.bitcode.files)
        {
            const auto digest = fileDigest(cache, file);
            if(!digest)
            {
                return std::nullopt;
            }
            builder.addString(file.filename().u8string()).addDigest(*digest);
        }
        builder.addUnsigned(environment.size());
        for(const auto& input : environment)
        {
            builder.addString(input);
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
    static auto* s_mutex = new std::mutex();
    static auto* s_fingerprint = new std::optional<Sha256Digest>();
    const std::lock_guard<std::mutex> lock(*s_mutex);
    if(!s_fingerprint->has_value())
    {
        if(const auto inputs = compilerFiles())
        {
            *s_fingerprint
                = compilerFingerprintOf(UnifiedCache::instance(), *inputs, compilerEnvironment());
        }
    }
    return *s_fingerprint;
}

} // namespace hipdnn_backend::cache
