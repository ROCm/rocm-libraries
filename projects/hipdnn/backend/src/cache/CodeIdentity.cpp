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

// Not PT_NOTE and NT_GNU_BUILD_ID: <elf.h>, which <sys/auxv.h> pulls in, defines those as macros.
constexpr uint64_t ELF_PT_NOTE = 4;
constexpr uint64_t ELF_NT_GNU_BUILD_ID = 3;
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

DeviceBitcode findDeviceBitcode(const std::filesystem::path& libraryDirectory)
{
    namespace fs = std::filesystem;
    DeviceBitcode result;
    try
    {
        std::vector<std::pair<std::string, fs::path>> candidates;
#ifdef _WIN32
        const auto overridePath
            = fs::path(hipdnn_data_sdk::utilities::getSecureEnvW(L"HIP_DEVICE_LIB_PATH"));
#else
        const auto overridePath
            = fs::path(hipdnn_data_sdk::utilities::getSecureEnv("HIP_DEVICE_LIB_PATH"));
#endif
        if(!overridePath.empty())
        {
            candidates.emplace_back("HIP_DEVICE_LIB_PATH", overridePath);
        }
#ifdef _WIN32
        // DLLs live in "bin"; a wheel keeps its bitcode under "lib/llvm".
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
            std::error_code error;
            if(!fs::is_directory(directory, error))
            {
                continue;
            }
            result.source = name;
            for(fs::directory_iterator it(directory, error), end; !error && it != end;
                it.increment(error))
            {
                if(it->path().extension() == ".bc")
                {
                    result.files.push_back(it->path());
                }
            }
            std::sort(result.files.begin(), result.files.end());
            return result;
        }
    }
    catch(...)
    {
        // Missing bitcode is not an error: comgr embeds its own device libraries.
        return DeviceBitcode{};
    }
    return result;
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
    // HIP_DEVICE_LIB_PATH is covered by the bitcode it selects (findDeviceBitcode). Install
    // locations (HIP_PATH, ROCM_PATH, LLVM_PATH) are left out: they are absolute paths, so they
    // would split identical toolchains under different prefixes, and what they point to is
    // already content-hashed. Logging, save-temps, cache, VFS and timing variables
    // (AMD_COMGR_SAVE_TEMPS, AMD_COMGR_LOG_LEVEL, AMD_COMGR_CACHE*, AMD_COMGR_USE_VFS,
    // AMD_COMGR_TIME_STATISTICS, AMD_LOG_LEVEL, ...) do not change output and are left out.
    static constexpr std::array<const char*, 5> NAMES = {"AMD_COMGR_DRIVER_OPTIONS_APPEND",
                                                         "AMD_COMGR_USE_EMBEDDED_LIBCXX",
                                                         "GPU_ENABLE_WGP_MODE",
                                                         "HIPRTC_COMPILE_OPTIONS_APPEND",
                                                         "HIPRTC_LINK_OPTIONS_APPEND"};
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
            // "build-id:<hex>" when the ELF carries one, else "sha256:<hex>". Windows DLLs are
            // PE files, which elfBuildId does not parse, so they always take the SHA-256 path.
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
    static std::once_flag s_once;
    static std::optional<Sha256Digest> s_fingerprint;
    std::call_once(s_once, [] {
        if(const auto inputs = compilerFiles())
        {
            s_fingerprint
                = compilerFingerprintOf(UnifiedCache::instance(), *inputs, compilerEnvironment());
        }
    });
    return s_fingerprint;
}

} // namespace hipdnn_backend::cache
