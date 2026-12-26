// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "CodeObjectValidation.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace hip_kernel_provider::compilation
{
namespace
{

constexpr uint64_t MAX_CODE_OBJECT_BYTES = 2ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t ELF64_EHDR_SIZE = 64;
constexpr uint64_t ELF64_PHDR_SIZE = 56;
constexpr uint64_t ELF64_SHDR_SIZE = 64;
constexpr uint64_t OFFLOAD_BUNDLE_HEADER_SIZE = 32;
constexpr uint64_t OFFLOAD_BUNDLE_ENTRY_MIN_SIZE = 24;

constexpr uint8_t ELFCLASS64 = 2;
constexpr uint8_t ELFDATA2LSB = 1;
constexpr uint8_t EV_CURRENT = 1;
constexpr uint32_t PT_NULL = 0;
constexpr uint32_t SHT_NULL = 0;
constexpr uint32_t SHT_NOBITS = 8;
constexpr uint16_t PN_XNUM = 0xffff;
constexpr uint16_t SHN_XINDEX = 0xffff;

constexpr std::array<uint8_t, 4> ELF_MAGIC = {0x7f, 'E', 'L', 'F'};
constexpr std::string_view OFFLOAD_BUNDLE_MAGIC = "__CLANG_OFFLOAD_BUNDLE__";

uint16_t readLe16(const uint8_t* ptr) noexcept
{
    uint16_t val = 0;
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

uint32_t readLe32(const uint8_t* ptr) noexcept
{
    uint32_t val = 0;
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

uint64_t readLe64(const uint8_t* ptr) noexcept
{
    uint64_t val = 0;
    std::memcpy(&val, ptr, sizeof(val));
    return val;
}

bool rangeWithin(uint64_t offset, uint64_t length, uint64_t size) noexcept
{
    return offset <= size && length <= size - offset;
}

bool startsWithElfMagic(const uint8_t* bytes, uint64_t size) noexcept
{
    return size >= ELF_MAGIC.size() && std::memcmp(bytes, ELF_MAGIC.data(), ELF_MAGIC.size()) == 0;
}

bool startsWithOffloadBundleMagic(const uint8_t* bytes, uint64_t size) noexcept
{
    return size >= OFFLOAD_BUNDLE_MAGIC.size()
           && std::memcmp(bytes, OFFLOAD_BUNDLE_MAGIC.data(), OFFLOAD_BUNDLE_MAGIC.size()) == 0;
}

CodeObjectValidationResult validateElf64Bounds(const uint8_t* bytes, uint64_t size)
{
    if(size < ELF64_EHDR_SIZE)
    {
        return {false, "ELF64 header is truncated"};
    }

    if(bytes[4] != ELFCLASS64)
    {
        return {false, "ELF image is not 64-bit (ELFCLASS64)"};
    }
    if(bytes[5] != ELFDATA2LSB)
    {
        return {false, "ELF image is not little-endian (ELFDATA2LSB)"};
    }
    if(bytes[6] != EV_CURRENT)
    {
        return {false, "ELF image has unsupported EI_VERSION"};
    }

    const uint16_t ehsize = readLe16(bytes + 52);
    if(ehsize < ELF64_EHDR_SIZE || static_cast<uint64_t>(ehsize) > size)
    {
        return {false, "ELF64 e_ehsize is out of bounds"};
    }

    const uint64_t phoff = readLe64(bytes + 32);
    const uint16_t phentsize = readLe16(bytes + 54);
    const uint16_t phnum = readLe16(bytes + 56);

    if(phnum > 0)
    {
        if(phnum == PN_XNUM)
        {
            return {false, "ELF64 e_phnum PN_XNUM is not supported"};
        }
        if(phentsize < ELF64_PHDR_SIZE)
        {
            return {false, "ELF64 e_phentsize is smaller than Elf64_Phdr"};
        }
        const uint64_t phTableBytes
            = static_cast<uint64_t>(phnum) * static_cast<uint64_t>(phentsize);
        if(!rangeWithin(phoff, phTableBytes, size))
        {
            return {false, "ELF64 program header table exceeds code object bounds"};
        }

        for(uint16_t i = 0; i < phnum; ++i)
        {
            const uint8_t* phdr
                = bytes + phoff + static_cast<uint64_t>(i) * static_cast<uint64_t>(phentsize);
            const uint32_t pType = readLe32(phdr);
            const uint64_t pOffset = readLe64(phdr + 8);
            const uint64_t pFilesz = readLe64(phdr + 32);

            if(pType != PT_NULL && pFilesz > 0 && !rangeWithin(pOffset, pFilesz, size))
            {
                return {false, "ELF64 program header payload exceeds code object bounds"};
            }
        }
    }

    const uint64_t shoff = readLe64(bytes + 40);
    const uint16_t shentsize = readLe16(bytes + 58);
    const uint16_t shnum = readLe16(bytes + 60);
    const uint16_t shstrndx = readLe16(bytes + 62);

    if(shoff == 0 && shnum == 0)
    {
        return {true, {}};
    }

    if(shoff == 0)
    {
        return {false, "ELF64 has e_shnum > 0 with e_shoff == 0"};
    }
    if(shentsize < ELF64_SHDR_SIZE)
    {
        return {false, "ELF64 e_shentsize is smaller than Elf64_Shdr"};
    }
    if(shoff > size)
    {
        return {false, "ELF64 e_shoff exceeds code object bounds"};
    }

    uint64_t actualShnum = shnum;
    if(shnum == 0)
    {
        if(static_cast<uint64_t>(shentsize) > size - shoff)
        {
            return {false, "ELF64 section header 0 exceeds code object bounds"};
        }
        actualShnum = readLe64(bytes + shoff + 32);
        if(actualShnum == 0)
        {
            return {false, "ELF64 extended section count sh_size is zero"};
        }
    }

    if(actualShnum > (size - shoff) / static_cast<uint64_t>(shentsize))
    {
        return {false, "ELF64 section header table exceeds code object bounds"};
    }

    if(shstrndx == SHN_XINDEX)
    {
        const uint32_t shLink = readLe32(bytes + shoff + 40);
        if(static_cast<uint64_t>(shLink) >= actualShnum)
        {
            return {false, "ELF64 SHN_XINDEX sh_link is out of bounds"};
        }
    }
    else if(shstrndx != 0 && static_cast<uint64_t>(shstrndx) >= actualShnum)
    {
        return {false, "ELF64 e_shstrndx is out of bounds"};
    }

    for(uint64_t i = 0; i < actualShnum; ++i)
    {
        const uint8_t* shdr = bytes + shoff + i * static_cast<uint64_t>(shentsize);
        const uint32_t shType = readLe32(shdr + 4);
        const uint64_t shOffset = readLe64(shdr + 24);
        const uint64_t shSize = readLe64(shdr + 32);

        if(shType == SHT_NULL || shType == SHT_NOBITS)
        {
            continue;
        }
        if(shSize > 0 && !rangeWithin(shOffset, shSize, size))
        {
            return {false, "ELF64 section payload exceeds code object bounds"};
        }
    }

    return {true, {}};
}

CodeObjectValidationResult validateOffloadBundleBounds(const uint8_t* bytes, uint64_t size)
{
    if(size < OFFLOAD_BUNDLE_HEADER_SIZE)
    {
        return {false, "Clang offload bundle header is truncated"};
    }

    const uint64_t numBundles = readLe64(bytes + OFFLOAD_BUNDLE_MAGIC.size());
    if(numBundles == 0)
    {
        return {false, "Clang offload bundle contains zero entries"};
    }
    if(numBundles > (size - OFFLOAD_BUNDLE_HEADER_SIZE) / OFFLOAD_BUNDLE_ENTRY_MIN_SIZE)
    {
        return {false, "Clang offload bundle entry count exceeds code object bounds"};
    }

    uint64_t pos = OFFLOAD_BUNDLE_HEADER_SIZE;
    for(uint64_t i = 0; i < numBundles; ++i)
    {
        if(size - pos < OFFLOAD_BUNDLE_ENTRY_MIN_SIZE)
        {
            return {false, "Clang offload bundle entry header is truncated"};
        }

        const uint64_t offset = readLe64(bytes + pos);
        const uint64_t entrySize = readLe64(bytes + pos + 8);
        const uint64_t tripleSize = readLe64(bytes + pos + 16);

        if(tripleSize > size - (pos + OFFLOAD_BUNDLE_ENTRY_MIN_SIZE))
        {
            return {false, "Clang offload bundle entry triple exceeds code object bounds"};
        }
        pos += OFFLOAD_BUNDLE_ENTRY_MIN_SIZE + tripleSize;

        if(!rangeWithin(offset, entrySize, size))
        {
            return {false, "Clang offload bundle entry payload exceeds code object bounds"};
        }

        if(entrySize >= ELF_MAGIC.size() && startsWithElfMagic(bytes + offset, entrySize))
        {
            const CodeObjectValidationResult nested
                = validateElf64Bounds(bytes + offset, entrySize);
            if(!nested.valid)
            {
                return {false, "nested ELF64 in offload bundle is invalid: " + nested.reason};
            }
        }
    }

    return {true, {}};
}

} // namespace

bool hasCodeObjectMagic(const void* data, size_t size) noexcept
{
    if(data == nullptr || size == 0)
    {
        return false;
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    return startsWithElfMagic(bytes, size) || startsWithOffloadBundleMagic(bytes, size);
}

CodeObjectValidationResult validateCodeObjectBounds(const void* data, size_t size)
{
    if(data == nullptr || size == 0)
    {
        return {false, "the code object is empty"};
    }

    const uint64_t size64 = size;
    if(size64 > MAX_CODE_OBJECT_BYTES)
    {
        return {false, "code object exceeds maximum allowed size"};
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    if(startsWithElfMagic(bytes, size))
    {
        return validateElf64Bounds(bytes, size64);
    }

    if(startsWithOffloadBundleMagic(bytes, size))
    {
        return validateOffloadBundleBounds(bytes, size64);
    }

    return {false, "unrecognized code object magic"};
}

} // namespace hip_kernel_provider::compilation
