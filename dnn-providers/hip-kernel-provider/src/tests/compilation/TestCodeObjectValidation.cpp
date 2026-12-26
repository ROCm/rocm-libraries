// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "compilation/CodeObjectValidation.hpp"

namespace hip_kernel_provider::compilation
{
namespace
{

void writeLe16(std::vector<uint8_t>& buf, size_t pos, uint16_t val)
{
    std::memcpy(buf.data() + pos, &val, sizeof(val));
}

void writeLe32(std::vector<uint8_t>& buf, size_t pos, uint32_t val)
{
    std::memcpy(buf.data() + pos, &val, sizeof(val));
}

void writeLe64(std::vector<uint8_t>& buf, size_t pos, uint64_t val)
{
    std::memcpy(buf.data() + pos, &val, sizeof(val));
}

std::vector<uint8_t> makeBaseElf64(size_t totalSize)
{
    std::vector<uint8_t> buf(totalSize, 0);
    buf[0] = 0x7f;
    buf[1] = 'E';
    buf[2] = 'L';
    buf[3] = 'F';
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    if(totalSize >= 54)
    {
        writeLe16(buf, 52, 64); // e_ehsize
    }
    return buf;
}

std::vector<uint8_t> makeOffloadBundleHeader(uint64_t numBundles)
{
    constexpr std::string_view MAGIC = "__CLANG_OFFLOAD_BUNDLE__";
    std::vector<uint8_t> buf(32, 0);
    std::memcpy(buf.data(), MAGIC.data(), MAGIC.size());
    writeLe64(buf, 24, numBundles);
    return buf;
}

void appendBundleEntry(std::vector<uint8_t>& buf,
                       uint64_t payloadOffset,
                       uint64_t entrySize,
                       std::string_view triple)
{
    const size_t base = buf.size();
    buf.resize(base + 24 + triple.size(), 0);
    writeLe64(buf, base, payloadOffset);
    writeLe64(buf, base + 8, entrySize);
    writeLe64(buf, base + 16, triple.size());
    if(!triple.empty())
    {
        std::memcpy(buf.data() + base + 24, triple.data(), triple.size());
    }
}

TEST(TestCodeObjectValidation, HasCodeObjectMagic)
{
    EXPECT_FALSE(hasCodeObjectMagic(nullptr, 0));
    EXPECT_FALSE(hasCodeObjectMagic(nullptr, 16));

    const std::vector<uint8_t> empty;
    EXPECT_FALSE(hasCodeObjectMagic(empty.data(), empty.size()));

    const std::vector<uint8_t> shortElf = {0x7f, 'E', 'L'};
    EXPECT_FALSE(hasCodeObjectMagic(shortElf.data(), shortElf.size()));

    const std::vector<uint8_t> badMagic = {0x00, 0x01, 0x02, 0x03};
    EXPECT_FALSE(hasCodeObjectMagic(badMagic.data(), badMagic.size()));

    const std::vector<uint8_t> elfMagic = {0x7f, 'E', 'L', 'F'};
    EXPECT_TRUE(hasCodeObjectMagic(elfMagic.data(), elfMagic.size()));

    constexpr std::string_view SHORT_BUNDLE = "__CLANG_OFFLOAD_BUNDLE_";
    EXPECT_FALSE(hasCodeObjectMagic(SHORT_BUNDLE.data(), SHORT_BUNDLE.size()));

    constexpr std::string_view FULL_BUNDLE = "__CLANG_OFFLOAD_BUNDLE__";
    EXPECT_TRUE(hasCodeObjectMagic(FULL_BUNDLE.data(), FULL_BUNDLE.size()));
}

TEST(TestCodeObjectValidation, ValidElf64Cases)
{
    // Stripped ELF64 (e_shoff == 0 && e_shnum == 0)
    {
        const auto elf = makeBaseElf64(64);
        const auto res = validateCodeObjectBounds(elf.data(), elf.size());
        EXPECT_TRUE(res.valid) << res.reason;
    }

    // Minimal ELF64 with phdr + shdr
    {
        auto elf = makeBaseElf64(64 + 56 + 64 + 16);
        writeLe64(elf, 32, 64); // e_phoff
        writeLe16(elf, 54, 56); // e_phentsize
        writeLe16(elf, 56, 1); // e_phnum
        writeLe32(elf, 64, 1); // PT_LOAD
        writeLe64(elf, 64 + 8, 64 + 56 + 64); // p_offset
        writeLe64(elf, 64 + 32, 16); // p_filesz

        writeLe64(elf, 40, 64 + 56); // e_shoff
        writeLe16(elf, 58, 64); // e_shentsize
        writeLe16(elf, 60, 1); // e_shnum
        writeLe32(elf, 64 + 56 + 4, 1); // SHT_PROGBITS
        writeLe64(elf, 64 + 56 + 24, 64 + 56 + 64); // sh_offset
        writeLe64(elf, 64 + 56 + 32, 16); // sh_size

        const auto res = validateCodeObjectBounds(elf.data(), elf.size());
        EXPECT_TRUE(res.valid) << res.reason;
    }

    // SHT_NOBITS with sh_offset + sh_size > fileSize, plus SHT_NULL and PT_NULL
    {
        auto elf = makeBaseElf64(64 + 56 + 2 * 64);
        writeLe64(elf, 32, 64);
        writeLe16(elf, 54, 56);
        writeLe16(elf, 56, 1);
        writeLe32(elf, 64, 0); // PT_NULL
        writeLe64(elf, 64 + 8, 99999);
        writeLe64(elf, 64 + 32, 99999);

        writeLe64(elf, 40, 64 + 56);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 2);
        // shdr 0: SHT_NULL
        writeLe32(elf, 64 + 56 + 4, 0);
        writeLe64(elf, 64 + 56 + 24, 99999);
        writeLe64(elf, 64 + 56 + 32, 99999);
        // shdr 1: SHT_NOBITS
        writeLe32(elf, 64 + 56 + 64 + 4, 8);
        writeLe64(elf, 64 + 56 + 64 + 24, 100);
        writeLe64(elf, 64 + 56 + 64 + 32, 100000);

        const auto res = validateCodeObjectBounds(elf.data(), elf.size());
        EXPECT_TRUE(res.valid) << res.reason;
    }

    // Extended e_shnum == 0 via shdr 0 sh_size and SHN_XINDEX via shdr 0 sh_link
    {
        auto elf = makeBaseElf64(64 + 2 * 64);
        writeLe64(elf, 40, 64); // e_shoff
        writeLe16(elf, 58, 64); // e_shentsize
        writeLe16(elf, 60, 0); // e_shnum == 0 -> extended
        writeLe16(elf, 62, 0xffff); // SHN_XINDEX
        writeLe64(elf, 64 + 32, 2); // shdr0.sh_size = 2
        writeLe32(elf, 64 + 40, 1); // shdr0.sh_link = 1

        const auto res = validateCodeObjectBounds(elf.data(), elf.size());
        EXPECT_TRUE(res.valid) << res.reason;
    }

    // Larger-than-minimum e_ehsize, e_phentsize, e_shentsize
    {
        auto elf = makeBaseElf64(80 + 72 + 80);
        writeLe16(elf, 52, 80); // e_ehsize
        writeLe64(elf, 32, 80); // e_phoff
        writeLe16(elf, 54, 72); // e_phentsize
        writeLe16(elf, 56, 1); // e_phnum
        writeLe64(elf, 40, 80 + 72); // e_shoff
        writeLe16(elf, 58, 80); // e_shentsize
        writeLe16(elf, 60, 1); // e_shnum

        const auto res = validateCodeObjectBounds(elf.data(), elf.size());
        EXPECT_TRUE(res.valid) << res.reason;
    }
}

TEST(TestCodeObjectValidation, ValidOffloadBundle)
{
    auto bundle = makeOffloadBundleHeader(2);
    const std::string_view hostTriple = "host-x86_64-unknown-linux-gnu";
    const std::string_view devTriple = "hipv4-amdgcn-amd-amdhsa--gfx90a";
    const size_t payloadOffset = 32 + 24 + hostTriple.size() + 24 + devTriple.size();

    appendBundleEntry(bundle, payloadOffset, 0, hostTriple);
    appendBundleEntry(bundle, payloadOffset, 64, devTriple);

    const auto nestedElf = makeBaseElf64(64);
    bundle.insert(bundle.end(), nestedElf.begin(), nestedElf.end());

    const auto res = validateCodeObjectBounds(bundle.data(), bundle.size());
    EXPECT_TRUE(res.valid) << res.reason;
}

TEST(TestCodeObjectValidation, InvalidElf64Cases)
{
    EXPECT_FALSE(validateCodeObjectBounds(nullptr, 0).valid);
    EXPECT_FALSE(validateCodeObjectBounds(nullptr, 64).valid);

    const std::vector<uint8_t> empty;
    EXPECT_FALSE(validateCodeObjectBounds(empty.data(), empty.size()).valid);

    const auto shortElf = makeBaseElf64(63);
    EXPECT_FALSE(validateCodeObjectBounds(shortElf.data(), shortElf.size()).valid);

    const std::vector<uint8_t> badMagic(64, 0xAB);
    EXPECT_FALSE(validateCodeObjectBounds(badMagic.data(), badMagic.size()).valid);

    {
        auto elf = makeBaseElf64(64);
        elf[4] = 1; // ELFCLASS32
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(64);
        elf[5] = 2; // ELFDATA2MSB
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(64);
        elf[6] = 0; // invalid EI_VERSION
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(64);
        writeLe16(elf, 52, 63); // e_ehsize < 64
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(64);
        writeLe16(elf, 52, 65); // e_ehsize > size
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 32, 64);
        writeLe16(elf, 54, 55); // e_phentsize < 56
        writeLe16(elf, 56, 1);
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 32, 64);
        writeLe16(elf, 54, 56);
        writeLe16(elf, 56, 0xffff); // PN_XNUM
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(100);
        writeLe64(elf, 32, 64);
        writeLe16(elf, 54, 56);
        writeLe16(elf, 56, 1); // phdr table OOB
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 32, std::numeric_limits<uint64_t>::max() - 8);
        writeLe16(elf, 54, 56);
        writeLe16(elf, 56, 1); // e_phoff overflow
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 32, 64);
        writeLe16(elf, 54, 56);
        writeLe16(elf, 56, 1);
        writeLe32(elf, 64, 1); // PT_LOAD
        writeLe64(elf, 64 + 8, std::numeric_limits<uint64_t>::max() - 8);
        writeLe64(elf, 64 + 32, 16); // p_offset + p_filesz overflow
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 32, 64);
        writeLe16(elf, 54, 56);
        writeLe16(elf, 56, 1);
        writeLe32(elf, 64, 1); // PT_LOAD
        writeLe64(elf, 64 + 8, 120);
        writeLe64(elf, 64 + 32, 16); // p_offset + p_filesz OOB
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 0); // e_shoff == 0
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1); // e_shnum > 0
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 63); // e_shentsize < 64
        writeLe16(elf, 60, 1);
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, std::numeric_limits<uint64_t>::max() - 8);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1); // e_shoff overflow
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(100);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1); // shdr table OOB
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1);
        writeLe32(elf, 64 + 4, 1); // SHT_PROGBITS
        writeLe64(elf, 64 + 24, std::numeric_limits<uint64_t>::max() - 8);
        writeLe64(elf, 64 + 32, 16); // sh_offset + sh_size overflow
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1);
        writeLe32(elf, 64 + 4, 1); // SHT_PROGBITS
        writeLe64(elf, 64 + 24, 120);
        writeLe64(elf, 64 + 32, 16); // sh_offset + sh_size OOB
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1);
        writeLe16(elf, 62, 1); // e_shstrndx >= actualShnum
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 1);
        writeLe16(elf, 62, 0xffff); // SHN_XINDEX
        writeLe32(elf, 64 + 40, 1); // sh_link >= actualShnum
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 0); // extended shnum
        writeLe64(elf, 64 + 32, 0); // shdr0.sh_size == 0
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
    {
        auto elf = makeBaseElf64(128);
        writeLe64(elf, 40, 64);
        writeLe16(elf, 58, 64);
        writeLe16(elf, 60, 0); // extended shnum
        writeLe64(elf, 64 + 32, 2); // shdr0.sh_size = 2 (OOB for 128-byte buffer)
        EXPECT_FALSE(validateCodeObjectBounds(elf.data(), elf.size()).valid);
    }
}

TEST(TestCodeObjectValidation, InvalidOffloadBundleCases)
{
    {
        auto bundle = makeOffloadBundleHeader(1);
        bundle.resize(31);
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        const auto bundle = makeOffloadBundleHeader(0);
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        const auto bundle = makeOffloadBundleHeader(std::numeric_limits<uint64_t>::max());
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        auto bundle = makeOffloadBundleHeader(2);
        bundle.resize(32 + 24); // numBundles == (size - 32)/24 + 1
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        auto bundle = makeOffloadBundleHeader(1);
        bundle.resize(32 + 16); // truncated entry header
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        auto bundle = makeOffloadBundleHeader(1);
        appendBundleEntry(bundle, 0, 0, "");
        writeLe64(bundle, 32 + 16, std::numeric_limits<uint64_t>::max()); // tripleSize overflow
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        auto bundle = makeOffloadBundleHeader(1);
        appendBundleEntry(bundle, 0, 0, "abc");
        writeLe64(bundle, 32 + 16, 4); // tripleSize OOB
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        auto bundle = makeOffloadBundleHeader(1);
        appendBundleEntry(bundle, std::numeric_limits<uint64_t>::max() - 8, 16, "t");
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        auto bundle = makeOffloadBundleHeader(1);
        appendBundleEntry(bundle, 32 + 24 + 1, 16, "t"); // payload OOB
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        // Valid outer bundle containing a truncated nested ELF
        auto bundle = makeOffloadBundleHeader(1);
        const std::string_view triple = "hipv4-amdgcn-amd-amdhsa--gfx90a";
        const size_t payloadOffset = 32 + 24 + triple.size();
        appendBundleEntry(bundle, payloadOffset, 32, triple);
        const auto truncatedElf = makeBaseElf64(32);
        bundle.insert(bundle.end(), truncatedElf.begin(), truncatedElf.end());
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
    {
        // Valid outer bundle containing an OOB nested ELF
        auto bundle = makeOffloadBundleHeader(1);
        const std::string_view triple = "hipv4-amdgcn-amd-amdhsa--gfx90a";
        const size_t payloadOffset = 32 + 24 + triple.size();
        appendBundleEntry(bundle, payloadOffset, 64, triple);
        auto oobElf = makeBaseElf64(64);
        writeLe64(oobElf, 40, 64); // e_shoff = 64
        writeLe16(oobElf, 58, 64); // e_shentsize = 64
        writeLe16(oobElf, 60, 1); // e_shnum = 1 (OOB for 64-byte nested ELF)
        bundle.insert(bundle.end(), oobElf.begin(), oobElf.end());
        EXPECT_FALSE(validateCodeObjectBounds(bundle.data(), bundle.size()).valid);
    }
}

} // namespace
} // namespace hip_kernel_provider::compilation
