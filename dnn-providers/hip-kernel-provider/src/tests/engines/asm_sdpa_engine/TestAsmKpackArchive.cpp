// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "asm_sdpa_kpack_digests.hpp"
#include "engines/asm_sdpa_engine/asm/AsmKernelPath.hpp"
#include "engines/asm_sdpa_engine/asm/AsmKpackArchive.hpp"

#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
namespace asm_sdpa_engine::asm_kernels
{
namespace
{

// =============================================================================
// Error mapping
// =============================================================================

TEST(TestAsmKpackArchive, GetKernelThrowsOnMissingArchive)
{
    // Opening a non-existent archive (bogus arch) should throw
    // HipdnnPluginException from kpack_open failure.
    EXPECT_THROW(
        {
            auto& archive = AsmKpackArchive::instance();
            archive.getKernel("nonexistent/kernel.co", "gfx_bogus_arch_999");
        },
        hipdnn_plugin_sdk::HipdnnPluginException);
}

// =============================================================================
// Path-traversal / invalid arch rejection
// =============================================================================

TEST(TestAsmKpackArchive, IsValidArchAcceptsValidAndRejectsInvalid)
{
    for(const std::string_view validArch : {"gfx942", "gfx950", "gfx_bogus_arch_999"})
    {
        EXPECT_TRUE(AsmKpackArchive::isValidArch(validArch)) << validArch;
    }

    for(const std::string_view badArch :
        {"", ".", "..", "../gfx942", "gfx942/sub", "gfx942\\sub", "gfx 942"})
    {
        EXPECT_FALSE(AsmKpackArchive::isValidArch(badArch)) << badArch;
    }
}

TEST(TestAsmKpackArchive, GetKernelRejectsInvalidArchBeforeFilesystemAccess)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack_arch");
    AsmKpackArchive archive(scratch.path());

    for(const std::string& badArch :
        {"", ".", "..", "../gfx942", "gfx942/sub", "gfx942\\sub", "gfx 942"})
    {
        SCOPED_TRACE("badArch=" + badArch);
        try
        {
            archive.getKernel("fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co", badArch);
            FAIL() << "Expected HipdnnPluginException for invalid arch '" << badArch << "'";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
            const std::string what = e.what();
            EXPECT_NE(what.find("invalid kpack architecture name"), std::string::npos) << what;
        }
    }
}

// =============================================================================
// Build-time digest lookup
// =============================================================================

TEST(TestAsmKpackArchive, BuildTimeDigestsAreSortedAndLookupWorks)
{
    ASSERT_FALSE(ASM_KPACK_DIGESTS.empty());

    for(size_t i = 1; i < ASM_KPACK_DIGESTS.size(); ++i)
    {
        const auto& prev = ASM_KPACK_DIGESTS[i - 1];
        const auto& curr = ASM_KPACK_DIGESTS[i];
        const bool ordered
            = (prev.arch < curr.arch) || (prev.arch == curr.arch && prev.tocKey < curr.tocKey);
        EXPECT_TRUE(ordered) << "Unsorted digest entries at index " << i;
    }

    const auto isLowerHex64 = [](std::string_view s) {
        if(s.size() != 64)
        {
            return false;
        }
        for(const char ch : s)
        {
            const auto uch = static_cast<unsigned char>(ch);
            if(std::isxdigit(uch) == 0 || std::isupper(uch) != 0)
            {
                return false;
            }
        }
        return true;
    };

    const auto gfx942Digest
        = expectedAsmKernelSha256("gfx942", "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co");
    ASSERT_TRUE(gfx942Digest.has_value());
    EXPECT_TRUE(isLowerHex64(*gfx942Digest)) << *gfx942Digest;

    const auto gfx950Digest = expectedAsmKernelSha256("gfx950", "fmha_v3_fwd/fwd_hd128_bf16.co");
    ASSERT_TRUE(gfx950Digest.has_value());
    EXPECT_TRUE(isLowerHex64(*gfx950Digest)) << *gfx950Digest;

    EXPECT_FALSE(
        expectedAsmKernelSha256("gfx_unknown_999", "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co")
            .has_value());
    EXPECT_FALSE(
        expectedAsmKernelSha256("gfx942", "fmha_v3_fwd/MI300/no_such_object.co").has_value());
}

// =============================================================================
// Symlink / non-regular archive rejection
// =============================================================================

TEST(TestAsmKpackArchive, RejectsSymlinkedArchDirectory)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack_symlink_dir");
    const auto root = scratch.path() / "root";
    const auto targetDir = scratch.path() / "target_gfx942";
    ASSERT_TRUE(std::filesystem::create_directories(root));
    ASSERT_TRUE(std::filesystem::create_directories(targetDir));
    {
        std::ofstream dummy(targetDir / "hip_kernel_provider_sdpa_gfx942.kpack", std::ios::binary);
        dummy << "KPAK";
    }

    const auto linkDir = root / "gfx942";
    std::error_code ec;
    std::filesystem::create_directory_symlink(targetDir, linkDir, ec);
    if(ec || !std::filesystem::exists(std::filesystem::symlink_status(linkDir)))
    {
        GTEST_SKIP() << "create_directory_symlink unavailable on this machine: " << ec.message();
    }
    ASSERT_TRUE(std::filesystem::is_symlink(linkDir));

    AsmKpackArchive archive(root);
    try
    {
        archive.getKernel("fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co", "gfx942");
        FAIL() << "Expected HipdnnPluginException for symlinked arch directory";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
        const std::string what = e.what();
        EXPECT_NE(what.find("not a regular directory"), std::string::npos) << what;
    }
}

#ifdef _WIN32
TEST(TestAsmKpackArchive, RejectsJunctionArchDirectory)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack_junction_dir");
    const auto root = scratch.path() / "root";
    const auto targetDir = scratch.path() / "target_gfx942";
    ASSERT_TRUE(std::filesystem::create_directories(root));
    ASSERT_TRUE(std::filesystem::create_directories(targetDir));
    {
        std::ofstream dummy(targetDir / "hip_kernel_provider_sdpa_gfx942.kpack", std::ios::binary);
        dummy << "KPAK";
    }

    const auto junctionDir = root / "gfx942";
    const std::string command
        = "mklink /J \"" + junctionDir.string() + "\" \"" + targetDir.string() + "\" >nul 2>&1";
    if(std::system(command.c_str()) != 0)
    {
        GTEST_SKIP() << "mklink /J failed on this machine";
    }
    ASSERT_EQ(std::filesystem::symlink_status(junctionDir).type(),
              std::filesystem::file_type::junction);

    AsmKpackArchive archive(root);
    try
    {
        archive.getKernel("fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co", "gfx942");
        FAIL() << "Expected HipdnnPluginException for junction arch directory";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
        const std::string what = e.what();
        EXPECT_NE(what.find("not a regular directory"), std::string::npos) << what;
    }
}
#endif // _WIN32

TEST(TestAsmKpackArchive, RejectsSymlinkedArchiveFile)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack_symlink_file");
    const auto root = scratch.path() / "root";
    const auto archDir = root / "gfx942";
    ASSERT_TRUE(std::filesystem::create_directories(archDir));

    const auto targetFile = scratch.path() / "outside.kpack";
    {
        std::ofstream dummy(targetFile, std::ios::binary);
        dummy << "KPAK";
    }

    const auto linkFile = archDir / "hip_kernel_provider_sdpa_gfx942.kpack";
    std::error_code ec;
    std::filesystem::create_symlink(targetFile, linkFile, ec);
    if(ec || !std::filesystem::exists(std::filesystem::symlink_status(linkFile)))
    {
        GTEST_SKIP() << "create_symlink unavailable on this machine: " << ec.message();
    }
    ASSERT_TRUE(std::filesystem::is_symlink(linkFile));

    AsmKpackArchive archive(root);
    try
    {
        archive.getKernel("fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co", "gfx942");
        FAIL() << "Expected HipdnnPluginException for symlinked archive file";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
        const std::string what = e.what();
        EXPECT_NE(what.find("not a regular file"), std::string::npos) << what;
    }
}

// =============================================================================
// TOC key derivation correctness
// =============================================================================
// These tests validate that the forward builder's MI300/MI308 variant insertion
// followed by getAsmKernelTocKey produces the correct TOC keys that match the
// packer's index.

TEST(TestAsmKpackArchive, FwdTocKeyMi300Variant)
{
    // Forward builder: insert MI300 variant then strip arch prefix
    std::string coName = "gfx942/fmha_v3_fwd/fwd_hd128_bf16_rtne.co";
    const auto pos = coName.rfind('/');
    coName = coName.substr(0, pos + 1) + "MI300/" + coName.substr(pos + 1);
    EXPECT_EQ(getAsmKernelTocKey(coName), "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co");
}

TEST(TestAsmKpackArchive, FwdTocKeyMi308Variant)
{
    std::string coName = "gfx942/fmha_v3_fwd/fwd_hd128_bf16_rtne.co";
    const auto pos = coName.rfind('/');
    coName = coName.substr(0, pos + 1) + "MI308/" + coName.substr(pos + 1);
    EXPECT_EQ(getAsmKernelTocKey(coName), "fmha_v3_fwd/MI308/fwd_hd128_bf16_rtne.co");
}

TEST(TestAsmKpackArchive, BwdTocKeyNoVariant)
{
    // Backward builder: no variant insertion, just strip arch prefix
    EXPECT_EQ(getAsmKernelTocKey("gfx942/fmha_v3_bwd/bwd_hd128_odo_bf16.co"),
              "fmha_v3_bwd/bwd_hd128_odo_bf16.co");
}

TEST(TestAsmKpackArchive, Gfx950TocKeyNoVariant)
{
    // gfx950: no MI300/MI308 variant insertion
    EXPECT_EQ(getAsmKernelTocKey("gfx950/fmha_v3_fwd/fwd_hd128_bf16.co"),
              "fmha_v3_fwd/fwd_hd128_bf16.co");
}

TEST(TestAsmKpackArchive, TocKeyNoSlashReturnsUnchanged)
{
    EXPECT_EQ(getAsmKernelTocKey("kernel.co"), "kernel.co");
}

TEST(TestAsmKpackArchive, TocKeyNonGfxPrefixReturnsUnchanged)
{
    // A path whose first component is not a gfx arch should be returned as-is.
    EXPECT_EQ(getAsmKernelTocKey("fmha_v3_fwd/fwd_hd128_bf16.co"), "fmha_v3_fwd/fwd_hd128_bf16.co");
}

} // namespace
} // namespace asm_sdpa_engine::asm_kernels
