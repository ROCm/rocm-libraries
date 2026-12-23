// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Real kpack archive loading tests. These open the .kpack archives -- the
// build-tree copies, or the installed ones when the build tree is absent (as in
// TheRock CI) -- and extract known TOC keys, and every TOC key the kernel
// registries name, to verify end-to-end packing + loading for each supported
// architecture and kernel variant.
//
// Most tests use the kpack C API directly (not the AsmKpackArchive singleton) so
// they are independent of the plugin directory resolution. The AsmKpackArchive*
// tests construct their own AsmKpackArchive on a scratch copy of an archive.

#include <rocm_kpack/kpack.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "AsmSdpaTestSupport.hpp"
#include "SdpaTestArchive.hpp"
#include "asm_fmha_v3_bwd_configs.hpp"
#include "asm_sdpa_kpack_digests.hpp"
#include "compilation/CodeObjectValidation.hpp"
#include "engines/asm_sdpa_engine/asm/AsmKernelPath.hpp"
#include "engines/asm_sdpa_engine/asm/AsmKpackArchive.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaKernelUtils.hpp"
#include "hip_kernel_provider_common/HipDeviceUtils.hpp"

#ifndef ASM_KPACK_TEST_DIR
#error "ASM_KPACK_TEST_DIR must be defined (set via CMake compile definition)"
#endif

#ifndef ASM_KPACK_INSTALL_DIR
#define ASM_KPACK_INSTALL_DIR ""
#endif

namespace asm_sdpa_engine::asm_kernels
{
namespace
{

/// Helper: open an archive, extract a kernel by TOC key + arch, verify non-empty.
void verifyKernelExtraction(const std::string& archivePath,
                            const std::string& tocKey,
                            const std::string& arch)
{
    SCOPED_TRACE("archive=" + archivePath + " tocKey=" + tocKey + " arch=" + arch);

    if(!std::filesystem::exists(archivePath))
    {
        GTEST_SKIP() << "Archive not found (arch may not be built in this artifact): "
                     << archivePath;
    }

    kpack_archive_t archive = nullptr;
    kpack_error_t err = kpack_open(archivePath.c_str(), &archive);
    ASSERT_EQ(err, KPACK_SUCCESS) << "kpack_open failed for " << archivePath;

    void* data = nullptr;
    size_t size = 0;
    err = kpack_get_kernel(archive, tocKey.c_str(), arch.c_str(), &data, &size);
    EXPECT_EQ(err, KPACK_SUCCESS) << "kpack_get_kernel failed for tocKey='" << tocKey << "' arch='"
                                  << arch << "'";
    EXPECT_NE(data, nullptr);
    EXPECT_GT(size, 0u);

    if(data != nullptr)
    {
        kpack_free_kernel(data);
    }
    kpack_close(archive);
}

/// The directory containing the per-arch kpack archives: the build tree, or the
/// installed layout so that TheRock CI (which runs from an install prefix) finds them too.
std::string kpackDir()
{
    return sdpaKpackDir();
}

std::string kpackPath(const std::string& arch)
{
    return kpackDir() + "/" + arch + "/hip_kernel_provider_sdpa_" + arch + ".kpack";
}

// =============================================================================
// gfx942 forward kernels — MI300 and MI308 variants
// =============================================================================

TEST(TestAsmKpackLoading, Gfx942FwdMi300Hd128)
{
    verifyKernelExtraction(
        kpackPath("gfx942"), "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co", "gfx942");
}

TEST(TestAsmKpackLoading, Gfx942FwdMi308Hd128)
{
    verifyKernelExtraction(
        kpackPath("gfx942"), "fmha_v3_fwd/MI308/fwd_hd128_bf16_rtne.co", "gfx942");
}

TEST(TestAsmKpackLoading, Gfx942FwdMi300CausalHd128)
{
    verifyKernelExtraction(
        kpackPath("gfx942"), "fmha_v3_fwd/MI300/fwd_hd128_bf16_causal_rtne.co", "gfx942");
}

TEST(TestAsmKpackLoading, Gfx942FwdMi308CausalHd128)
{
    verifyKernelExtraction(
        kpackPath("gfx942"), "fmha_v3_fwd/MI308/fwd_hd128_bf16_causal_rtne.co", "gfx942");
}

// =============================================================================
// gfx942 backward kernels — no MI300/MI308 variant
// =============================================================================

TEST(TestAsmKpackLoading, Gfx942BwdHd128Odo)
{
    verifyKernelExtraction(kpackPath("gfx942"), "fmha_v3_bwd/bwd_hd128_odo_bf16.co", "gfx942");
}

TEST(TestAsmKpackLoading, Gfx942BwdHd64Odo)
{
    verifyKernelExtraction(kpackPath("gfx942"), "fmha_v3_bwd/bwd_hd64_odo_bf16.co", "gfx942");
}

// =============================================================================
// gfx950 forward kernels — no MI300/MI308 variants
// =============================================================================

TEST(TestAsmKpackLoading, Gfx950FwdHd128)
{
    verifyKernelExtraction(kpackPath("gfx950"), "fmha_v3_fwd/fwd_hd128_bf16.co", "gfx950");
}

// =============================================================================
// gfx950 backward kernels
// =============================================================================

TEST(TestAsmKpackLoading, Gfx950BwdHd64Odo)
{
    verifyKernelExtraction(kpackPath("gfx950"), "fmha_v3_bwd/bwd_hd64_odo_bf16.co", "gfx950");
}

// The A16 post stage (cfg_fmha_bwd_dq_shuffle), gfx950 only.
TEST(TestAsmKpackLoading, Gfx950BwdDqShuffle)
{
    for(const char* tocKey :
        {"fmha_v3_bwd/bwd_hd128_dq_shuffle.co", "fmha_v3_bwd/bwd_hd192_dq_shuffle.co"})
    {
        verifyKernelExtraction(kpackPath("gfx950"), tocKey, "gfx950");
    }
}

// =============================================================================
// Every registry row, both architectures
// =============================================================================

// Each row of every kernel registry names a code object that its architecture's
// archive carries, and that object defines the row's kernel symbol. The plan
// builders derive TOC keys the same way, so a stale co_name or knl_name would
// otherwise surface only when a graph first selects the row on a device.
TEST(TestAsmKpackLoading, EveryRegistryRowResolvesInItsArchive)
{
    size_t archivesChecked = 0;
    for(const std::string arch : {"gfx942", "gfx950"})
    {
        SCOPED_TRACE("arch=" + arch);
        const auto path = kpackPath(arch);
        if(!std::filesystem::exists(path))
        {
            continue;
        }

        std::vector<AsmKernelTocEntry> entries = getFwdKernelTocEntries(arch);
        for(const CFG* registry : {&cfg_fmha_bwd_odo,
                                   &cfg_fmha_bwd_dqdkdv,
                                   &cfg_fmha_bwd_dq_convert,
                                   &cfg_fmha_bwd_dq_shuffle})
        {
            for(const auto& [key, config] : *registry)
            {
                if(config.arch == arch)
                {
                    entries.push_back({getAsmKernelTocKey(config.co_name), config.knl_name});
                }
            }
        }
        ASSERT_FALSE(entries.empty()) << "No registry row names " << arch;

        kpack_archive_t archive = nullptr;
        ASSERT_EQ(kpack_open(path.c_str(), &archive), KPACK_SUCCESS)
            << "kpack_open failed for " << path;
        for(const auto& entry : entries)
        {
            void* data = nullptr;
            size_t size = 0;
            const kpack_error_t err
                = kpack_get_kernel(archive, entry.tocKey.c_str(), arch.c_str(), &data, &size);
            if(err != KPACK_SUCCESS || data == nullptr)
            {
                ADD_FAILURE() << "The " << arch << " archive has no object '" << entry.tocKey
                              << "'";
            }
            else
            {
                const auto validation
                    = hip_kernel_provider::compilation::validateCodeObjectBounds(data, size);
                EXPECT_TRUE(validation.valid) << entry.tocKey << ": " << validation.reason;
                if(std::string_view(static_cast<const char*>(data), size).find(entry.knlName)
                   == std::string_view::npos)
                {
                    ADD_FAILURE() << "'" << entry.tocKey << "' does not define " << entry.knlName;
                }
            }
            if(data != nullptr)
            {
                kpack_free_kernel(data);
            }
        }
        kpack_close(archive);
        ++archivesChecked;
    }

    if(archivesChecked == 0)
    {
        GTEST_SKIP() << "No archive found under " << kpackDir();
    }
}

// =============================================================================
// Packaging guard: the running device's archive must be present
// =============================================================================
//
// The per-kernel tests above skip a missing archive, because an artifact only
// carries the archives of the arches it was built for. That leaves nothing to
// notice if packaging drops the archive the engine needs on this device -- the
// failure mode of ALMIOPEN-2767, where TheRock artifacts shipped no ASM kernels
// and the suites stayed green. On a gfx942/gfx950 device the archive for that
// arch must ship, so its absence fails here.

TEST(TestGpuAsmKpackLoading, DeviceArchArchiveIsInstalled)
{
    SKIP_IF_NO_DEVICES();

    const auto arch = hip_kernel_provider_common::getDeviceString(nullptr);
    std::string tocKey;
    if(arch == "gfx942")
    {
        tocKey = "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co";
    }
    else if(arch == "gfx950")
    {
        tocKey = "fmha_v3_fwd/fwd_hd128_bf16.co";
    }
    else
    {
        GTEST_SKIP() << "ASM SDPA ships no kernels for " << arch;
    }

    const auto path = kpackPath(arch);
    ASSERT_TRUE(std::filesystem::exists(path))
        << "ASM SDPA archive for the device arch " << arch << " is missing: " << path;

    verifyKernelExtraction(path, tocKey, arch);
}

// =============================================================================
// Negative: valid archive, missing TOC key
// =============================================================================

TEST(TestAsmKpackLoading, MissingTocKeyReturnsError)
{
    const auto path = kpackPath("gfx942");
    if(!std::filesystem::exists(path))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << path;
    }

    kpack_archive_t archive = nullptr;
    kpack_error_t err = kpack_open(path.c_str(), &archive);
    ASSERT_EQ(err, KPACK_SUCCESS);

    void* data = nullptr;
    size_t size = 0;
    err = kpack_get_kernel(archive, "nonexistent/bogus_kernel.co", "gfx942", &data, &size);
    EXPECT_NE(err, KPACK_SUCCESS) << "Expected failure for missing TOC key";
    EXPECT_EQ(data, nullptr);

    kpack_close(archive);
}

// =============================================================================
// AsmKpackArchive: a damaged or incomplete archive names itself in the error
// =============================================================================
//
// The kpack archives are built for every ASM SDPA arch whatever GPU_TARGETS is, so
// these host-only tests use the gfx942 archive on any machine.

constexpr const char* DAMAGE_TOC_KEY = "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co";

/// Copies the gfx942 archive to <root>/gfx942/, the layout AsmKpackArchive resolves, and
/// makes the copy writable whatever the source's permissions.
std::filesystem::path stageGfx942Archive(const std::filesystem::path& root)
{
    const auto copy = root / "gfx942" / "hip_kernel_provider_sdpa_gfx942.kpack";
    std::filesystem::create_directories(copy.parent_path());
    std::filesystem::copy_file(kpackPath("gfx942"), copy);
    std::filesystem::permissions(
        copy, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    return copy;
}

/// The intact copy serves DAMAGE_TOC_KEY, so a later failure is the damage, not the layout.
void expectIntactArchiveServes(const std::filesystem::path& root)
{
    AsmKpackArchive intact(root);
    const auto kernel = intact.getKernel(DAMAGE_TOC_KEY, "gfx942");
    ASSERT_NE(kernel.data, nullptr);
    ASSERT_GT(kernel.size, 0u);
}

/// getKernel throws HipdnnPluginException(INTERNAL_ERROR) whose message names @p archive.
/// Returns the message, or "" when nothing was thrown, so a caller can check which call failed.
std::string expectGetKernelNamesArchive(const std::filesystem::path& root,
                                        const std::string& tocKey,
                                        const std::filesystem::path& archive)
{
    AsmKpackArchive damaged(root);
    try
    {
        damaged.getKernel(tocKey, "gfx942");
        ADD_FAILURE() << "getKernel returned for '" << tocKey << "' from " << archive;
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
        EXPECT_NE(std::string(e.what()).find(archive.string()), std::string::npos) << e.what();
        return e.what();
    }
    return {};
}

TEST(TestAsmKpackLoading, AsmKpackArchiveNamesATruncatedArchive)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto copy = stageGfx942Archive(scratch.path());
    ASSERT_NO_FATAL_FAILURE(expectIntactArchiveServes(scratch.path()));

    // Keep the header only.
    std::filesystem::resize_file(copy, 16);

    expectGetKernelNamesArchive(scratch.path(), DAMAGE_TOC_KEY, copy);
}

TEST(TestAsmKpackLoading, AsmKpackArchiveNamesAZeroFilledArchive)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto copy = stageGfx942Archive(scratch.path());
    ASSERT_NO_FATAL_FAILURE(expectIntactArchiveServes(scratch.path()));

    const auto size = std::filesystem::file_size(copy);
    {
        std::ofstream zeroed(copy, std::ios::binary | std::ios::trunc);
        zeroed << std::string(size, '\0');
    }
    ASSERT_EQ(std::filesystem::file_size(copy), size);

    expectGetKernelNamesArchive(scratch.path(), DAMAGE_TOC_KEY, copy);
}

// Unknown TOC keys are rejected fail-closed by the build-time digest table before kpack_get_kernel.
TEST(TestAsmKpackLoading, AsmKpackArchiveNamesTheArchiveForAMissingTocKey)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto copy = stageGfx942Archive(scratch.path());

    const std::string missingTocKey = "fmha_v3_fwd/MI300/no_such_object.co";
    const auto message = expectGetKernelNamesArchive(scratch.path(), missingTocKey, copy);

    EXPECT_NE(message.find(missingTocKey), std::string::npos) << message;
    EXPECT_NE(message.find("unknown ASM SDPA kernel"), std::string::npos) << message;
    EXPECT_NE(message.find("SHA-256"), std::string::npos) << message;
    EXPECT_EQ(message.find("kpack_get_kernel failed"), std::string::npos) << message;
}

TEST(TestAsmKpackLoading, AsmKpackArchiveNamesTheArchiveWhenKnownTocKeyIsAbsentFromArchive)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto copy = stageGfx942Archive(scratch.path());

    std::string bytes;
    {
        std::ifstream in(copy, std::ios::binary | std::ios::ate);
        ASSERT_TRUE(in.is_open());
        const auto fileSize = static_cast<size_t>(in.tellg());
        in.seekg(0);
        bytes.resize(fileSize);
        in.read(bytes.data(), static_cast<std::streamsize>(fileSize));
    }

    const std::string target = DAMAGE_TOC_KEY;
    const auto pos = bytes.find(target);
    ASSERT_NE(pos, std::string::npos);
    // Mutate the last 'e' before ".co" to 'x' (same byte length, so MessagePack string length stays valid).
    const size_t dotCo = target.rfind(".co");
    ASSERT_NE(dotCo, std::string::npos);
    ASSERT_GT(dotCo, 0u);
    bytes[pos + dotCo - 1] = 'x';

    {
        std::ofstream out(copy, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    const auto message = expectGetKernelNamesArchive(scratch.path(), DAMAGE_TOC_KEY, copy);
    EXPECT_NE(
        message.find("kpack_get_kernel failed for tocKey='" + std::string(DAMAGE_TOC_KEY) + "'"),
        std::string::npos)
        << message;
    EXPECT_NE(message.find("KPACK_ERROR_KERNEL_NOT_FOUND"), std::string::npos) << message;
}

TEST(TestAsmKpackLoading, AsmKpackArchiveRejectsDigestMismatchAndEvictsHandle)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto copy = stageGfx942Archive(scratch.path());

    std::string bytes;
    {
        std::ifstream in(copy, std::ios::binary | std::ios::ate);
        ASSERT_TRUE(in.is_open());
        const auto fileSize = static_cast<size_t>(in.tellg());
        in.seekg(0);
        bytes.resize(fileSize);
        in.read(bytes.data(), static_cast<std::streamsize>(fileSize));
    }

    const std::string keyA = DAMAGE_TOC_KEY;
    const std::string keyB = "fmha_v3_fwd/MI308/fwd_hd128_bf16_rtne.co";
    ASSERT_EQ(keyA.size(), keyB.size());

    const auto posA = bytes.find(keyA);
    const auto posB = bytes.find(keyB);
    ASSERT_NE(posA, std::string::npos);
    ASSERT_NE(posB, std::string::npos);

    // Swap the two equal-length TOC keys in-place.
    std::memcpy(bytes.data() + posA, keyB.data(), keyB.size());
    std::memcpy(bytes.data() + posB, keyA.data(), keyA.size());

    {
        std::ofstream out(copy, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    const auto expectedMi300 = expectedAsmKernelSha256("gfx942", keyA);
    const auto expectedMi308 = expectedAsmKernelSha256("gfx942", keyB);
    ASSERT_TRUE(expectedMi300.has_value());
    ASSERT_TRUE(expectedMi308.has_value());

    AsmKpackArchive archive(scratch.path());
    try
    {
        archive.getKernel(DAMAGE_TOC_KEY, "gfx942");
        FAIL() << "Expected SHA-256 mismatch to throw";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR);
        const std::string what = e.what();
        EXPECT_NE(what.find(copy.string()), std::string::npos) << what;
        EXPECT_NE(what.find("SHA-256 mismatch"), std::string::npos) << what;
        EXPECT_NE(what.find(std::string(*expectedMi300)), std::string::npos) << what;
        EXPECT_NE(what.find(std::string(*expectedMi308)), std::string::npos) << what;
    }

    // Overwrite with intact archive; on Windows this also confirms the cached handle was evicted & closed.
    std::filesystem::copy_file(
        kpackPath("gfx942"), copy, std::filesystem::copy_options::overwrite_existing);

    const auto kernel = archive.getKernel(DAMAGE_TOC_KEY, "gfx942");
    EXPECT_NE(kernel.data, nullptr);
    EXPECT_GT(kernel.size, 0u);
}

TEST(TestAsmKpackLoading, AsmKpackArchiveCatchesCorruptMsgpackTocException)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto copy = scratch.path() / "gfx942" / "hip_kernel_provider_sdpa_gfx942.kpack";
    ASSERT_TRUE(std::filesystem::create_directories(copy.parent_path()));

    // 68-byte synthetic .kpack:
    // 16-byte header: 'K','P','A','K', LE uint32_t(1), LE uint64_t(16)
    // MessagePack 2-entry fixmap (0x82):
    //   "compression_scheme" (0xb2 + 18 bytes) -> "zstd-per-kernel" (0xaf + 15 bytes)
    //   "zstd_offset" (0xab + 11 bytes) -> "bad" (0xa3 + 3 bytes)
    const std::array<uint8_t, 68> synthetic = {
        'K',  'P',  'A',  'K',  0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x82, 0xb2, 'c',  'o',  'm',  'p',  'r',  'e',  's',  's',  'i',  'o',
        'n',  '_',  's',  'c',  'h',  'e',  'm',  'e',  0xaf, 'z',  's',  't',  'd',  '-',
        'p',  'e',  'r',  '-',  'k',  'e',  'r',  'n',  'e',  'l',  0xab, 'z',  's',  't',
        'd',  '_',  'o',  'f',  'f',  's',  'e',  't',  0xa3, 'b',  'a',  'd',
    };
    {
        std::ofstream out(copy, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(synthetic.data()),
                  static_cast<std::streamsize>(synthetic.size()));
    }

    const auto message = expectGetKernelNamesArchive(scratch.path(), DAMAGE_TOC_KEY, copy);
    EXPECT_NE(message.find("KPACK_ERROR_MSGPACK_PARSE_FAILED"), std::string::npos) << message;
}

TEST(TestAsmKpackLoading, AsmKpackArchiveRejectsSymlinkedArchiveFile)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto realArchive = scratch.path() / "outside_gfx942.kpack";
    std::filesystem::copy_file(kpackPath("gfx942"), realArchive);

    const auto archDir = scratch.path() / "root" / "gfx942";
    ASSERT_TRUE(std::filesystem::create_directories(archDir));
    const auto linkArchive = archDir / "hip_kernel_provider_sdpa_gfx942.kpack";

    std::error_code ec;
    std::filesystem::create_symlink(realArchive, linkArchive, ec);
    if(ec || !std::filesystem::exists(std::filesystem::symlink_status(linkArchive)))
    {
        GTEST_SKIP() << "create_symlink unavailable on this machine: " << ec.message();
    }
    ASSERT_TRUE(std::filesystem::is_symlink(linkArchive));

    expectGetKernelNamesArchive(scratch.path() / "root", DAMAGE_TOC_KEY, linkArchive);
}

TEST(TestAsmKpackLoading, AsmKpackArchiveRejectsSymlinkedArchDirectory)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto outsideDir = scratch.path() / "outside_gfx942";
    ASSERT_TRUE(std::filesystem::create_directories(outsideDir));
    std::filesystem::copy_file(kpackPath("gfx942"),
                               outsideDir / "hip_kernel_provider_sdpa_gfx942.kpack");

    const auto root = scratch.path() / "root";
    ASSERT_TRUE(std::filesystem::create_directories(root));
    const auto linkDir = root / "gfx942";

    std::error_code ec;
    std::filesystem::create_directory_symlink(outsideDir, linkDir, ec);
    if(ec || !std::filesystem::exists(std::filesystem::symlink_status(linkDir)))
    {
        GTEST_SKIP() << "create_directory_symlink unavailable on this machine: " << ec.message();
    }
    ASSERT_TRUE(std::filesystem::is_symlink(linkDir));

    expectGetKernelNamesArchive(
        root, DAMAGE_TOC_KEY, linkDir / "hip_kernel_provider_sdpa_gfx942.kpack");
}

TEST(TestAsmKpackLoading, AsmKpackArchiveAcceptsSymlinkAboveArchiveRoot)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto realRoot = scratch.path() / "real_root";
    stageGfx942Archive(realRoot);

    const auto linkRoot = scratch.path() / "link_root";
    std::error_code ec;
    std::filesystem::create_directory_symlink(realRoot, linkRoot, ec);
    if(ec || !std::filesystem::exists(std::filesystem::symlink_status(linkRoot)))
    {
        GTEST_SKIP() << "create_directory_symlink unavailable on this machine: " << ec.message();
    }

    AsmKpackArchive archive(linkRoot);
    const auto kernel = archive.getKernel(DAMAGE_TOC_KEY, "gfx942");
    EXPECT_NE(kernel.data, nullptr);
    EXPECT_GT(kernel.size, 0u);
}

#ifdef _WIN32
TEST(TestAsmKpackLoading, AsmKpackArchiveAcceptsJunctionAboveArchiveRoot)
{
    if(!std::filesystem::exists(kpackPath("gfx942")))
    {
        GTEST_SKIP() << "gfx942 archive not found at " << kpackPath("gfx942");
    }
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("asmkpack");
    const auto realRoot = scratch.path() / "real_root";
    stageGfx942Archive(realRoot);

    const auto junctionRoot = scratch.path() / "junction_root";
    const std::string command
        = "mklink /J \"" + junctionRoot.string() + "\" \"" + realRoot.string() + "\" >nul 2>&1";
    if(std::system(command.c_str()) != 0)
    {
        GTEST_SKIP() << "mklink /J failed on this machine";
    }

    AsmKpackArchive archive(junctionRoot);
    const auto kernel = archive.getKernel(DAMAGE_TOC_KEY, "gfx942");
    EXPECT_NE(kernel.data, nullptr);
    EXPECT_GT(kernel.size, 0u);
}
#endif // _WIN32

TEST(TestAsmKpackLoading, LoadKernelModuleFromMemoryRejectsMalformedImagesBeforeDriver)
{
    EXPECT_FALSE(loadKernelModuleFromMemory(nullptr, 0, "dummy", 0).has_value());

    const std::array<uint8_t, 256> garbage = {};
    std::array<uint8_t, 256> nonElf = garbage;
    nonElf.fill(0xAB);
    EXPECT_FALSE(loadKernelModuleFromMemory(nonElf.data(), nonElf.size(), "dummy", 0).has_value());

    // 64-byte ELF64 header with e_phoff=64, e_phentsize=56, e_phnum=1 (OOB program header table)
    std::array<uint8_t, 64> oobElf = {};
    oobElf[0] = 0x7F;
    oobElf[1] = 'E';
    oobElf[2] = 'L';
    oobElf[3] = 'F';
    oobElf[4] = 2; // ELFCLASS64
    oobElf[5] = 1; // ELFDATA2LSB
    oobElf[6] = 1; // EV_CURRENT
    oobElf[32] = 64; // e_phoff = 64
    oobElf[54] = 56; // e_phentsize = 56
    oobElf[56] = 1; // e_phnum = 1
    EXPECT_FALSE(loadKernelModuleFromMemory(oobElf.data(), oobElf.size(), "dummy", 0).has_value());
}

// =============================================================================
// Forward launch limits: the generated table against HIP, for the current device
// =============================================================================
//
// isApplicable declines a kernel whose max_flat_workgroup_size in the generated
// table is below the block the plan launches with. This loads every forward
// kernel the table offers for this device (both gfx942 builds) and checks the
// recorded limit against the one HIP enforces, and that the row can launch.

TEST(TestGpuSdpaFwdLaunchLimits, TableMatchesKernelMaxThreadsPerBlock)
{
    SKIP_IF_NO_DEVICES();

    const auto arch = hip_kernel_provider_common::getDeviceString(nullptr);
    const auto path = kpackPath(arch);
    if(!std::filesystem::exists(path))
    {
        GTEST_SKIP() << "No kpack archive for " << arch << " at " << path;
    }

    kpack_archive_t rawArchive = nullptr;
    ASSERT_EQ(kpack_open(path.c_str(), &rawArchive), KPACK_SUCCESS) << path;
    const auto archive
        = std::unique_ptr<std::remove_pointer_t<kpack_archive_t>, decltype(&kpack_close)>(
            rawArchive, &kpack_close);

    const auto rows = getFwdLaunchLimitRows(arch);
    for(const auto& row : rows)
    {
        SCOPED_TRACE("kernel=" + row.knlName);

        // The table records the smallest limit among the builds a row resolves to.
        int smallestLimit = std::numeric_limits<int>::max();
        for(const auto& tocKey : row.tocKeys)
        {
            SCOPED_TRACE("tocKey=" + tocKey);

            void* rawData = nullptr;
            size_t size = 0;
            ASSERT_EQ(
                kpack_get_kernel(archive.get(), tocKey.c_str(), arch.c_str(), &rawData, &size),
                KPACK_SUCCESS);
            const auto data
                = std::unique_ptr<void, decltype(&kpack_free_kernel)>(rawData, &kpack_free_kernel);

            const auto kernel
                = loadKernelModuleFromMemory(data.get(),
                                             size,
                                             row.knlName.c_str(),
                                             hip_kernel_provider::device::currentDeviceOrdinal());
            ASSERT_TRUE(kernel.has_value());

            int maxThreads = 0;
            ASSERT_EQ(hipFuncGetAttribute(&maxThreads,
                                          HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                          kernel->function()),
                      hipSuccess);
            smallestLimit = std::min(smallestLimit, maxThreads);
        }

        EXPECT_EQ(row.maxFlatWorkgroupSize, smallestLimit);
        EXPECT_LE(row.blockDimX, static_cast<unsigned int>(row.maxFlatWorkgroupSize));
    }

    if(rows.empty())
    {
        GTEST_SKIP() << "No forward config rows for " << arch;
    }
}

} // namespace
} // namespace asm_sdpa_engine::asm_kernels
