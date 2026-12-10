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
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "AsmSdpaTestSupport.hpp"
#include "asm_fmha_v3_bwd_configs.hpp"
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

/// Return the directory containing the per-arch kpack archives. Prefers the
/// build-tree path; falls back to an exe-relative installed layout path so that
/// TheRock CI (which runs from an install prefix) can locate the archives too.
std::string kpackDir()
{
    // Build-tree path (works for local developer builds)
    if(std::error_code ec; std::filesystem::is_directory(ASM_KPACK_TEST_DIR, ec))
    {
        return ASM_KPACK_TEST_DIR;
    }
    // Installed layout: resolve relative to the test executable
    //   <prefix>/bin/<exe> → <prefix>/<ASM_KPACK_INSTALL_DIR>
    if(const std::string_view installDir{ASM_KPACK_INSTALL_DIR}; !installDir.empty())
    {
        const auto candidate = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / ".."
                               / std::string(installDir);
        std::error_code ec;
        if(std::filesystem::is_directory(candidate, ec))
        {
            return candidate.string();
        }
    }
    // Return build-tree path so the assertion reports the expected location
    return ASM_KPACK_TEST_DIR;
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
            else if(std::string_view(static_cast<const char*>(data), size).find(entry.knlName)
                    == std::string_view::npos)
            {
                ADD_FAILURE() << "'" << entry.tocKey << "' does not define " << entry.knlName;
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

// The only case that reaches getKernel's own throw: the damage cases fail in kpack_open.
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

    // kpack_open also throws naming the archive, so pin the failure to getKernel's own throw.
    EXPECT_NE(message.find("kpack_get_kernel failed for tocKey='" + missingTocKey + "'"),
              std::string::npos)
        << message;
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
