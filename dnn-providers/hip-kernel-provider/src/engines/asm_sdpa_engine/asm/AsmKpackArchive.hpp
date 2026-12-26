// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
//
// Per-arch kpack archive handles under one archive root. The engine uses the
// process-level instance() rooted at the plugin's arch_content/asm_sdpa; tests
// may construct their own on another root.
//
// Lazily opens a .kpack archive on first request for a given arch, caches the
// handle for the object's lifetime, and closes all handles in the destructor.
// Thread-safe: the mutex guards archive open; kpack_get_kernel is documented
// as thread-safe on the same handle.

#pragma once

#include "PluginModuleDir.hpp"
#include "asm_sdpa_kpack_digests.hpp"
#include "compilation/CodeObjectValidation.hpp"
#include "compilation/KpackArchive.hpp"
#include "utilities/Digest.hpp"

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
namespace asm_sdpa_engine::asm_kernels
{

class AsmKpackArchive
{
public:
    static AsmKpackArchive& instance()
    {
        static AsmKpackArchive s_singleton(currentPluginDirectory() / "arch_content" / "asm_sdpa");
        return s_singleton;
    }

    /// Serves the archives under @p archiveRoot, laid out <archiveRoot>/<arch>/<name>.kpack.
    explicit AsmKpackArchive(std::filesystem::path archiveRoot)
        : _archiveRoot(std::move(archiveRoot))
    {
    }

    ~AsmKpackArchive() = default;

    static bool isValidArch(std::string_view arch) noexcept
    {
        if(arch.empty() || arch == "." || arch == "..")
        {
            return false;
        }
        return std::all_of(arch.begin(), arch.end(), [](char c) {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')
                   || c == '_' || c == '-';
        });
    }

    /// The archive file this instance opens for @p arch.
    std::filesystem::path archivePath(const std::string& arch) const
    {
        return _archiveRoot / arch / ("hip_kernel_provider_sdpa_" + arch + ".kpack");
    }

    /// RAII wrapper for kernel bytes extracted from a kpack archive.
    /// Wraps KpackCodeObject with raw data/size fields for callers.
    struct KernelData
    {
        const void* data = nullptr;
        size_t size = 0;

        KernelData() = default;
        explicit KernelData(hip_kernel_provider::compilation::KpackCodeObject owned)
            : data(owned.data())
            , size(owned.size())
            , _owned(std::move(owned))
        {
        }

        ~KernelData() = default;

        KernelData(KernelData&& other) noexcept
            : _owned(std::move(other._owned))
        {
            data = _owned.data();
            size = _owned.size();
            other.data = nullptr;
            other.size = 0;
        }

        KernelData& operator=(KernelData&& other) noexcept
        {
            if(this != &other)
            {
                _owned = std::move(other._owned);
                data = _owned.data();
                size = _owned.size();
                other.data = nullptr;
                other.size = 0;
            }
            return *this;
        }

        KernelData(const KernelData&) = delete;
        KernelData& operator=(const KernelData&) = delete;

    private:
        hip_kernel_provider::compilation::KpackCodeObject _owned;
    };

    /// Extract kernel bytes from the archive for a given TOC key and arch.
    KernelData getKernel(const std::string& tocKey, const std::string& arch)
    {
        if(!isValidArch(arch))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                           "invalid kpack architecture name '"
                                                               + arch + "'");
        }

        const auto expectedSha256 = expectedAsmKernelSha256(arch, tocKey);
        if(!expectedSha256.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "unknown ASM SDPA kernel tocKey='" + tocKey + "' arch='" + arch + "' archive='"
                    + archivePath(arch).string() + "' (no build-time SHA-256 digest)");
        }

        const auto archive = getOrOpenArchive(arch);

        hip_kernel_provider::compilation::KpackCodeObject codeObject;
        hip_kernel_provider::compilation::KpackError error;
        if(!archive->codeObject(tocKey, arch, codeObject, error))
        {
            if(error.stage != hip_kernel_provider::compilation::KpackLoadStage::ENTRY_LOOKUP)
            {
                evictArchive(arch, archive);
            }
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "kpack_get_kernel failed for tocKey='" + tocKey + "' arch='" + arch + "' archive='"
                    + archivePath(arch).string() + "' (" + error.codeName
                    + ", error=" + std::to_string(error.code) + ")");
        }

        const auto validation = hip_kernel_provider::compilation::validateCodeObjectBounds(
            codeObject.data(), codeObject.size());
        if(!validation.valid)
        {
            evictArchive(arch, archive);
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "invalid code object for tocKey='" + tocKey + "' arch='" + arch + "' archive='"
                    + archivePath(arch).string() + "': " + validation.reason);
        }

        const auto actualSha256
            = hip_kernel_provider::utilities::sha256Hex(codeObject.data(), codeObject.size());
        if(actualSha256 != *expectedSha256)
        {
            evictArchive(arch, archive);
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "SHA-256 mismatch for tocKey='" + tocKey + "' arch='" + arch + "' archive='"
                    + archivePath(arch).string() + "': got " + actualSha256 + ", expected "
                    + std::string(*expectedSha256));
        }

        return KernelData{std::move(codeObject)};
    }

    AsmKpackArchive(const AsmKpackArchive&) = delete;
    AsmKpackArchive& operator=(const AsmKpackArchive&) = delete;
    AsmKpackArchive(AsmKpackArchive&&) = delete;
    AsmKpackArchive& operator=(AsmKpackArchive&&) = delete;

private:
    std::shared_ptr<const hip_kernel_provider::compilation::KpackArchive>
        getOrOpenArchive(const std::string& arch)
    {
        const std::lock_guard<std::mutex> lock(_mutex);

        const auto it = _archives.find(arch);
        if(it != _archives.end())
        {
            return it->second;
        }

        if(!isValidArch(arch))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                           "invalid kpack architecture name '"
                                                               + arch + "'");
        }

        const auto kpackPath = archivePath(arch);

        std::error_code ec;
        const auto canonicalRoot = std::filesystem::canonical(_archiveRoot, ec);
        if(ec)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "kpack_open failed for '" + kpackPath.string()
                    + "' (archive root invalid: " + ec.message() + ")");
        }

        const auto archDir = canonicalRoot / arch;
        const auto archStatus = std::filesystem::symlink_status(archDir, ec);
        if(ec || archStatus.type() != std::filesystem::file_type::directory)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "kpack_open failed for '" + kpackPath.string()
                    + "' (architecture directory is not a regular directory)");
        }

        const auto canonicalKpackPath = archDir / ("hip_kernel_provider_sdpa_" + arch + ".kpack");
        const auto fileStatus = std::filesystem::symlink_status(canonicalKpackPath, ec);
        if(ec || fileStatus.type() != std::filesystem::file_type::regular)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "kpack_open failed for '" + kpackPath.string()
                    + "' (archive path is not a regular file)");
        }

        auto archive = std::make_shared<hip_kernel_provider::compilation::KpackArchive>();
        hip_kernel_provider::compilation::KpackError error;
        if(!archive->open(canonicalKpackPath, error))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "kpack_open failed for '" + kpackPath.string() + "' (" + error.codeName
                    + ", error=" + std::to_string(error.code) + ")");
        }

        HIPDNN_PLUGIN_LOG_INFO("Opened kpack archive: " << kpackPath.string());
        _archives[arch] = archive;
        return archive;
    }

    void evictArchive(
        const std::string& arch,
        const std::shared_ptr<const hip_kernel_provider::compilation::KpackArchive>& archive)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _archives.find(arch);
        if(it != _archives.end() && it->second == archive)
        {
            _archives.erase(it);
        }
    }

    std::filesystem::path _archiveRoot;
    std::mutex _mutex;
    std::unordered_map<std::string,
                       std::shared_ptr<const hip_kernel_provider::compilation::KpackArchive>>
        _archives;
};

} // namespace asm_sdpa_engine::asm_kernels
