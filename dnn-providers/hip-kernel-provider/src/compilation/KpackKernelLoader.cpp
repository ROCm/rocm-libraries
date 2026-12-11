// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "KpackKernelLoader.hpp"

#include "KpackProgram.hpp"

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include <utility>

namespace hip_kernel_provider::compilation
{

namespace
{

/// Runs @p loadFn, turning a KpackModuleLoadFailure into a HipdnnPluginException that names
/// the descriptor and the symbol.
template <typename LoadFn>
auto loadNamingCaller(LoadFn&& loadFn,
                      const std::string& archivePath,
                      const std::string& tocKey,
                      const std::string& symbol,
                      const std::string& descriptorLabel)
{
    try
    {
        auto loaded = std::forward<LoadFn>(loadFn)();
        if(!loaded.module)
        {
            // Unreachable via KpackModuleCache, which throws rather than returning null.
            // Kept so a future loader that returns falsy cannot produce a null dereference
            // in KpackProgram instead of a message.
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "kpack kernel source for " + descriptorLabel + ", symbol '" + symbol
                    + "': no module was produced for toc_key '" + tocKey + "' from archive '"
                    + archivePath + "'");
        }
        return loaded;
    }
    catch(const KpackModuleLoadFailure& failure)
    {
        // The cache knows the stage and what went wrong; only this layer knows who
        // asked. Prefixing here is what lets every message name the descriptor and the
        // symbol without either entering the key.
        //
        // A digest mismatch is the one stage that indicts the authored data rather than
        // this machine: the descriptor's declared sha256 does not describe the bytes the
        // archive holds. Every other stage is a fault of the environment.
        const auto status = failure.stage() == KpackLoadStage::DIGEST_MISMATCH
                                ? HIPDNN_PLUGIN_STATUS_INVALID_VALUE
                                : HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;
        throw hipdnn_plugin_sdk::HipdnnPluginException(status,
                                                       "kpack kernel source for " + descriptorLabel
                                                           + ", symbol '" + symbol
                                                           + "': " + failure.what());
    }
}

} // namespace

std::unique_ptr<ICompiledProgram> KpackKernelLoader::load(const std::filesystem::path& archive,
                                                          const std::string& tocKey,
                                                          const std::string& deviceArch,
                                                          int deviceOrdinal,
                                                          const std::string& symbol,
                                                          const std::string& expectedSha256,
                                                          const std::string& descriptorLabel) const
{
    const std::string archivePath = archive.string();
    // The cache key is (archivePath, tocKey, deviceArch, deviceOrdinal, expectedSha256).
    // `symbol` is deliberately absent: kernels differing only by entry point name the same
    // blob and must share one hipModule_t. It is used for the message only.
    auto loaded = loadNamingCaller(
        [&] {
            return VerifiedKpackModule{
                _moduleCache.getOrLoad(
                    archivePath, tocKey, deviceArch, deviceOrdinal, expectedSha256),
                {}};
        },
        archivePath,
        tocKey,
        symbol,
        descriptorLabel);
    return std::make_unique<KpackProgram>(std::move(loaded.module), descriptorLabel);
}

KpackKernelLoader::LoadedWithCodeObject
    KpackKernelLoader::loadWithCodeObject(const std::filesystem::path& archive,
                                          const std::string& tocKey,
                                          const std::string& deviceArch,
                                          int deviceOrdinal,
                                          const std::string& symbol,
                                          const std::string& expectedSha256,
                                          const std::string& descriptorLabel) const
{
    const std::string archivePath = archive.string();
    auto loaded = loadNamingCaller(
        [&] {
            return _moduleCache.getOrLoadWithCodeObject(
                archivePath, tocKey, deviceArch, deviceOrdinal, expectedSha256);
        },
        archivePath,
        tocKey,
        symbol,
        descriptorLabel);
    return LoadedWithCodeObject{
        std::make_unique<KpackProgram>(std::move(loaded.module), descriptorLabel),
        std::move(loaded.codeObject)};
}

} // namespace hip_kernel_provider::compilation

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
