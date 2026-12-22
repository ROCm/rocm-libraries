// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <exception>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>

namespace asm_sdpa_engine
{

/**
 * @brief The UHDs among @p ids that @p roots define, keyed, settled and refused exactly as
 * loadDescriptorCatalog(@p roots) keys, settles and refuses them, without parsing the rest of
 * the tree.
 *
 * The ASM SDPA engine has no UED, so the lazy descriptor catalog never resolves its L1 models.
 * This reads them on its own. Per root, in order, it lists the descriptor files as the eager
 * walk does, reads only the leading `version` and `id` of each `*.uhd.json`, fully parses only
 * the files whose id is in @p ids through the eager parse and insertCatalogEntry, and then
 * settles the root. So identical copies collapse, differing copies in one root poison the id,
 * a later root cannot redefine a settled id, and a file that fails to parse leaves the next
 * candidate standing. A file whose full parse names another `version` or `id` than its
 * leading keys (a key repeated after them) fails as one that fails to parse, as it does in
 * LazyDescriptorCatalog.
 *
 * Only `heuristics` is filled. A malformed file is logged at ERROR and skipped, as the eager
 * walk skips it.
 */
inline hipdnn_plugin_sdk::ingestor::DescriptorCatalog
    declaredUhdCatalog(const std::vector<std::filesystem::path>& roots,
                       const std::vector<hipdnn_plugin_sdk::ingestor::DescriptorId>& ids)
{
    namespace ingestor = hipdnn_plugin_sdk::ingestor;
    namespace detail = hipdnn_plugin_sdk::ingestor::detail;

    const std::set<ingestor::DescriptorId> declared(ids.begin(), ids.end());
    ingestor::DescriptorCatalog catalog;
    for(const auto& root : roots)
    {
        for(const auto& [path, type] : detail::descriptorFilesUnder(root))
        {
            if(type->suffix != detail::SUFFIX_UHD)
            {
                continue;
            }
            // Logs and returns nullopt for a file that cannot be read or parsed.
            const auto header = detail::readDescriptorHeader(path, *type);
            if(!header)
            {
                continue;
            }
            const std::string where = path.string();
            std::string version;
            ingestor::DescriptorId id{};
            try
            {
                // The descriptor index's gate (detail::indexDescriptorFile): the eager walk
                // refuses a file that fails it, so it is never a candidate.
                detail::requireObject(*header, "the document root");
                if(!detail::versionIsSupported(*header, type->major, type->minor, where))
                {
                    continue;
                }
                version = header->at("version").get<std::string>();
                id = detail::requireId(*header, "id", where);
            }
            catch(const std::exception& formatError)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: " << path
                                                              << " is not a valid descriptor: "
                                                              << formatError.what());
                continue;
            }
            if(declared.count(id) == 0)
            {
                continue;
            }
            detail::loadDescriptorFile(
                path,
                *type,
                catalog,
                detail::prefixAgreement(path, std::move(version), id, std::nullopt, std::nullopt));
        }
        detail::settleCatalog(catalog, root);
    }
    return catalog;
}

} // namespace asm_sdpa_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
