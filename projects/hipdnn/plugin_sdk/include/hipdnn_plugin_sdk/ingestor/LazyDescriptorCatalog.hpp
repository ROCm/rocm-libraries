// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/UhdParser.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/detail/TopLevelArraySax.hpp>

/**
 * @file LazyDescriptorCatalog.hpp
 * @brief Lazy descriptor loading (RFC 0028 § 3): the UED stage at plugin load, the descriptor
 * index at the first completion of any engine, and per-engine completion.
 *
 * Three tiers, each reading only what it needs. The public surface is UedRecord,
 * CompletedEngine and LazyDescriptorCatalog; the tier entry points and the types they produce
 * live in `detail`:
 *
 *  - **Tier 0, the UED stage** (detail::loadUedStage): reads every `*.ued.json` and opens no
 *    other descriptor. It applies the UED-level rules the eager resolver applies, through the
 *    same functions: the `HIPDNN_DISABLE_ENGINES` filter, the conflict and name-collision drops,
 *    the `graph_match` pre-flight, the foreign engine-id collision and name registration.
 *  - **Tier 1, the descriptor index** (detail::buildDescriptorIndex): a prefix read of every
 *    non-UED file, streamed from the file and stopped once it has the leading keys the index
 *    needs: `version` and `id`; a standalone kernel's `arch`; a KDP's `engine`, and its
 *    `arch`, `name`, `matchers`, `dispatch` and `slot` when they precede `kernelDescriptors`.
 *    A file whose prefix cannot decide those keys (a KDP with `version`, `id` or `engine`
 *    after its kernels, a repeated key, a document that ends first) is read whole. Each file
 *    is filed under the key the eager catalog gives it, every candidate of a key kept in walk
 *    order; a KDP with no `arch` in its prefix is filed under its id and engine, and its
 *    (id, arch) key is left to Tier 2. Candidates that collide on a key are not parsed or
 *    compared here. Built once, at the first completion of any engine, which also runs the
 *    one whole-tree diagnostic, the orphan-pack check, and logs one INFO summary line: the
 *    non-UED files the index read and the time the build took (RFC 0028 § 4). The
 *    unreferenced-standalone-kernel diagnostic needs every pack's kernels, so it stays on the
 *    eager path (loadValidatedDescriptorSets) only.
 *  - **Tier 2, completion** (LazyDescriptorCatalog::complete): resolves one engine's own keys
 *    by replaying the eager walk over each key's candidates in root order, through the eager
 *    parse and insertCatalogEntry's settle, refuse and poison. A candidate whose full parse
 *    fails, or disagrees with a key the index took from its prefix, inserts nothing, so the
 *    next candidate stands. A pack filed without `arch` gets its key from this full parse.
 *    Completion then runs the eager resolver's per-engine stage and per-set validation on
 *    what it found, so the engine declines exactly where the eager load drops it (a missing,
 *    conflicted or knob-incompatible KMD, no loadable pack, a failed validation), and a UHD
 *    reference failure disables only that role, as it does eagerly.
 *
 * Everything here is host work: no device or pinned host memory, no code object load, no
 * synchronization (RFC 0028 § 3.3). The eager API (loadDescriptorCatalog,
 * loadValidatedDescriptorSets) is unchanged and stays the entry point for tools.
 */
namespace hipdnn_plugin_sdk::ingestor
{

/// What the UED stage keeps for one advertised engine (RFC 0028 § 3.1).
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
struct UedRecord
{
    DescriptorId id{}; ///< the UED's UUID
    std::string name;
    int64_t engineId = 0; ///< engineNameToId(name), the id the provider advertises
    hipdnn_data_sdk::utilities::Version sdkVersion{K_ENGINE_PLUGIN_API_VERSION_BASELINE};
    std::vector<std::string> operations; ///< empty when the UED has no `operations` key
    /// The UED's `operations_match`; ANY when the key is absent.
    ///
    /// Introduced in hipdnn_plugin_sdk 1.3.0.
    OperationsMatch operationsMatch = OperationsMatch::ANY;
    std::filesystem::path path; ///< the file the settled definition came from
};

namespace detail
{

/// Tier 0's output: what the UED stage produced. LazyDescriptorCatalog holds it for its
/// lifetime.
struct UedStage
{
    /// Every engine that passed the UED stage, in ascending UUID order (the order
    /// resolveDescriptorSets walks).
    std::vector<UedRecord> records;
    /// Every UED the stage parsed, the dropped and disabled ones included, as the eager
    /// catalog holds them: the orphan-pack check counts all of them as defined.
    DescriptorMap<EngineDescriptor> engines;
};

/// One candidate file of a descriptor key: the root it was found under (index into the
/// root list), its path, and the leading keys completion checks its full parse against.
struct IndexedFile
{
    size_t root = 0;
    std::filesystem::path path;
    size_t order = 0; ///< the file's position in the eager walk over every root
    std::string version; ///< `version` as the prefix read took it
};

/// A KDP candidate, with what its header names.
struct IndexedPack
{
    size_t root = 0;
    std::filesystem::path path;
    size_t order = 0; ///< the file's position in the eager walk over every root
    std::string version; ///< `version` as the prefix read took it
    DescriptorId engine{};
    /// The pack's `arch` as authored. Generic targets stay unresolved, so a per-architecture
    /// loader can apply the loader's generic-target resolution to it. Empty for a pack in
    /// DescriptorIndex::archDeferredPacks, whose `arch` is not known until a full parse.
    std::vector<std::string> arch;
    std::string name; ///< empty when the prefix read did not reach `name`
};

/// Tier 1's output (RFC 0028 § 3.2): every non-UED descriptor file, keyed as the eager catalog
/// keys it, with its candidates in root order and, within a root, in the order the eager walk
/// reads them. LazyDescriptorCatalog builds it once and files arch-deferred packs into it at
/// completion.
struct DescriptorIndex
{
    std::vector<std::filesystem::path> roots;
    /// Every non-UED descriptor file the build read, the ones it logged and left out included:
    /// the non-UED file count under @c roots.
    size_t files = 0;
    std::map<DescriptorId, std::vector<IndexedFile>> schemas;
    std::map<DescriptorId, std::vector<IndexedFile>> heuristics;
    std::map<DescriptorId, std::vector<IndexedFile>> matchers;
    std::map<DescriptorId, std::vector<IndexedFile>> dispatches;
    /// Packs whose prefix holds `arch`, by (id, sorted arch).
    std::map<ArchKey, std::vector<IndexedPack>> packs;
    /// Packs whose prefix holds no `arch` (it follows their kernels, or the pack has none), by
    /// pack id, in walk order. Their (id, arch) key is known only from a full parse, which
    /// LazyDescriptorCatalog runs at completion and then files the pack under @c packs.
    std::map<DescriptorId, std::vector<IndexedPack>> archDeferredPacks;
    std::map<ArchKey, std::vector<IndexedFile>> kernels;
    /// Engine UUID to the keys of the packs in @c packs whose header names it: the
    /// (engine, arch) seam.
    std::map<DescriptorId, std::set<ArchKey>> enginePacks;
    /// Engine UUID to the ids of the packs in @c archDeferredPacks whose prefix names it.
    std::map<DescriptorId, std::set<DescriptorId>> engineArchDeferredPacks;
};

/// The FILE_TYPES row for @p suffix.
inline const FileType& fileTypeForSuffix(std::string_view suffix)
{
    for(const auto& row : FILE_TYPES)
    {
        if(row.suffix == suffix)
        {
            return row;
        }
    }
    throw std::logic_error("no descriptor file type for suffix " + std::string(suffix));
}

/// The leading keys a prefix read takes from each type. A KDP's first three
/// (PREFIX_PACK_REQUIRED) are required before `kernelDescriptors`; the rest are taken when
/// they precede the kernels. A header-only read requires the first seven
/// (PREFIX_PACK_HEADER), every header key but `slot`, so it keys and builds the pack header
/// as a full parse does.
inline constexpr std::array<std::string_view, 2> PREFIX_ID_KEYS{"version", "id"};
inline constexpr std::array<std::string_view, 3> PREFIX_KERNEL_KEYS{"version", "id", "arch"};
inline constexpr std::array<std::string_view, 8> PREFIX_PACK_KEYS{
    "version", "id", "engine", "arch", "name", "matchers", "dispatch", "slot"};
inline constexpr size_t PREFIX_PACK_REQUIRED = 3;
inline constexpr size_t PREFIX_PACK_HEADER = 7;

/// How a prefix read ended.
enum class PrefixOutcome
{
    /// Still reading; at the end of a parse this means the document ended first.
    READING,
    /// Every key the read needs was taken before the rest of the document.
    COMPLETE,
    /// The prefix cannot decide the header: a wanted key repeats, the root is not an object, a
    /// KDP reached `kernelDescriptors` before a required key, or the document ended. The file
    /// is read whole instead.
    NEEDS_FULL_READ,
};

/**
 * @brief SAX consumer for a prefix read (RFC 0028 § 3.2): builds the wanted top-level keys of a
 * descriptor into @p header and stops as soon as it has them.
 *
 * A KDP stops at its first `kernelDescriptors`, so no kernel is parsed: complete when every
 * required header key came first, otherwise the file is read whole (the loader's two-pass
 * scan). @p maxDepth and @p maxEvents, when non-zero, are the bounds the full reader of the
 * type applies (the UHD reader's), checked the way it checks them.
 */
class PrefixSax final
{
public:
    PrefixSax(nlohmann::json& header,
              const std::string_view* wanted,
              size_t wantedCount,
              size_t requiredCount,
              bool pack,
              size_t maxDepth,
              size_t maxEvents,
              const std::string& where)
        : _header(header)
        , _wanted(wanted)
        , _wantedCount(wantedCount)
        , _requiredCount(requiredCount)
        , _pack(pack)
        , _maxDepth(maxDepth)
        , _maxEvents(maxEvents)
        , _where(where)
        , _seen(wantedCount, false)
    {
    }

    PrefixOutcome outcome() const
    {
        return _outcome;
    }

    // NOLINTBEGIN(readability-identifier-naming) - nlohmann's SAX interface names these
    bool null()
    {
        return scalar(nullptr);
    }
    bool boolean(bool value)
    {
        return scalar(value);
    }
    bool number_integer(nlohmann::json::number_integer_t value)
    {
        return scalar(value);
    }
    bool number_unsigned(nlohmann::json::number_unsigned_t value)
    {
        return scalar(value);
    }
    bool number_float(nlohmann::json::number_float_t value,
                      const nlohmann::json::string_t& /*text*/)
    {
        return scalar(value);
    }
    bool string(nlohmann::json::string_t& value)
    {
        return scalar(std::move(value));
    }
    bool binary(nlohmann::json::binary_t& value)
    {
        return scalar(nlohmann::json::binary(value));
    }
    bool start_object(std::size_t /*elements*/)
    {
        return startContainer(true);
    }
    bool start_array(std::size_t /*elements*/)
    {
        return startContainer(false);
    }
    bool end_object()
    {
        return endContainer();
    }
    bool end_array()
    {
        return endContainer();
    }
    bool key(nlohmann::json::string_t& name)
    {
        bound();
        if(_capturing)
        {
            _builder->key(name);
            return true;
        }
        if(_depth != 1)
        {
            return true;
        }
        if(_pack && name == "kernelDescriptors")
        {
            _outcome
                = seen(_requiredCount) ? PrefixOutcome::COMPLETE : PrefixOutcome::NEEDS_FULL_READ;
            return false;
        }
        _pending = -1;
        for(size_t i = 0; i < _wantedCount; ++i)
        {
            if(_wanted[i] == name)
            {
                if(_seen[i])
                {
                    _outcome = PrefixOutcome::NEEDS_FULL_READ;
                    return false;
                }
                _pending = static_cast<int>(i);
            }
        }
        return true;
    }
    /// Rethrows what nlohmann reports, as its DOM parser does.
    template <typename Exception>
    static bool parse_error(std::size_t /*position*/,
                            const std::string& /*lastToken*/,
                            const Exception& error)
    {
        throw error;
    }
    // NOLINTEND(readability-identifier-naming)

private:
    /// The full reader's bounds: an event deeper than @c _maxDepth open containers, or more
    /// than @c _maxEvents events, fails the file.
    void bound()
    {
        if((_maxEvents != 0 && ++_events > _maxEvents) || (_maxDepth != 0 && _depth > _maxDepth))
        {
            fail("descriptor exceeds depth or node bound: " + _where);
        }
    }

    /// Whether the first @p count wanted keys have all been taken.
    bool seen(size_t count) const
    {
        const auto end = _seen.begin() + static_cast<std::ptrdiff_t>(count);
        return std::find(_seen.begin(), end, false) == end;
    }

    /// Stores a finished wanted value; false once every wanted key is in hand.
    bool store(nlohmann::json value)
    {
        const auto index = static_cast<size_t>(_pending);
        _header[std::string(_wanted[index])] = std::move(value);
        _seen[index] = true;
        _pending = -1;
        if(seen(_wantedCount))
        {
            _outcome = PrefixOutcome::COMPLETE;
            return false;
        }
        return true;
    }

    bool startContainer(bool object)
    {
        bound();
        if(_depth == 0)
        {
            if(!object)
            {
                _outcome = PrefixOutcome::NEEDS_FULL_READ;
                return false;
            }
            _depth = 1;
            return true;
        }
        if(!_capturing && _depth == 1 && _pending >= 0)
        {
            _value = nlohmann::json();
            _builder.emplace(_value);
            _capturing = true;
        }
        if(_capturing)
        {
            if(object)
            {
                _builder->startObject();
            }
            else
            {
                _builder->startArray();
            }
        }
        ++_depth;
        return true;
    }

    bool endContainer()
    {
        --_depth;
        if(!_capturing)
        {
            return true;
        }
        _builder->end();
        if(_builder->depth() != 0)
        {
            return true;
        }
        _capturing = false;
        _builder.reset();
        return store(std::move(_value));
    }

    template <typename Value>
    bool scalar(Value&& value)
    {
        bound();
        if(_depth == 0)
        {
            _outcome = PrefixOutcome::NEEDS_FULL_READ;
            return false;
        }
        if(_capturing)
        {
            _builder->value(nlohmann::json(std::forward<Value>(value)));
            return true;
        }
        if(_depth == 1 && _pending >= 0)
        {
            return store(nlohmann::json(std::forward<Value>(value)));
        }
        return true;
    }

    nlohmann::json& _header;
    const std::string_view* _wanted;
    size_t _wantedCount;
    size_t _requiredCount;
    bool _pack;
    size_t _maxDepth;
    size_t _maxEvents;
    const std::string& _where;
    std::vector<bool> _seen;
    size_t _depth = 0;
    size_t _events = 0;
    int _pending = -1;
    bool _capturing = false;
    nlohmann::json _value;
    std::optional<JsonBuilder> _builder;
    PrefixOutcome _outcome = PrefixOutcome::READING;
};

/// The whole text of @p path, in one read sized up front, as the eager walk reads a KDP.
inline std::string readDescriptorText(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if(!file.is_open())
    {
        fail("failed to open " + path.string());
    }
    std::string text;
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    if(size > 0)
    {
        text.resize(static_cast<size_t>(size));
        file.seekg(0, std::ios::beg);
        file.read(text.data(), static_cast<std::streamsize>(size));
        text.resize(static_cast<size_t>(file.gcount()));
    }
    return text;
}

/// @p path's document as the eager walk reads it; a KDP's kernel arrays are left empty.
inline nlohmann::json readWholeHeader(const std::filesystem::path& path, const FileType& type)
{
    if(type.suffix == SUFFIX_KDP)
    {
        const auto text = readDescriptorText(path);
        nlohmann::json header;
        PackScan scan;
        scanKernelDescriptorPack(text, header, scan, path.string(), type.major, type.minor);
        return header;
    }
    if(type.suffix == SUFFIX_UHD)
    {
        return uhd::readUhdDocument(path);
    }
    std::ifstream file(path, std::ios::binary);
    if(!file.is_open())
    {
        fail("failed to open " + path.string());
    }
    return parseDescriptorDocument(file, path.string());
}

/**
 * @brief The leading keys of @p path (RFC 0028 § 3.2), or nullopt with an ERROR when the file
 * cannot be read or parsed.
 *
 * Streams the file into the prefix read. A prefix read that cannot decide the header reads the
 * file whole. A KDP needs its first @p packRequired PREFIX_PACK_KEYS before its kernels. A UHD
 * keeps the UHD reader's size, depth and node bounds; @p uhdMaxBytes is the size bound, the UHD
 * reader's own unless a test lowers it.
 */
inline std::optional<nlohmann::json>
    readDescriptorHeader(const std::filesystem::path& path,
                         const FileType& type,
                         size_t packRequired = PREFIX_PACK_REQUIRED,
                         size_t uhdMaxBytes = uhd::parser_detail::MAX_DOCUMENT_BYTES)
{
    const bool pack = type.suffix == SUFFIX_KDP;
    const bool heuristic = type.suffix == SUFFIX_UHD;
    const std::string_view* wanted = PREFIX_ID_KEYS.data();
    size_t wantedCount = PREFIX_ID_KEYS.size();
    size_t requiredCount = PREFIX_ID_KEYS.size();
    if(pack)
    {
        wanted = PREFIX_PACK_KEYS.data();
        wantedCount = PREFIX_PACK_KEYS.size();
        requiredCount = packRequired;
    }
    else if(type.suffix == SUFFIX_UKD)
    {
        wanted = PREFIX_KERNEL_KEYS.data();
        wantedCount = PREFIX_KERNEL_KEYS.size();
        requiredCount = PREFIX_KERNEL_KEYS.size();
    }
    try
    {
        // Inside the try: path::string() can throw on a name the native encoding cannot
        // represent, which costs this file only, as it does in the eager walk.
        const std::string where = path.string();
        if(heuristic)
        {
            std::error_code error;
            const auto size = std::filesystem::file_size(path, error);
            if(error || size == 0 || size > uhdMaxBytes)
            {
                fail("UHD exceeds input-size bound: " + where);
            }
        }
        nlohmann::json header = nlohmann::json::object();
        {
            std::ifstream file(path, std::ios::binary);
            if(!file.is_open())
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: failed to open " << path);
                return std::nullopt;
            }
            PrefixSax sax(header,
                          wanted,
                          wantedCount,
                          requiredCount,
                          pack,
                          heuristic ? uhd::parser_detail::MAX_DOCUMENT_DEPTH : 0,
                          heuristic ? 4 * uhd::parser_detail::MAX_DOCUMENT_NODES : 0,
                          where);
            nlohmann::json::sax_parse(file,
                                      &sax,
                                      nlohmann::json::input_format_t::json,
                                      /*strict=*/true,
                                      /*ignore_comments=*/true);
            if(sax.outcome() == PrefixOutcome::COMPLETE)
            {
                return header;
            }
        }
        return readWholeHeader(path, type);
    }
    catch(const std::exception& parseError)
    {
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: failed to parse " << path << ": "
                                                                      << parseError.what());
        return std::nullopt;
    }
}

/// Adds @p path to @p index under the key its @p header names, unless the header fails the
/// version gate or names no valid key, which the eager walk would also refuse. A KDP whose
/// header holds no `arch` goes to DescriptorIndex::archDeferredPacks. @p order is the file's
/// position in the walk over every root.
inline void indexDescriptorFile(DescriptorIndex& index,
                                size_t root,
                                size_t order,
                                const std::filesystem::path& path,
                                const FileType& type,
                                const nlohmann::json& header)
{
    try
    {
        const std::string where = path.string();
        requireObject(header, "the document root");
        if(!versionIsSupported(header, type.major, type.minor, where))
        {
            return;
        }
        auto version = header.at("version").get<std::string>();
        const auto id = requireId(header, "id", where);
        if(type.suffix == SUFFIX_KDP)
        {
            const auto engine = requireId(header, "engine", where);
            const auto name = header.find("name");
            IndexedPack candidate{
                root,
                path,
                order,
                std::move(version),
                engine,
                {},
                name != header.end() && name->is_string() ? name->get<std::string>() : ""};
            if(!header.contains("arch"))
            {
                index.archDeferredPacks[id].push_back(std::move(candidate));
                index.engineArchDeferredPacks[engine].insert(id);
                return;
            }
            candidate.arch = requireArchList(header, where);
            auto sorted = candidate.arch;
            std::sort(sorted.begin(), sorted.end());
            ArchKey key{id, std::move(sorted)};
            index.packs[key].push_back(std::move(candidate));
            index.enginePacks[engine].insert(std::move(key));
            return;
        }
        IndexedFile candidate{root, path, order, std::move(version)};
        if(type.suffix == SUFFIX_UKD)
        {
            auto arch = requireArchList(header, where);
            std::sort(arch.begin(), arch.end());
            index.kernels[ArchKey{id, std::move(arch)}].push_back(std::move(candidate));
            return;
        }
        auto* byId = &index.dispatches;
        if(type.suffix == SUFFIX_KMD)
        {
            byId = &index.schemas;
        }
        else if(type.suffix == SUFFIX_UHD)
        {
            byId = &index.heuristics;
        }
        else if(type.suffix == SUFFIX_UMD)
        {
            byId = &index.matchers;
        }
        (*byId)[id].push_back(std::move(candidate));
    }
    catch(const std::exception& formatError)
    {
        HIPDNN_PLUGIN_LOG_ERROR(
            "descriptor loader: " << path << " is not a valid descriptor: " << formatError.what());
    }
}

/**
 * @brief The check that fails a full parse of @p path disagreeing with a key the index took
 * from its prefix: @p version, @p id, a KDP's @p engine, and @p sortedArch when the index keyed
 * the file by it.
 *
 * A key repeated after the prefix cut-off is the one way the two differ: the prefix read keeps
 * the first value and a DOM the last. Only a KDP reaches this check with a repeated key; every
 * other type fails its full parse on the repeated key first (parseDescriptorDocument). The
 * loader then fails the file as one that fails to parse, so resolution falls through to the
 * next candidate. The path's text is taken when the check runs, inside the loader's parse
 * guard, so a path that cannot be converted fails only that file.
 */
inline DocumentCheck prefixAgreement(const std::filesystem::path& path,
                                     std::string version,
                                     const DescriptorId& id,
                                     std::optional<DescriptorId> engine,
                                     std::optional<std::vector<std::string>> sortedArch)
{
    return [path, version = std::move(version), id, engine, sortedArch = std::move(sortedArch)](
               const nlohmann::json& document) {
        if(!document.is_object())
        {
            // The loader rejects a non-object root on its own.
            return;
        }
        const std::string where = path.string();
        const auto disagrees = [](std::string_view key) {
            fail("key '" + std::string(key)
                 + "' is repeated after the leading keys the descriptor index read, with another "
                   "value");
        };
        const auto found = document.find("version");
        if(found == document.end() || !found->is_string() || found->get<std::string>() != version)
        {
            disagrees("version");
        }
        if(requireId(document, "id", where) != id)
        {
            disagrees("id");
        }
        if(engine && requireId(document, "engine", where) != *engine)
        {
            disagrees("engine");
        }
        if(sortedArch)
        {
            auto arch = requireArchList(document, where);
            std::sort(arch.begin(), arch.end());
            if(arch != *sortedArch)
            {
                disagrees("arch");
            }
        }
    };
}

/// Every descriptor file under @p root, in the eager walk's order.
inline std::vector<std::pair<std::filesystem::path, const FileType*>>
    descriptorFilesUnder(const std::filesystem::path& root)
{
    std::vector<std::pair<std::filesystem::path, const FileType*>> files;
    collectDescriptorFiles(root, files);
    return files;
}

/**
 * @brief Tier 0 entry point (RFC 0028 § 3.1): reads every `*.ued.json` under @p roots and
 * nothing else.
 *
 * LazyDescriptorCatalog's constructor runs it. Parses the UEDs as the eager walk does (settle,
 * refuse and poison per root), then applies the UED-level rules through the functions the eager
 * loader uses: the disable filter and the conflict and name-collision drops
 * (admitEngineEntries), the `graph_match` pre-flight (missingGraphMatchSymbol), the foreign
 * engine-id collision (foreignEngineIdCollision), and name registration (registerEngineName,
 * process-wide).
 *
 * Register the provider's native symbols first: the `graph_match` pre-flight reads them.
 */
inline UedStage loadUedStage(const std::vector<std::filesystem::path>& roots)
{
    DescriptorCatalog catalog;
    for(const auto& root : roots)
    {
        std::vector<std::pair<std::filesystem::path, const detail::FileType*>> ueds;
        for(auto& file : detail::descriptorFilesUnder(root))
        {
            if(file.second->suffix == detail::SUFFIX_UED)
            {
                ueds.push_back(std::move(file));
            }
        }
        detail::loadDescriptorFiles(ueds, catalog);
        detail::settleCatalog(catalog, root);
    }

    UedStage stage;
    for(const auto* entry : detail::admitEngineEntries(catalog.engines))
    {
        const auto& engine = entry->descriptor;
        if(!detail::missingGraphMatchSymbol(engine).empty()
           || !detail::foreignEngineIdCollision(engine.name).empty())
        {
            continue;
        }
        detail::registerEngineName(engine.name);
        stage.records.push_back(UedRecord{engine.id,
                                          engine.name,
                                          hipdnn_data_sdk::utilities::engineNameToId(engine.name),
                                          engine.sdkVersion,
                                          engine.operations,
                                          engine.operationsMatch,
                                          entry->path});
    }
    stage.engines = std::move(catalog.engines);
    return stage;
}

/**
 * @brief Tier 1 entry point (RFC 0028 § 3.2): the descriptor index over @p roots, by a prefix
 * read of every non-UED file.
 *
 * LazyDescriptorCatalog builds its index through it, once, at the first completion. Timing
 * harnesses call it directly to time the index build on its own.
 *
 * Opens every non-UED file once and streams only its leading keys; a file whose prefix cannot
 * decide them (a KDP with `version`, `id` or `engine` after its kernels, a repeated key, a
 * document that ends first) is read whole. A KDP with no `arch` before its kernels is filed in
 * DescriptorIndex::archDeferredPacks, its key left to a full parse. A file that fails to parse
 * or fails the version gate is logged and left out, as the eager walk skips it. Colliding
 * candidates of a key are kept, not compared. Emits no whole-tree diagnostic.
 */
inline DescriptorIndex buildDescriptorIndex(const std::vector<std::filesystem::path>& roots)
{
    DescriptorIndex index;
    index.roots = roots;
    size_t order = 0;
    for(size_t root = 0; root < roots.size(); ++root)
    {
        for(const auto& [path, type] : detail::descriptorFilesUnder(roots[root]))
        {
            if(type->suffix == detail::SUFFIX_UED)
            {
                continue;
            }
            if(const auto header = detail::readDescriptorHeader(path, *type))
            {
                detail::indexDescriptorFile(index, root, order, path, *type, *header);
            }
            ++order;
        }
    }
    index.files = order;
    return index;
}

/**
 * @brief Timing-harness hook for the RFC 0028 § 3.2 alternative to the index: a full parse of
 * every non-KDP file under @p roots and a header-only read of every KDP.
 *
 * Harnesses time it against buildDescriptorIndex(). LazyDescriptorCatalog never calls it.
 *
 * Non-KDP descriptors are read exactly as loadDescriptorCatalog reads them. A pack holds its
 * header only: no kernels and no kernel references, and its kernel text is not read when every
 * header key but `slot` precedes it. A `slot` written after a pack's kernels is not read.
 */
inline DescriptorCatalog loadCatalogWithPackHeaders(const std::vector<std::filesystem::path>& roots)
{
    DescriptorCatalog catalog;
    for(const auto& root : roots)
    {
        for(const auto& file : detail::descriptorFilesUnder(root))
        {
            const auto& [path, type] = file;
            if(type->suffix != detail::SUFFIX_KDP)
            {
                detail::loadDescriptorFiles({file}, catalog);
                continue;
            }
            auto header = detail::readDescriptorHeader(path, *type, detail::PREFIX_PACK_HEADER);
            if(!header)
            {
                continue;
            }
            try
            {
                detail::requireObject(*header, "the document root");
                if(!detail::versionIsSupported(*header, type->major, type->minor, path.string()))
                {
                    continue;
                }
                (*header)["kernelDescriptors"] = nlohmann::json::array();
                detail::insertCatalogEntry(
                    catalog.packs,
                    detail::parseKernelDescriptorPackHeader(*header, path.string()),
                    path);
            }
            catch(const std::exception& formatError)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: " << path
                                                              << " is not a valid descriptor: "
                                                              << formatError.what());
            }
        }
        detail::settleCatalog(catalog, root);
    }
    return catalog;
}

} // namespace detail

/// Where one engine's completion stands.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
enum class CompletionState
{
    NOT_STARTED,
    COMPLETED,
    DECLINED,
};

/// One completed engine: the set and the shared state the eager loader yields for it.
///
/// Introduced in hipdnn_plugin_sdk 1.3.0.
template <typename THandle>
struct CompletedEngine
{
    DescriptorSet set;
    std::shared_ptr<const KernelIngestorSharedState<THandle>> state; ///< Never null.
    /// Distinct descriptor files the set was built from, the UED included; a conflicted entry
    /// contributes no file.
    size_t files = 0;
    size_t kernels = 0; ///< kernels across every pack of the set
};

/**
 * @brief The lazy runtime catalog of RFC 0028 § 3: an ordinary object, so a fresh instance has
 * no index, no completed engine and no decline.
 *
 * The constructor runs the UED stage. The first complete() of any engine builds the index once
 * and runs the orphan-pack check. Each engine completes at most once: the result is either the
 * completed engine, held as `shared_ptr<const ...>`, or a decline entry, logged once at ERROR
 * with its cause. Completion is exactly the eager loader's per-engine work, so an engine
 * completes iff loadValidatedDescriptorSets over the same tree keeps it, and to the same set.
 * The one exception is a KDP that repeats a leading key after the prefix the index read, with
 * another value: completion treats it as a file that fails to parse, where the eager load's
 * single-pass KDP scan takes the last value. A repeated key in any other descriptor type fails
 * the file in both.
 *
 * Thread-safe: complete() and completionState() may be called concurrently. Holds no static
 * state of its own; the names it registers go to the process-wide registry the eager loader
 * uses.
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 */
template <typename THandle>
class LazyDescriptorCatalog
{
public:
    explicit LazyDescriptorCatalog(std::vector<std::filesystem::path> roots)
        : _roots(std::move(roots))
        , _stage(detail::loadUedStage(_roots))
    {
        _slots.reserve(_stage.records.size());
        for(size_t i = 0; i < _stage.records.size(); ++i)
        {
            _slots.push_back(std::make_unique<Slot>());
            _slotByEngineId.emplace(_stage.records[i].engineId, i);
        }
    }

    LazyDescriptorCatalog(const LazyDescriptorCatalog&) = delete;
    LazyDescriptorCatalog& operator=(const LazyDescriptorCatalog&) = delete;
    LazyDescriptorCatalog(LazyDescriptorCatalog&&) = delete;
    LazyDescriptorCatalog& operator=(LazyDescriptorCatalog&&) = delete;
    ~LazyDescriptorCatalog() = default;

    /// The descriptor roots, in precedence order.
    const std::vector<std::filesystem::path>& roots() const
    {
        return _roots;
    }

    /// The engines the UED stage advertised, in ascending UUID order.
    const std::vector<UedRecord>& records() const
    {
        return _stage.records;
    }

    /// The completed engine @p engineId names, completing it on the first call; nullptr when it
    /// declined or no record has that id.
    std::shared_ptr<const CompletedEngine<THandle>> complete(int64_t engineId)
    {
        const auto found = _slotByEngineId.find(engineId);
        if(found == _slotByEngineId.end())
        {
            return nullptr;
        }
        auto& slot = *_slots[found->second];
        std::call_once(slot.once, [this, &found] { completeOnce(found->second); });
        return slot.completed;
    }

    /// Where @p engineId's completion stands. Reads only; completes nothing.
    CompletionState completionState(int64_t engineId) const
    {
        const auto found = _slotByEngineId.find(engineId);
        if(found == _slotByEngineId.end())
        {
            return CompletionState::NOT_STARTED;
        }
        return _slots[found->second]->state.load(std::memory_order_acquire);
    }

    /// Whether the descriptor index has been built.
    bool indexBuilt() const
    {
        return _indexBuilt.load(std::memory_order_acquire);
    }

private:
    struct Slot
    {
        std::once_flag once;
        std::shared_ptr<const CompletedEngine<THandle>> completed;
        std::atomic<CompletionState> state{CompletionState::NOT_STARTED};
    };

    /// Runs under the engine's once-latch. Every exception is caught here: a failure becomes
    /// the decline entry.
    void completeOnce(size_t index)
    {
        const auto& record = _stage.records[index];
        auto& slot = *_slots[index];
        std::string cause;
        try
        {
            ensureIndex();
            const auto& entry = _stage.engines.at(record.id);
            DescriptorCatalog own;
            size_t files = 0;
            {
                const std::lock_guard<std::mutex> lock(_mutex);
                files = gatherOwnDescriptors(entry, own);
            }
            auto sets = detail::resolveEngineSets(own, {&entry}, &cause);
            if(!sets.empty())
            {
                auto& set = sets.front();
                auto manager
                    = detail::validateDescriptorSet<THandle>(set, &cause, /*checkEngineId=*/false);
                if(manager != nullptr)
                {
                    auto completed = std::make_shared<CompletedEngine<THandle>>();
                    completed->state = manager->sharedState();
                    completed->files = files;
                    completed->kernels = countKernels(set);
                    completed->set = std::move(set);
                    slot.completed = std::move(completed);
                    slot.state.store(CompletionState::COMPLETED, std::memory_order_release);
                    return;
                }
            }
        }
        catch(const std::exception& error)
        {
            cause = error.what();
        }
        catch(...)
        {
            cause = "an exception of unknown type";
        }
        if(cause.empty())
        {
            cause = "the descriptor resolver dropped it";
        }
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                << record.name << "' declined at completion: " << cause
                                << "; it declines every request until the plugin library is "
                                   "loaded again");
        slot.state.store(CompletionState::DECLINED, std::memory_order_release);
    }

    static size_t countKernels(const DescriptorSet& set)
    {
        size_t kernels = 0;
        for(const auto& pack : set.packs)
        {
            kernels += pack.kernels.size();
        }
        for(const auto& slot : set.slots)
        {
            for(const auto& pack : slot.packs)
            {
                kernels += pack.kernels.size();
            }
        }
        return kernels;
    }

    /// Builds the index and emits the whole-tree diagnostics, once, then logs the index's one
    /// INFO summary line (RFC 0028 § 4): the non-UED files it read and the time
    /// buildDescriptorIndex() took. A build or diagnostic pass that throws logs no summary and
    /// leaves no index and no resolved state: the latch stays open and the completion that ran
    /// it declines with the cause.
    void ensureIndex()
    {
        std::call_once(_indexOnce, [this] {
            const auto start = std::chrono::steady_clock::now();
            auto index
                = std::make_unique<detail::DescriptorIndex>(detail::buildDescriptorIndex(_roots));
            const std::chrono::duration<double, std::milli> elapsed
                = std::chrono::steady_clock::now() - start;
            const auto files = index->files;
            {
                const std::lock_guard<std::mutex> lock(_mutex);
                _index = std::move(index);
                try
                {
                    reportTreeDiagnostics();
                }
                catch(...)
                {
                    resetResolution();
                    throw;
                }
                _indexBuilt.store(true, std::memory_order_release);
            }
            HIPDNN_PLUGIN_LOG_INFO("ingestor: descriptor index built: "
                                   << files << " file(s) in " << std::fixed << std::setprecision(3)
                                   << elapsed.count() << " ms");
        });
    }

    /// Returns the index and every resolution made from it to their constructed state. Caller
    /// holds @c _mutex.
    void resetResolution()
    {
        _index.reset();
        _parsedPacks.clear();
        _resolved = DescriptorCatalog{};
        _resolvedSchemas.clear();
        _resolvedHeuristics.clear();
        _resolvedMatchers.clear();
        _resolvedDispatches.clear();
        _resolvedPacks.clear();
        _resolvedKernels.clear();
    }

    /// RFC 0028 § 3.2 whole-tree diagnostic: orphan packs, found from the index. A pack id
    /// whose candidates all name defined engines cannot hold an orphan and is left alone, arch-
    /// deferred packs included. Every other arch-deferred pack id is placed, then every key with
    /// a candidate naming an undefined engine is resolved, so an orphan is reported only for a
    /// pack the eager walk loads: one whose body fails to parse logs only that failure. A
    /// standalone kernel changes nothing here: the unreferenced-kernel diagnostic is eager-only.
    /// Caller holds @c _mutex.
    void reportTreeDiagnostics()
    {
        const auto namesUndefinedEngine = [this](
                                              const std::vector<detail::IndexedPack>& candidates) {
            return std::any_of(
                candidates.begin(), candidates.end(), [this](const detail::IndexedPack& candidate) {
                    return _stage.engines.find(candidate.engine) == _stage.engines.end();
                });
        };
        // An arch-deferred pack may share a key with any pack of its id, so an id is placed
        // when any of its candidates, deferred or keyed, names an undefined engine.
        std::set<DescriptorId> placed;
        for(const auto& [id, candidates] : _index->archDeferredPacks)
        {
            if(namesUndefinedEngine(candidates))
            {
                placed.insert(id);
            }
        }
        for(const auto& [key, candidates] : _index->packs)
        {
            if(_index->archDeferredPacks.count(key.first) != 0 && namesUndefinedEngine(candidates))
            {
                placed.insert(key.first);
            }
        }
        for(const auto& id : placed)
        {
            placeArchDeferredPacks(id);
        }
        std::vector<ArchKey> suspects;
        for(const auto& [key, candidates] : _index->packs)
        {
            if(namesUndefinedEngine(candidates))
            {
                suspects.push_back(key);
            }
        }
        for(const auto& key : suspects)
        {
            resolvePack(key);
            const auto found = _resolved.packs.find(key);
            if(found != _resolved.packs.end() && !found->second.conflicted
               && _stage.engines.find(found->second.descriptor.engineId) == _stage.engines.end())
            {
                const auto& pack = found->second.descriptor;
                detail::reportOrphanPack(pack.name, pack.id, pack.engineId);
            }
        }
    }

    /**
     * Files every arch-deferred pack of @p id under its (id, arch) key, among that key's
     * candidates in walk order. The key comes from a full parse through the eager loader, with
     * the prefixAgreement check on `version`, `id` and `engine`; a pack that fails it is dropped,
     * as the eager walk skips a file that fails to parse. Every candidate is parsed before any
     * is filed, and @p id leaves DescriptorIndex::archDeferredPacks only once all are filed, so
     * a throw leaves it deferred and a retry places it again, skipping a candidate already
     * filed. The parse waits in @c _parsedPacks until its key resolves, so the file is parsed
     * once unless that resolution throws, in which case a retry reparses it from disk. Caller
     * holds @c _mutex.
     */
    void placeArchDeferredPacks(const DescriptorId& id)
    {
        const auto found = _index->archDeferredPacks.find(id);
        if(found == _index->archDeferredPacks.end())
        {
            return;
        }
        struct Placement
        {
            detail::IndexedPack candidate;
            ArchKey key;
            CatalogEntry<KernelDescriptorPack> entry;
        };
        std::vector<Placement> placements;
        const auto& fileType = detail::fileTypeForSuffix(detail::SUFFIX_KDP);
        for(const auto& deferred : found->second)
        {
            DescriptorCatalog parsed;
            detail::loadDescriptorFile(
                deferred.path,
                fileType,
                parsed,
                detail::prefixAgreement(
                    deferred.path, deferred.version, id, deferred.engine, std::nullopt));
            if(parsed.packs.empty())
            {
                continue;
            }
            auto& [key, entry] = *parsed.packs.begin();
            auto candidate = deferred;
            candidate.arch = entry.descriptor.arch;
            candidate.name = entry.descriptor.name;
            placements.push_back(Placement{std::move(candidate), key, std::move(entry)});
        }
        for(auto& placement : placements)
        {
            auto& candidates = _index->packs[placement.key];
            const auto filed = std::any_of(
                candidates.begin(), candidates.end(), [&placement](const auto& other) {
                    return other.path == placement.candidate.path;
                });
            if(filed)
            {
                continue;
            }
            _parsedPacks.emplace(placement.candidate.path, std::move(placement.entry));
            _index->enginePacks[placement.candidate.engine].insert(placement.key);
            const auto at = std::upper_bound(
                candidates.begin(),
                candidates.end(),
                placement.candidate.order,
                [](size_t order, const detail::IndexedPack& other) { return order < other.order; });
            candidates.insert(at, std::move(placement.candidate));
        }
        _index->archDeferredPacks.erase(found);
    }

    /// The prefixAgreement check for a candidate of @p key: its full parse must agree with the
    /// leading keys the index filed it under.
    static detail::DocumentCheck candidateCheck(const DescriptorId& key,
                                                const detail::IndexedFile& candidate)
    {
        return detail::prefixAgreement(
            candidate.path, candidate.version, key, std::nullopt, std::nullopt);
    }
    static detail::DocumentCheck candidateCheck(const ArchKey& key,
                                                const detail::IndexedFile& candidate)
    {
        return detail::prefixAgreement(
            candidate.path, candidate.version, key.first, std::nullopt, key.second);
    }
    static detail::DocumentCheck candidateCheck(const ArchKey& key,
                                                const detail::IndexedPack& candidate)
    {
        return detail::prefixAgreement(
            candidate.path, candidate.version, key.first, candidate.engine, key.second);
    }

    /**
     * Resolves @p key as the eager catalog does: replays the eager walk over the key's
     * candidates in root order, through the eager parse and insertCatalogEntry, settling
     * between roots. A candidate that fails to parse inserts nothing, so the next one stands;
     * so does one whose full parse disagrees with a leading key the index filed it
     * under. A placed arch-deferred pack enters from its kept parse, which leaves
     * @c _parsedPacks before it is inserted, so a throw drops it and a retry reparses the file
     * from disk. Each key is resolved once it resolves without throwing; a throw leaves it
     * unresolved so a later completion retries it. The result lands in @c _resolved, or nowhere
     * when no candidate stands. Caller holds @c _mutex.
     */
    template <typename Key, typename Candidate, typename Select>
    void resolveKey(const Key& key,
                    const std::map<Key, std::vector<Candidate>>& candidatesByKey,
                    std::set<Key>& resolved,
                    std::string_view suffix,
                    Select select)
    {
        if(resolved.count(key) != 0)
        {
            return;
        }
        const auto found = candidatesByKey.find(key);
        if(found == candidatesByKey.end())
        {
            resolved.insert(key);
            return;
        }
        const auto& fileType = detail::fileTypeForSuffix(suffix);
        DescriptorCatalog local;
        auto& map = select(local);
        std::optional<size_t> root;
        for(const auto& candidate : found->second)
        {
            if(root && *root != candidate.root)
            {
                detail::settleCatalog(local, _roots[*root]);
            }
            root = candidate.root;
            if constexpr(std::is_same_v<Candidate, detail::IndexedPack>)
            {
                const auto parsed = _parsedPacks.find(candidate.path);
                if(parsed != _parsedPacks.end())
                {
                    const auto kept = _parsedPacks.extract(parsed);
                    // The parse already logged its load; only a collision is logged here.
                    if(map.find(key) == map.end())
                    {
                        map.emplace(key, std::move(kept.mapped()));
                    }
                    else
                    {
                        detail::insertCatalogEntry(
                            map, std::move(kept.mapped().descriptor), candidate.path);
                    }
                    continue;
                }
            }
            detail::loadDescriptorFile(
                candidate.path, fileType, local, candidateCheck(key, candidate));
        }
        if(root)
        {
            detail::settleCatalog(local, _roots[*root]);
        }
        const auto entry = map.find(key);
        if(entry != map.end())
        {
            select(_resolved).emplace(key, std::move(entry->second));
        }
        resolved.insert(key);
    }

    void resolveSchema(const DescriptorId& id)
    {
        resolveKey(id, _index->schemas, _resolvedSchemas, detail::SUFFIX_KMD, [](auto& c) -> auto& {
            return c.schemas;
        });
    }
    void resolveHeuristic(const DescriptorId& id)
    {
        resolveKey(
            id, _index->heuristics, _resolvedHeuristics, detail::SUFFIX_UHD, [](auto& c) -> auto& {
                return c.heuristics;
            });
    }
    void resolveMatcher(const DescriptorId& id)
    {
        resolveKey(
            id, _index->matchers, _resolvedMatchers, detail::SUFFIX_UMD, [](auto& c) -> auto& {
                return c.matchers;
            });
    }
    void resolveDispatch(const DescriptorId& id)
    {
        resolveKey(
            id, _index->dispatches, _resolvedDispatches, detail::SUFFIX_UDD, [](auto& c) -> auto& {
                return c.dispatches;
            });
    }

    /// Places the arch-deferred packs of @p key's id first, since any of them may hold @p key.
    void resolvePack(const ArchKey& key)
    {
        placeArchDeferredPacks(key.first);
        resolveKey(key, _index->packs, _resolvedPacks, detail::SUFFIX_KDP, [](auto& c) -> auto& {
            return c.packs;
        });
    }
    void resolveKernel(const ArchKey& key)
    {
        resolveKey(
            key, _index->kernels, _resolvedKernels, detail::SUFFIX_UKD, [](auto& c) -> auto& {
                return c.kernels;
            });
    }

    /// Copies the resolved entry of @p id from @p from into @p to, noting its file unless the
    /// entry is conflicted: a conflicted entry is absent to the resolver.
    template <typename Map>
    static void copyEntry(const Map& from,
                          Map& to,
                          const DescriptorId& id,
                          std::set<std::filesystem::path>& files)
    {
        const auto found = from.find(id);
        if(found != from.end())
        {
            to.emplace(id, found->second);
            if(!found->second.conflicted)
            {
                files.insert(found->second.path);
            }
        }
    }

    /**
     * Resolves the keys @p entry's engine owns and gathers them into @p own: the KMD(s) and
     * UHDs its UED names, its packs (their kernels moved out of @c _resolved, as the eager
     * resolver moves them), and the UMDs, UDDs and standalone kernels those packs name, every
     * (id, arch) entry of a kernel id included. The arch-deferred packs naming the engine, and
     * those sharing an id with its packs, are placed first, so its pack keys are complete before
     * they are walked. Returns the number of distinct files, the UED included. Caller holds
     * @c _mutex.
     */
    size_t gatherOwnDescriptors(const CatalogEntry<EngineDescriptor>& entry, DescriptorCatalog& own)
    {
        const auto& engine = entry.descriptor;
        std::set<std::filesystem::path> files{entry.path};

        std::vector<DescriptorId> schemaIds;
        std::vector<DescriptorId> heuristicIds;
        const auto addModels = [&heuristicIds](const auto& byArch) {
            for(const auto& [arch, ids] : byArch)
            {
                heuristicIds.insert(heuristicIds.end(), ids.begin(), ids.end());
            }
        };
        if(engine.slots.empty())
        {
            schemaIds.push_back(engine.metadataSchemaId);
            addModels(engine.sortKernelCatalog);
        }
        for(const auto& slot : engine.slots)
        {
            schemaIds.push_back(slot.metadataSchemaId);
            addModels(slot.sortKernelCatalog);
        }
        addModels(engine.predictEngine);
        addModels(engine.predictApplicableKernels);

        for(const auto& id : schemaIds)
        {
            resolveSchema(id);
            copyEntry(_resolved.schemas, own.schemas, id, files);
        }
        for(const auto& id : heuristicIds)
        {
            resolveHeuristic(id);
            copyEntry(_resolved.heuristics, own.heuristics, id, files);
        }

        std::set<DescriptorId> packIds;
        const auto deferredIds = _index->engineArchDeferredPacks.find(engine.id);
        if(deferredIds != _index->engineArchDeferredPacks.end())
        {
            packIds = deferredIds->second;
        }
        const auto keyedPacks = _index->enginePacks.find(engine.id);
        if(keyedPacks != _index->enginePacks.end())
        {
            for(const auto& key : keyedPacks->second)
            {
                packIds.insert(key.first);
            }
        }
        for(const auto& id : packIds)
        {
            placeArchDeferredPacks(id);
        }
        const auto packKeys = _index->enginePacks.find(engine.id);
        if(packKeys == _index->enginePacks.end())
        {
            return files.size();
        }
        for(const auto& key : packKeys->second)
        {
            resolvePack(key);
            const auto found = _resolved.packs.find(key);
            // A conflicted pack, or a key whose standing candidate names another engine, is one
            // the eager resolver skips for this engine as well.
            if(found == _resolved.packs.end() || found->second.conflicted
               || found->second.descriptor.engineId != engine.id)
            {
                continue;
            }
            auto kernels = std::move(found->second.descriptor.kernels);
            found->second.descriptor.kernels.clear();
            auto copy = found->second;
            copy.descriptor.kernels = std::move(kernels);
            files.insert(copy.path);
            const auto& pack = copy.descriptor;
            for(const auto& id : pack.matcherIds)
            {
                resolveMatcher(id);
                copyEntry(_resolved.matchers, own.matchers, id, files);
            }
            resolveDispatch(pack.dispatchId);
            copyEntry(_resolved.dispatches, own.dispatches, pack.dispatchId, files);
            for(const auto& id : pack.kernelIds)
            {
                for(auto it = _index->kernels.lower_bound(ArchKey{id, {}});
                    it != _index->kernels.end() && it->first.first == id;
                    ++it)
                {
                    resolveKernel(it->first);
                }
                for(auto it = _resolved.kernels.lower_bound(ArchKey{id, {}});
                    it != _resolved.kernels.end() && it->first.first == id;
                    ++it)
                {
                    own.kernels.emplace(it->first, it->second);
                    if(!it->second.conflicted)
                    {
                        files.insert(it->second.path);
                    }
                }
            }
            own.packs.emplace(key, std::move(copy));
        }
        return files.size();
    }

    std::vector<std::filesystem::path> _roots;
    detail::UedStage _stage;
    std::vector<std::unique_ptr<Slot>> _slots;
    std::unordered_map<int64_t, size_t> _slotByEngineId;

    std::once_flag _indexOnce;
    std::atomic<bool> _indexBuilt{false};
    /// Guards @c _index after it is built, @c _parsedPacks, @c _resolved and the resolved-key
    /// sets.
    std::mutex _mutex;
    std::unique_ptr<detail::DescriptorIndex> _index;
    /// Full parses of placed arch-deferred packs, by path, held until their key resolves. A
    /// pack naming an engine that never completes keeps its parse for the catalog's lifetime.
    std::map<std::filesystem::path, CatalogEntry<KernelDescriptorPack>> _parsedPacks;
    /// Every key resolved so far, holding exactly the entry the eager catalog holds for it.
    DescriptorCatalog _resolved;
    std::set<DescriptorId> _resolvedSchemas;
    std::set<DescriptorId> _resolvedHeuristics;
    std::set<DescriptorId> _resolvedMatchers;
    std::set<DescriptorId> _resolvedDispatches;
    std::set<ArchKey> _resolvedPacks;
    std::set<ArchKey> _resolvedKernels;
};

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
