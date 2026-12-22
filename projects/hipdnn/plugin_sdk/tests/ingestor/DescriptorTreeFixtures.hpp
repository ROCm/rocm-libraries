// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

/**
 * @file DescriptorTreeFixtures.hpp
 * @brief Descriptor files written to disk: the seven-file set one engine needs, the helpers that
 * edit and write it, and the native symbols it names. Shared by the eager loader's tests and the
 * lazy catalog's, which compare the two loads of one tree, so both must write the same tree.
 */
namespace hipdnn_plugin_sdk::ingestor::testing::descriptor_tree
{

inline const std::string GRAPH_SYMBOL = "descriptortree.graph_match";
inline const std::string KERNEL_SYMBOL = "descriptortree.kernel_match";
inline const std::string SCORE_SYMBOL = "descriptortree.score";
inline const std::string DISPATCH_SYMBOL = "descriptortree.dispatch";

inline bool matchGraph(const MatchContext& /*context*/, const BoundTokens& /*bound*/)
{
    return true;
}

inline bool matchKernel(const MatchContext& /*context*/,
                        const BoundTokens& /*bound*/,
                        const KernelDefinition& /*kernel*/)
{
    return true;
}

inline double score(const MatchContext& /*context*/,
                    const BoundTokens& /*bound*/,
                    const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.getIntMetadata("block_size"));
}

template <typename THandle>
class NoopDispatchHandler : public IKernelDispatchHandler<THandle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        return std::make_unique<PreparedDispatch>();
    }

    void launch(const THandle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
    }
};

/// Registers the native symbols makeSetDocuments() names for one test's duration.
/// NativeRegistry has unregisterSymbol() for exactly this: the registry is process-wide, so a
/// test that left its symbols behind would decide the next test's answer. DispatchRegistry is
/// keyed on the handle type, so each suite passes a private @p THandle to keep its dispatch
/// registration apart from every other suite's.
template <typename THandle>
class ScopedSymbols
{
public:
    ScopedSymbols()
    {
        GraphCriterionRegistry::registerSymbol(GRAPH_SYMBOL, &matchGraph);
        KernelMatcherRegistry::registerSymbol(KERNEL_SYMBOL, &matchKernel);
        ScoreRegistry::registerSymbol(SCORE_SYMBOL, &score);
        DispatchRegistry<THandle>::registerSymbol(DISPATCH_SYMBOL, &_handler);
    }

    ~ScopedSymbols()
    {
        GraphCriterionRegistry::unregisterSymbol(GRAPH_SYMBOL);
        KernelMatcherRegistry::unregisterSymbol(KERNEL_SYMBOL);
        ScoreRegistry::unregisterSymbol(SCORE_SYMBOL);
        DispatchRegistry<THandle>::unregisterSymbol(DISPATCH_SYMBOL);
    }

    ScopedSymbols(const ScopedSymbols&) = delete;
    ScopedSymbols& operator=(const ScopedSymbols&) = delete;
    ScopedSymbols(ScopedSymbols&&) = delete;
    ScopedSymbols& operator=(ScopedSymbols&&) = delete;

private:
    NoopDispatchHandler<THandle> _handler;
};

/// A well-formed UUID per (set, role) pair. The loader only cares that ids differ and parse,
/// so generating them beats pasting a page of literals.
inline std::string testUuid(char setTag, char roleTag)
{
    std::string id = "00000000-0000-4000-8000-000000000000";
    id[0] = setTag;
    id[1] = roleTag;
    return id;
}

inline constexpr char ROLE_SCHEMA = '1';
inline constexpr char ROLE_HEURISTIC = '2';
inline constexpr char ROLE_ENGINE = '3';
inline constexpr char ROLE_GRAPH_MATCHER = '4';
inline constexpr char ROLE_KERNEL_MATCHER = '5';
inline constexpr char ROLE_DISPATCH = '6';
inline constexpr char ROLE_PACK = '7';

/// A document plus the type the loader will read it as. The type is not inside the body: it
/// comes from the filename writeDocument() builds from `suffix`.
struct TestDocument
{
    std::string_view suffix; ///< ".ued.json" etc; selects the type the loader will read
    nlohmann::json body;
};
using Documents = std::vector<TestDocument>;

/// One UKD 1.0 kernel of set @p tag, its id's role character @p slot.
inline nlohmann::json
    kernelDocument(char tag, char slot, int64_t blockSize, const std::string& dtype)
{
    return nlohmann::json{
        {"version", "1.0"},
        {"id", testUuid(tag, slot)},
        {"name", std::string("kernel_") + slot},
        {"kernel_source",
         {{"kind", "embedded_source"}, {"source_file", "Kernel.cpp"}, {"entry_point", "Entry"}}},
        {"metadata", {{"block_size", blockSize}, {"dtype", dtype}}},
        {"priority", 0}};
}

/// The complete seven-file set one engine needs: a KMD, a UHD, a UED, two UMDs, a UDD, and one
/// KDP over three kernels (role characters '8', '9' and 'a').
inline Documents makeSetDocuments(char tag, const std::string& engineName)
{
    const auto schemaId = testUuid(tag, ROLE_SCHEMA);
    const auto heuristicId = testUuid(tag, ROLE_HEURISTIC);
    const auto engineId = testUuid(tag, ROLE_ENGINE);
    const auto graphMatcherId = testUuid(tag, ROLE_GRAPH_MATCHER);
    const auto kernelMatcherId = testUuid(tag, ROLE_KERNEL_MATCHER);
    const auto dispatchId = testUuid(tag, ROLE_DISPATCH);

    return {
        {".kmd.json",
         {{"version", "1.0"},
          {"id", schemaId},
          {"name", "variant fields"},
          {"fields",
           {{{"name", "block_size"}, {"type", "int"}, {"default_value", 64}},
            {{"name", "dtype"}, {"type", "string"}}}}}},
        {".uhd.json",
         {{"version", "1.0"},
          {"id", heuristicId},
          {"name", "selector"},
          {"adapter", "native"},
          {"objective", "max"},
          {"native", {{"symbol", SCORE_SYMBOL}}}}},
        {".ued.json",
         {{"version", "1.0"},
          {"id", engineId},
          {"name", engineName},
          {"sort_kernel_catalog", {{"default", heuristicId}}},
          {"metadata", schemaId},
          {"knobs", {"block_size"}},
          {"behavior_notes", {"runtime_compilation"}}}},
        {".umd.json",
         {{"version", "1.0"},
          {"id", graphMatcherId},
          {"name", "graph shape"},
          {"scope", "graph"},
          {"match_symbol", GRAPH_SYMBOL}}},
        {".umd.json",
         {{"version", "1.0"},
          {"id", kernelMatcherId},
          {"name", "kernel dtype"},
          {"scope", "kernel"},
          {"match_symbol", KERNEL_SYMBOL}}},
        {".udd.json",
         {{"version", "1.0"},
          {"id", dispatchId},
          {"name", "dispatch"},
          {"dispatch_symbol", DISPATCH_SYMBOL}}},
        {".kdp.json",
         {{"version", "1.0"},
          {"id", testUuid(tag, ROLE_PACK)},
          {"name", "pack"},
          {"matchers", {graphMatcherId, kernelMatcherId}},
          {"engine", engineId},
          {"dispatch", dispatchId},
          {"kernelDescriptors",
           {kernelDocument(tag, '8', 64, "FLOAT"),
            kernelDocument(tag, '9', 256, "FLOAT"),
            kernelDocument(tag, 'a', 64, "HALF")}}}},
    };
}

/// The body of the first document in @p documents of type @p suffix, for a case that edits it.
inline nlohmann::json& documentOfType(Documents& documents, std::string_view suffix)
{
    for(auto& document : documents)
    {
        if(document.suffix == suffix)
        {
            return document.body;
        }
    }
    throw std::runtime_error("no document of type " + std::string(suffix));
}

/// Moves the pack's last inline kernel into its own `.ukd.json`, leaving a bare-id reference
/// behind: the same corpus, authored the other way.
inline void referenceLastKernel(Documents& documents)
{
    auto& kernels = documentOfType(documents, ".kdp.json").at("kernelDescriptors");
    // Scans from the end rather than trusting kernels.back(): a second call (building an
    // all-references pack) must find the next remaining inline entry, not a string left
    // behind by the first call.
    for(auto i = kernels.size(); i-- > 0;)
    {
        if(kernels[i].is_object())
        {
            nlohmann::json kernel = kernels[i];
            kernel["version"] = "1.0";
            kernels[i] = kernel.at("id").get<std::string>();
            documents.push_back(TestDocument{".ukd.json", std::move(kernel)});
            return;
        }
    }
    throw std::runtime_error("no inline kernel left to reference");
}

/// A document's top-level members, in the order a file states them. A repeated key is two
/// members: nlohmann::json can hold neither that nor an order of its own choosing.
using Members = std::vector<std::pair<std::string, nlohmann::json>>;

/// `{` plus @p members, without the closing brace, so a caller can append a broken tail.
inline std::string openMembersText(const Members& members)
{
    std::string text = "{";
    for(const auto& [key, value] : members)
    {
        text += (text.size() == 1 ? "" : ",") + nlohmann::json(key).dump() + ":" + value.dump();
    }
    return text;
}

inline std::string membersText(const Members& members)
{
    return openMembersText(members) + "}";
}

/// Every key of @p document but `kernelDescriptors`, in nlohmann's (sorted) order: the
/// packer's header.
inline Members headerMembers(const nlohmann::json& document)
{
    Members members;
    for(auto it = document.begin(); it != document.end(); ++it)
    {
        if(it.key() != "kernelDescriptors")
        {
            members.emplace_back(it.key(), it.value());
        }
    }
    return members;
}

/// @p pack's members as the packer writes them: every header key, then `kernelDescriptors`
/// last. nlohmann::json sorts keys, which would put `matchers`, `name` and `version` after
/// the kernels and send every pack through the loader's second pass instead of the single
/// pass a packed tree takes.
inline Members packerLayout(const nlohmann::json& pack)
{
    auto members = headerMembers(pack);
    members.emplace_back("kernelDescriptors", pack.at("kernelDescriptors"));
    return members;
}

inline std::string packedText(const nlohmann::json& pack)
{
    return membersText(packerLayout(pack));
}

/// The stem is the id purely to keep names unique. The loader never parses the stem, which is
/// what makes an arbitrary one the right choice for a fixture.
inline std::string fileName(const TestDocument& document)
{
    return document.body.at("id").get<std::string>() + std::string(document.suffix);
}

inline std::filesystem::path writeRaw(const std::filesystem::path& directory,
                                      const std::string& name,
                                      const std::string& text)
{
    std::filesystem::create_directories(directory);
    const auto path = directory / name;
    std::ofstream file(path, std::ios::binary);
    file << text << '\n';
    return path;
}

/// Writes @p document under fileName(); a pack with inline kernels in the packer's layout.
inline std::filesystem::path writeDocument(const std::filesystem::path& directory,
                                           const TestDocument& document)
{
    const bool packed
        = document.suffix == ".kdp.json" && document.body.contains("kernelDescriptors");
    return writeRaw(
        directory, fileName(document), packed ? packedText(document.body) : document.body.dump(2));
}

inline void writeDocuments(const std::filesystem::path& directory, const Documents& documents)
{
    for(const auto& document : documents)
    {
        writeDocument(directory, document);
    }
}

/// Distinct per call, so a ScopedDirectory -- which creates the directory atomically and
/// throws if the name is taken -- always has a free one. The per-process stamp keeps two
/// suites running this binary at once out of each other's tree, and remove_all clears a
/// leftover from a killed run. std::filesystem only: mkdtemp is POSIX, and MSVC ships no
/// <unistd.h>.
inline std::filesystem::path uniqueDirectory(const std::string& name)
{
    static const std::string s_session
        = std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    static std::atomic<unsigned> s_counter{0};
    const auto path
        = std::filesystem::temp_directory_path()
          / ("descriptor_tree_" + name + "_" + s_session + "_" + std::to_string(s_counter++));
    std::filesystem::remove_all(path);
    return path;
}

} // namespace hipdnn_plugin_sdk::ingestor::testing::descriptor_tree

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
