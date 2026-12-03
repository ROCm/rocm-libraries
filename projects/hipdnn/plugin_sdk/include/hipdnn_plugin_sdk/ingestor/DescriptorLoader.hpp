// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/RankingMetrics.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_prediction_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/GpuGenericTargets.hpp>
#include <hipdnn_plugin_sdk/NumericalNote.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/UhdParser.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledCriteria.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledGraphPattern.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledLaunch.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorJsonRules.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/UhdKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/detail/TopLevelArraySax.hpp>

/**
 * @file DescriptorLoader.hpp
 * @brief Reads descriptor files from disk into the types Descriptors.hpp models.
 *
 * One descriptor per file; the filename suffix is the only thing that types it. The `id`
 * field inside is authoritative for identity, the stem is never parsed:
 *
 * | Filename          | Struct               |
 * |-------------------|----------------------|
 * | `<name>.kmd.json` | MetadataSchema       |
 * | `<name>.uhd.json` | HeuristicDescriptor  |
 * | `<name>.ued.json` | EngineDescriptor     |
 * | `<name>.umd.json` | MatchDescriptor      |
 * | `<name>.udd.json` | DispatchDescriptor   |
 * | `<name>.kdp.json` | KernelDescriptorPack |
 * | `<name>.ukd.json` | KernelDescriptor     |
 *
 * Directories under the root are organizational only -- the walk is recursive and a
 * file's folder means nothing here. The seven suffixes above are the only loadable
 * spellings: a file whose name misses all of them is a WARN and skip, not an error. That
 * includes every `.jsonc`, which no suffix can match and which is therefore diagnosed
 * rather than read -- the loader has no comment-stripping parser. Every descriptor carries
 * a required `version`, gated per type (FILE_TYPES below) by RFC 0017 §4: accept iff the
 * major matches and the minor is no newer. An inline kernel gates against the UKD row; its
 * pack's own version gates the pack. A UKD that carries `sources` -- the launches of a
 * multi-launch kernel, RFC 0017 §15.1 -- must declare UKD 1.1. The descriptor only lists
 * them: launch order belongs to the native handler.
 *
 * A KDP names its kernels either inline or by id: an entry of `kernelDescriptors` is an
 * object (the kernel itself) or a bare UUID string naming a `.ukd.json`. The two are
 * equivalent once loaded -- references resolve during set building and append to the same
 * `kernels` vector, so nothing downstream can tell them apart. A file exists so a kernel
 * can ship separately from the pack binding it, or be shared by packs of different
 * engines; two packs of one engine sharing a kernel is not legal, since the duplicate
 * completed metadata tuples collide on the catalog key.
 *
 * The UED follows RFC 0020 and the UMD RFC 0018; the other five follow RFC 0017 §4.
 * Deliberate divergences:
 *
 *  - Every file-backed descriptor must carry `version`, the UMD included (RFC 0018 A.1
 *    makes it optional), since an unversioned type cannot be gated. An inline kernel
 *    gates against its pack's UKD row.
 *  - A UMD's `kernel_fields` and `allow_override_shape` (RFC 0018 A.1) fail as unknown
 *    keys, dropping its packs.
 *  - Packs and standalone kernels are keyed by (id, arch), not id alone (RFC 0020
 *    §13.2.1): a per-arch shard ships one id per arch.
 *  - A standalone UKD may carry `arch`, and an inline kernel may narrow its pack's list.
 *    Entries are bare base ids: a partial target id (`gfx942:xnack-`) matches nothing.
 *  - RFC 0020 §4.2 and §13.1 make any unknown field a hard rejection
 *    (`additionalProperties: false`); a key prefixed `x-` or `_` is warned about and
 *    ignored instead, so a descriptor may carry tracking data. The packager's own
 *    unprefixed `provenance` block is ignored without a warning: a KDP header carries it
 *    inline, and an unpacked or authored tree carries it on any descriptor, so warning
 *    would bury real diagnostics. Every other unknown key is still the hard rejection the
 *    RFC asks for, including a leftover `schema`.
 *
 * Not divergences: no descriptor carries a `schema` member (the filename states the
 * type, RFC 0018 §10), and `sdk_version` belongs on the UED (RFC 0020 §4.2).
 *
 * Apart from the UED, UMD and KDP, whose keys the RFCs fix, every JSON key is the snake_case
 * spelling of its C++ field, and an unrecognized key fails the file naming the path unless
 * it announces itself as extension data (see requireKnownKeys). The KDP's
 * `kernelDescriptors` key is camelCase, the RFCs' own inconsistency, kept as-is rather
 * than silently "fixed". A key repeated within one JSON object, at any depth, fails the
 * file (see parseDescriptorDocument). A KDP is the exception: its single-pass scan keeps
 * the last occurrence, as a DOM parse does (see PackScan). hkp_pack is stricter: it
 * rejects a duplicate key in a KDP at pack time.
 *
 * A UED's `graph_match` carries exactly one of two arms. `native` is stored as a symbol in
 * EngineDescriptor::graphMatchNativeSymbol and resolved through GraphMatchRegistry when the
 * set is validated. `nodes` is parsed and compiled against the op-schema registry while the
 * file is read, into EngineDescriptor::graphMatchPattern. A pattern that fails an
 * RFC 0020 §4.3.2 or §4.3.3 check fails its file like any other format error, and no
 * engine is registered.
 *
 * A UMD carries exactly one of `match_symbol` and `criteria`. `match_symbol` is resolved
 * through the native registries when the set is validated. `criteria` is compiled with
 * the JSON Expression Language while the file is read (CompiledCriteria.hpp), and each
 * pack listing the UMD checks its references against the pack's engine; a reference that
 * engine does not publish drops the pack.
 *
 * A UDD carries exactly one of `dispatch_symbol` and the declarative launch keys (`grid`,
 * `block`, `shared_mem_bytes`, `workspace_bytes`, `args_signature`). `dispatch_symbol` is
 * resolved through the native registries when the set is validated, and may not use the
 * reserved name DECLARATIVE_LAUNCH_SYMBOL. The declarative keys are compiled while the file
 * is read (CompiledLaunch.hpp), the UDD takes the reserved name, and each pack listing the
 * UDD checks its references against the pack's engine as for `criteria`.
 *
 * Only fields Descriptors.hpp models are parsed. The RFCs describe more, such as an
 * engine-scoped `criteria` beside `graph_match.nodes` and `features_signature`, which
 * arrive with follow-up RFCs.
 * This loader mirrors the structs exactly, so a new field is a change in both places and
 * nowhere else.
 *
 * Nothing here throws to its caller: a malformed file, unresolved cross-reference, or
 * unregistered native symbol is logged at ERROR naming the file, id and name, and
 * skipped, so one bad descriptor never costs a working engine.
 */
namespace hipdnn_plugin_sdk::ingestor
{

/// One parsed descriptor plus the provenance duplicate resolution needs.
template <typename T>
struct CatalogEntry
{
    T descriptor;
    /// First file that defined this id. Kept for diagnostics (a collision names both
    /// files) and for KernelMatch, which resolves a kernel's relative paths against it.
    /// Collisions are settled by comparing the parsed descriptors, not by reading this
    /// file again.
    std::filesystem::path path;
    /// The root this file was found under. Stamped by settleCatalog when the root's pass
    /// finishes, since that is the one place that already knows both the root and which
    /// entries it contributed -- the seven FileType insert rows do not see the root.
    std::filesystem::path treeRoot;
    bool conflicted = false; ///< two files disagreed; treat as absent
    /// Set once the root this came from is fully read. A later root may add descriptors
    /// beside a settled one but never redefine it: the drop-all rule below exists because
    /// two files inside one root have no defensible order, and two roots do.
    bool settled = false;
};

/// Identity for the two types a per-arch shard ships more than once. Arch is sorted so two
/// files listing the same targets in a different order are one descriptor (and so collide
/// on content) rather than two.
using ArchKey = std::pair<DescriptorId, std::vector<std::string>>;

template <typename T>
using DescriptorMap = std::unordered_map<DescriptorId, CatalogEntry<T>, DescriptorIdHash>;
/// Ordered, unlike the five id-keyed maps: iteration order is the order packs enter a set,
/// and (id, arch) is the only total order available once ids repeat.
using PackMap = std::map<ArchKey, CatalogEntry<KernelDescriptorPack>>;
using KernelMap = std::map<ArchKey, CatalogEntry<KernelDescriptor>>;

/// Every descriptor found under a root, one map per type. Identity is (type, id) for the
/// five id-keyed types: the same GUID naming a UED in one file and a KMD in another is
/// legal and invisible here. Packs and standalone kernels are (type, id, arch), because a
/// per-arch shard ships one id per arch with content built against that arch.
struct DescriptorCatalog
{
    DescriptorMap<MetadataSchema> schemas;
    DescriptorMap<HeuristicDescriptor> heuristics;
    DescriptorMap<EngineDescriptor> engines;
    DescriptorMap<MatchDescriptor> matchers;
    DescriptorMap<DispatchDescriptor> dispatches;
    PackMap packs;
    KernelMap kernels;
};

namespace detail
{

/// Every top-level key a UED may carry, excluding extension keys. This is RFC 0020 §4.2's
/// members and RFC 0021's slot members. The UED JSON Schema's `properties` list the same set.
inline constexpr std::array<std::string_view, 15> UED_KEYS{"version",
                                                           "revision",
                                                           "id",
                                                           "name",
                                                           "sdk_version",
                                                           "sort_kernel_catalog",
                                                           "predict_engine",
                                                           "predict_applicable_kernels",
                                                           "metadata",
                                                           "knobs",
                                                           "behavior_notes",
                                                           "numerical_notes",
                                                           "graph_match",
                                                           "slots",
                                                           "shared_workspace"};

/// The UED keys every file must carry. `metadata` is also required, but only on an unslotted
/// engine; a slotted engine declares it per slot. The rest of UED_KEYS are optional.
inline constexpr std::array<std::string_view, 3> UED_REQUIRED_KEYS{"version", "id", "name"};

/// The two arms of a UED's `graph_match`. An object carries exactly one: the declarative
/// pattern (see CompiledGraphPattern.hpp) or a GraphMatchRegistry symbol.
inline constexpr std::array<std::string_view, 2> GRAPH_MATCH_KEYS{"nodes", "native"};

/// A descriptor file's type, taken from the suffix of its filename. The stem is free-form
/// documentation and is never parsed: `pointwise_add.kdp.json` and `a.kdp.json` are read
/// identically.
inline constexpr std::string_view SUFFIX_KMD = ".kmd.json";
inline constexpr std::string_view SUFFIX_UHD = ".uhd.json";
inline constexpr std::string_view SUFFIX_UED = ".ued.json";
inline constexpr std::string_view SUFFIX_UMD = ".umd.json";
inline constexpr std::string_view SUFFIX_UDD = ".udd.json";
inline constexpr std::string_view SUFFIX_KDP = ".kdp.json";
inline constexpr std::string_view SUFFIX_UKD = ".ukd.json";

struct PackScan;

/// A descriptor file as the walk read it. For every type but the KDP, @c document is the
/// whole file. For the KDP it is the header only -- each `kernelDescriptors` array is
/// empty -- and @c pack holds what the single pass over @c text already parsed.
struct DescriptorFile
{
    const nlohmann::json& document;
    std::string_view text;
    PackScan* pack; ///< the KDP's scan; null for every other type
    const std::filesystem::path& path;
};

/// One row per descriptor file type: the suffix that selects it, the `major.minor` this
/// build accepts per RFC 0017 §4 (per type, not a build-wide pair, so one type reaching
/// 1.1 can't widen what the others accept), whether the walk builds only its header, and
/// the parse-and-insert function. FILE_TYPES itself is assembled further down, once the
/// parse functions its rows name exist.
struct FileType
{
    std::string_view suffix;
    int major;
    int minor;
    bool headerOnly;
    void (*insert)(DescriptorCatalog&, const DescriptorFile&);
};

/// Every string in the format names something -- a descriptor, a symbol, a field, a file
/// -- so an empty one is an authoring mistake, not a value: it would reach EngineRegistrar
/// or the runtime compiler as a blank identifier.
inline std::string
    requireString(const nlohmann::json& object, std::string_view key, const std::string& where)
{
    const auto& value = requireKey(object, key, where);
    if(!value.is_string())
    {
        fail("key '" + std::string(key) + "' in " + where + " must be a string");
    }
    auto text = value.get<std::string>();
    if(text.empty())
    {
        fail("key '" + std::string(key) + "' in " + where + " must not be empty");
    }
    return text;
}

/// A descriptor's declared `major.minor`. Deliberately not `hipdnn_data_sdk::Version`
/// (`major.minor.patch`): RFC 0020 §4.2 spells this field with exactly two components,
/// and the two types gate different things -- this one a file at load, `Version` a graph
/// against an engine at match time.
struct DescriptorVersion
{
    int major = 0;
    int minor = 0;
};

/// The UKD version this build reads. Named here as well as in the UKD row, which reads
/// these, because an inline kernel gates against them from above where FILE_TYPES is
/// assembled. 1.1 added `sources` and 1.2 a packed source's `identity` and launch limits
/// (`max_flat_workgroup_size`, `group_segment_fixed_size`): a reader older than 1.2 skips
/// such a file at the version gate, and parseKernelDescriptor() refuses the keys under a
/// document that declares an older minor. The launch limits joined 1.2 before it shipped,
/// so a 1.2 reader built without them refuses them as unknown keys rather than skipping the
/// file; a pack is loaded only by the provider build that packed it.
inline constexpr int UKD_VERSION_MAJOR = 1;
inline constexpr int UKD_VERSION_MINOR = 2;
/// The first UKD minor that may carry `sources`.
inline constexpr int UKD_SOURCES_MINOR = 1;
/// The first UKD minor whose packed sources may carry `identity`.
inline constexpr int UKD_IDENTITY_MINOR = 2;
/// The first UKD minor whose packed sources may carry `max_flat_workgroup_size` and
/// `group_segment_fixed_size`.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
inline constexpr int UKD_LAUNCH_LIMITS_MINOR = 2;

/// Parses `<major>.<minor>` as two separate integers, not a decimal fraction: RFC 0020
/// §11.1 compares them as integers, so `1.10` is newer than `1.9` -- reading the field as
/// a float would order those two backwards.
inline DescriptorVersion parseDescriptorVersion(const std::string& text, const std::string& where)
{
    const std::string_view all{text};
    const auto dot = all.find('.');
    // Nine digits keeps the stoi calls below inside int without a range check of their
    // own; a version component that long is a malformed file, not a real generation.
    const auto isDigits = [](std::string_view part) {
        return !part.empty() && part.size() <= 9
               && std::all_of(
                   part.begin(), part.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
    };
    if(dot == std::string_view::npos || !isDigits(all.substr(0, dot))
       || !isDigits(all.substr(dot + 1)))
    {
        fail("key 'version' in " + where + " must be '<major>.<minor>' with numeric halves, not '"
             + text + "'");
    }

    DescriptorVersion version;
    version.major = std::stoi(text.substr(0, dot));
    version.minor = std::stoi(text.substr(dot + 1));
    return version;
}

/// Checks that the value of @p key has the shape `hashlib.sha256(...).hexdigest()` produces:
/// exactly 64 characters of `[0-9a-f]`. Lowercase only -- the packer emits nothing else.
///
/// A maintainability guard, not a security control: descriptor and archive travel together,
/// so anyone able to substitute one can rewrite the other. What it catches is a truncated,
/// misspelled, or wrong-algorithm digest, at parse time and with a locator.
inline void
    requireSha256Shape(const std::string& text, const std::string& key, const std::string& where)
{
    const auto isLowerHex
        = [](unsigned char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    if(text.size() != 64 || !std::all_of(text.begin(), text.end(), isLowerHex))
    {
        fail("key '" + key + "' in " + where
             + " must be 64 lowercase hex characters, as sha256 hexdigest, not '" + text + "'");
    }
}

/// RFC 0017 §4's accept rule, run for every descriptor before its body is parsed and
/// ahead of the catalog insert: RFC 0020 §13.2.1 requires an unsupported-version UED to
/// drop for its version alone and leave the descriptors it would have collided with
/// standing.
///
/// Serves every descriptor, file or not, so @p where is the caller's locator: a file names
/// itself by path, an inline `kernelDescriptors` entry by its position in a pack.
inline bool versionIsSupported(const nlohmann::json& document,
                               int major,
                               int minor,
                               const std::string& where)
{
    // requireKey() inside requireString() fails a missing `version` with this same key and
    // locator, so there is no presence check here.
    const auto version = parseDescriptorVersion(requireString(document, "version", where), where);
    if(version.major != major || version.minor > minor)
    {
        // Warning, not error: a descriptor from a newer toolchain landing beside an older
        // provider is a version skew the operator can act on, not a malformed file.
        HIPDNN_PLUGIN_LOG_WARN("descriptor loader: " << where << " declares version "
                                                     << version.major << "." << version.minor
                                                     << "; this build reads " << major << "."
                                                     << minor << " and earlier minors; skipping");
        return false;
    }
    return true;
}

/// Authored semantic revision. The file-format version is admitted separately.
inline hipdnn_data_sdk::utilities::Version declaredRevisionOf(const nlohmann::json& root,
                                                              const std::string& where)
{
    const auto found = root.find("revision");
    if(found == root.end())
    {
        return {1, 0, 0};
    }
    const auto parsed
        = parseDescriptorVersion(requireString(root, "revision", where), where + " revision");
    return {parsed.major, parsed.minor, 0};
}

/// RFC 0021 §9: the slot members (`slots`, `shared_workspace`, a pack's `slot`) exist from
/// format 1.1. The loader accepts both versions, so a 1.0-labelled document carrying one is a
/// mislabelled file, rejected here rather than read as if it were 1.1.
inline void requireSlotVersion(const nlohmann::json& document,
                               std::string_view member,
                               const std::string& where)
{
    const auto text = requireString(document, "version", where);
    if(parseDescriptorVersion(text, where).minor < 1)
    {
        fail(where + " declares version " + text + " but uses slot member '" + std::string(member)
             + "'; slot members require version 1.1");
    }
}

/// RFC 0021 §4: `^[a-z][a-z0-9_]*$`, and never `global`, which RFC 0004 reserves for
/// engine-wide knobs.
inline void requireSlotName(const std::string& name, const std::string& where)
{
    if(!uhd::parser_detail::hasSlotNameForm(name))
    {
        fail("slot name '" + name + "' in " + where + " must match ^[a-z][a-z0-9_]*$");
    }
    if(name == "global")
    {
        fail("slot name 'global' in " + where + " is reserved for engine-wide knobs");
    }
}

inline DescriptorId
    requireId(const nlohmann::json& object, std::string_view key, const std::string& where)
{
    const auto text = requireString(object, key, where);
    try
    {
        return hipdnn_flatbuffers_sdk::utilities::parseUuid(text);
    }
    catch(const std::invalid_argument& error)
    {
        fail("key '" + std::string(key) + "' in " + where + " is not a UUID: " + error.what());
    }
}

/// RFC 0020 §4.2: the engine name is a scoped `namespace:local` identifier, because it is
/// hashed into the 64-bit engine-id space and must be globally unique -- an unscoped
/// "pointwise" is exactly the name two vendors both pick.
inline void requireScopedName(const std::string& name, const std::string& where)
{
    const auto colon = name.find(':');
    const auto isNameChar
        = [](unsigned char c) { return std::isalnum(c) != 0 || c == '_' || c == '.' || c == '-'; };
    if(colon == std::string::npos || colon == 0 || colon + 1 == name.size()
       || !std::all_of(
           name.begin(), name.end(), [&](unsigned char c) { return c == ':' || isNameChar(c); })
       || name.find(':', colon + 1) != std::string::npos)
    {
        fail("engine name '" + name + "' in " + where
             + " must be a scoped 'namespace:local' name matching"
               " ^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+$");
    }
}

/// An absent array key means an empty list, which is what every optional list-valued
/// descriptor field defaults to.
inline std::vector<std::string> optionalStringArray(const nlohmann::json& object,
                                                    std::string_view key,
                                                    const std::string& where)
{
    std::vector<std::string> values;
    const auto it = object.find(std::string(key));
    if(it == object.end())
    {
        return values;
    }
    if(!it->is_array())
    {
        fail("key '" + std::string(key) + "' in " + where + " must be an array of strings");
    }
    for(const auto& element : *it)
    {
        if(!element.is_string())
        {
            fail("key '" + std::string(key) + "' in " + where + " must be an array of strings");
        }
        values.push_back(element.get<std::string>());
    }
    return values;
}

inline MetadataType metadataTypeFromString(const std::string& text, const std::string& where)
{
    if(text == "bool")
    {
        return MetadataType::BOOL;
    }
    if(text == "int")
    {
        return MetadataType::INT;
    }
    if(text == "float")
    {
        return MetadataType::FLOAT;
    }
    if(text == "string")
    {
        return MetadataType::STRING;
    }
    if(text == "int_list")
    {
        return MetadataType::INT_LIST;
    }
    fail("unknown metadata type '" + text + "' in " + where);
}

inline UhdAdapter uhdAdapterFromString(const std::string& text, const std::string& where)
{
    if(text == "static_order")
    {
        return UhdAdapter::STATIC_ORDER;
    }
    if(text == "native")
    {
        return UhdAdapter::NATIVE;
    }
    if(text == "tree_data")
    {
        return UhdAdapter::TREE_DATA;
    }
    if(text == "table")
    {
        return UhdAdapter::TABLE;
    }
    if(text == "custom_library")
    {
        return UhdAdapter::CUSTOM_LIBRARY;
    }
    if(text == "mlp_data")
    {
        return UhdAdapter::MLP_DATA;
    }
    if(text == "linear_data")
    {
        return UhdAdapter::LINEAR_DATA;
    }
    // `onnx` (RFC 0019 §7) is rejected by name: makeUhdAdapter cannot build it, so a
    // descriptor naming it would silently rank by declared order.
    fail("unknown or unsupported UHD adapter '" + text + "' in " + where
         + " (expected static_order, native, tree_data, table, linear_data, mlp_data or "
           "custom_library)");
}

inline MatchScope matchScopeFromString(const std::string& text, const std::string& where)
{
    if(text == "graph")
    {
        return MatchScope::GRAPH;
    }
    if(text == "kernel")
    {
        return MatchScope::KERNEL;
    }
    fail("unknown match scope '" + text + "' in " + where);
}

inline KernelSourceKind kernelSourceKindFromString(const std::string& text,
                                                   const std::string& where)
{
    if(text == "embedded_source")
    {
        return KernelSourceKind::EMBEDDED_SOURCE;
    }
    if(text == "kpack")
    {
        return KernelSourceKind::KPACK;
    }
    if(text == "hsaco_file")
    {
        return KernelSourceKind::HSACO_FILE;
    }
    if(text == "rocke_builder")
    {
        return KernelSourceKind::ROCKE_BUILDER;
    }
    fail("unknown kernel source kind '" + text + "' in " + where);
}

/// Behavior notes are authored as names and mapped here to their transport values. An
/// unknown name is a parse error: reject, never reinterpret. Add further entries when a
/// descriptor needs them.
inline int32_t behaviorNoteFromString(const std::string& text, const std::string& where)
{
    if(text == "runtime_compilation")
    {
        return HIPDNN_BEHAVIOR_NOTE_RUNTIME_COMPILATION;
    }
    if(text == "supports_graph_capture")
    {
        return HIPDNN_BEHAVIOR_NOTE_SUPPORTS_GRAPH_CAPTURE;
    }
    fail("unknown behavior note '" + text + "' in " + where);
}

/// Numerical notes are authored as names and mapped here to their transport values.
/// A descriptor may declare any of the ten cuDNN numerical-note names, lowercase and
/// exact-match; an unknown name is a parse error.
inline int32_t numericalNoteFromString(const std::string& text, const std::string& where)
{
    static constexpr std::array<std::pair<std::string_view, int32_t>, 10> NOTES = {{
        {"tensor_core", HIPDNN_NUMERICAL_NOTE_TENSOR_CORE},
        {"down_convert_inputs", HIPDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS},
        {"reduced_precision_reduction", HIPDNN_NUMERICAL_NOTE_REDUCED_PRECISION_REDUCTION},
        {"fft", HIPDNN_NUMERICAL_NOTE_FFT},
        {"nondeterministic", HIPDNN_NUMERICAL_NOTE_NONDETERMINISTIC},
        {"winograd", HIPDNN_NUMERICAL_NOTE_WINOGRAD},
        {"winograd_tile_4x4", HIPDNN_NUMERICAL_NOTE_WINOGRAD_TILE_4x4},
        {"winograd_tile_6x6", HIPDNN_NUMERICAL_NOTE_WINOGRAD_TILE_6x6},
        {"winograd_tile_13x13", HIPDNN_NUMERICAL_NOTE_WINOGRAD_TILE_13x13},
        {"strict_nan_prop", HIPDNN_NUMERICAL_NOTE_STRICT_NAN_PROP},
    }};
    for(const auto& [name, value] : NOTES)
    {
        if(text == name)
        {
            return value;
        }
    }
    fail("unknown numerical note '" + text + "' in " + where);
}

/// nlohmann reports an unsigned literal above INT64_MAX as an integer, and get<int64_t>()
/// would static_cast it to a negative value. Every integer the format carries is an
/// int64_t, so one that does not fit is rejected rather than silently reinterpreted.
inline int64_t requireInt64(const nlohmann::json& value, const std::string& where)
{
    if(value.is_number_unsigned()
       && value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    {
        fail(where + " is too large for a 64-bit signed integer");
    }
    return value.get<int64_t>();
}

/// A value's JSON kind decides its alternative: boolean -> bool, integer -> int64_t,
/// real -> double, string -> std::string, array of integers -> std::vector<int64_t>.
inline MetadataValue metadataValueFromJson(const nlohmann::json& value, const std::string& where)
{
    if(value.is_boolean())
    {
        return MetadataValue{value.get<bool>()};
    }
    if(value.is_number_integer())
    {
        return MetadataValue{requireInt64(value, where)};
    }
    if(value.is_number_float())
    {
        return MetadataValue{value.get<double>()};
    }
    if(value.is_string())
    {
        return MetadataValue{value.get<std::string>()};
    }
    if(value.is_array())
    {
        std::vector<int64_t> list;
        for(const auto& element : value)
        {
            if(!element.is_number_integer())
            {
                fail(where + " must be an array of integers");
            }
            list.push_back(requireInt64(element, where));
        }
        return MetadataValue{std::move(list)};
    }
    fail(where + " must be a boolean, a number, a string, or an array of integers");
}

/// Widens an authored integer to the double a FLOAT field declares, because JSON writes
/// 1 and 1.0 identically and an author who wrote the former meant the field's type.
/// Every other mismatch is a genuine type error and is left for the caller to report.
inline bool coerceToDeclaredType(MetadataValue& value, MetadataType declared)
{
    if(metadataTypeOf(value) == declared)
    {
        return true;
    }
    if(declared == MetadataType::FLOAT && std::holds_alternative<int64_t>(value))
    {
        value = MetadataValue{static_cast<double>(std::get<int64_t>(value))};
        return true;
    }
    return false;
}

/// Deviates from RFC 0017 §4: the RFC's example field also carries `optional` and spells
/// the default `default`, but MetadataField has neither, so a conforming field is rejected
/// as an unknown key until the struct grows one.
inline MetadataSchema parseMetadataSchema(const nlohmann::json& root, const std::string& where)
{
    requireKnownKeys(root, {"version", "revision", "id", "name", "fields"}, where);

    MetadataSchema schema;
    schema.id = requireId(root, "id", where);
    schema.name = requireString(root, "name", where);
    schema.revision = declaredRevisionOf(root, where);

    const auto& fields = requireKey(root, "fields", where);
    if(!fields.is_array())
    {
        fail("key 'fields' in " + where + " must be an array");
    }
    for(const auto& fieldJson : fields)
    {
        // Nested labels carry the file too: a bare "a 'fields' entry" is unlocatable in a
        // tree of shards all shipping the same filename.
        const std::string entryWhere = "a 'fields' entry in " + where;
        requireObject(fieldJson, entryWhere);
        requireKnownKeys(fieldJson, {"name", "type", "default_value"}, entryWhere);

        MetadataField field;
        field.name = requireString(fieldJson, "name", entryWhere);
        const std::string fieldWhere = "field '" + field.name + "' in " + where;
        field.type
            = metadataTypeFromString(requireString(fieldJson, "type", fieldWhere), fieldWhere);

        if(const auto it = fieldJson.find("default_value"); it != fieldJson.end())
        {
            auto value = metadataValueFromJson(*it, fieldWhere + " default_value");
            if(!coerceToDeclaredType(value, field.type))
            {
                fail(fieldWhere + " has a default_value whose type contradicts its declared type");
            }
            field.defaultValue = std::move(value);
        }
        schema.fields.push_back(std::move(field));
    }
    return schema;
}

inline HeuristicDescriptor parseHeuristicDescriptor(const nlohmann::json& root,
                                                    const std::filesystem::path& path)
{
    const auto config = [&]() {
        try
        {
            return uhd::parseUhdConfig(root, path);
        }
        catch(const std::exception& error)
        {
            fail(error.what());
        }
    }();
    HeuristicDescriptor heuristic;
    heuristic.id = requireId(root, "id", path.string());
    heuristic.name = config.name;
    heuristic.adapter = uhdAdapterFromString(config.adapterType, path.string());
    heuristic.baseDir = path.parent_path();
    heuristic.featuresSignature = config.featuresSignature;
    heuristic.featuresHash = config.featuresHash;
    heuristic.categoricalEncoding = config.categoricalEncoding;
    heuristic.objective = config.objective;
    heuristic.score = {config.scoreMetric, config.scoreCalibrated, config.scoreTransform};
    heuristic.nativeSymbol = config.nativeSymbol;
    heuristic.modelArtifactPath = config.modelArtifactPath;
    heuristic.authoredArtifactPath = config.authoredArtifactPath;
    heuristic.modelHash = config.modelHash;
    heuristic.customLibrarySymbol = config.customLibrarySymbol;
    heuristic.trainedAgainstJson = config.trainedAgainst;
    if(config.trainedAgainst.is_object())
    {
        // Validated by the common UHD parser; opaque here and only compared for equality.
        heuristic.trainedAgainstSelectorRevision
            = config.trainedAgainst.value("selector_revision", std::string{});
        heuristic.trainedAgainstCodegenRevision
            = config.trainedAgainst.value("codegen_revision", std::string{});
    }
    if(config.trainedAgainst.contains("ued"))
    {
        // Validation belongs to the common UHD parser; only adapt its representation.
        const auto dependency = [](const nlohmann::json& value) {
            const hipdnn_data_sdk::utilities::Version version(
                value.at("revision").get<std::string>() + ".0");
            return DescriptorDependency{
                hipdnn_flatbuffers_sdk::utilities::parseUuid(value.at("id").get<std::string>()),
                version};
        };
        HeuristicProvenance provenance;
        provenance.ued = dependency(config.trainedAgainst.at("ued"));
        if(config.trainedAgainst.contains("kmds"))
        {
            for(const auto& entry : config.trainedAgainst.at("kmds"))
            {
                provenance.kmds.push_back({entry.at("slot").get<std::string>(), dependency(entry)});
            }
        }
        else
        {
            provenance.kmd = dependency(config.trainedAgainst.at("kmd"));
        }
        provenance.slot = config.trainedAgainst.value("slot", std::string{});
        for(const auto& matcher : config.trainedAgainst.at("umd"))
        {
            provenance.umd.push_back(dependency(matcher));
        }
        heuristic.trainedAgainst = std::move(provenance);
    }
    return heuristic;
}

/// A gfx base target id: "gfx" then a lowercase base id, and nothing else. A device
/// reports features too (`gfx942:sramecc+:xnack-`) and archMatches stops the candidate
/// at ':', so a bare id matches such a device -- but an authored entry may not carry
/// features. Matching compares target-id text, so a partial id like `gfx942:xnack-`
/// reads as reasonable and matches nothing. LLVM generic targets (`gfx9-4-generic`) are
/// well-formed: the '-' is part of the base id. Catches an authoring typo, which would
/// otherwise disable the pack everywhere with nothing louder than an INFO decline; not
/// an existence check on its own, so an unheard-of but well-formed id still passes here.
/// A generic name absent from the generic target table is rejected separately, by
/// requireArchList.
inline bool isPlausibleArchBaseId(std::string_view value)
{
    constexpr std::string_view PREFIX = "gfx";
    // Lowercase only: a device reports its arch lowercased and the compare is
    // case-sensitive. ':' is absent from the set, which is what rejects a suffix.
    return value.size() > PREFIX.size() && value.compare(0, PREFIX.size(), PREFIX) == 0
           && std::all_of(value.begin() + PREFIX.size(), value.end(), [](unsigned char c) {
                  return (c >= 'a' && c <= 'z') || std::isdigit(c) != 0 || c == '-' || c == '_';
              });
}

/// An arch list as a diagnostic reads it: `[gfx942, gfx950]`, or `any arch` when empty,
/// since an empty list is a claim on everything rather than a claim on nothing.
inline std::string describeArch(const std::vector<std::string>& arch)
{
    if(arch.empty())
    {
        return "any arch";
    }
    std::string text = "[";
    for(const auto& entry : arch)
    {
        if(text.size() > 1)
        {
            text += ", ";
        }
        text += entry;
    }
    return text + "]";
}

/// A device both table entries @p x and @p y cover, or empty.
inline std::string sharedGenericMember(const std::string& x, const std::string& y)
{
    const auto* generic = findGenericTarget(x);
    const std::string& other = generic != nullptr ? y : x;
    if(generic == nullptr)
    {
        generic = findGenericTarget(y);
    }
    if(generic == nullptr)
    {
        return {};
    }
    for(size_t i = 0; i < generic->memberCount; ++i)
    {
        if(entryTier(other, generic->members[i]).has_value())
        {
            return std::string(generic->members[i]);
        }
    }
    return {};
}

/// Why @p kernelArch breaks the generic rules against its pack's @p packArch, or empty: a
/// kernel with its own arch must list every pack generic and only entries the pack lists.
inline std::string genericArchViolation(const std::vector<std::string>& packArch,
                                        const std::vector<std::string>& kernelArch)
{
    const auto lists = [](const std::vector<std::string>& arch, const std::string& entry) {
        return std::find(arch.begin(), arch.end(), entry) != arch.end();
    };
    for(const auto& entry : kernelArch)
    {
        if(isGenericShapedArchName(entry) && !lists(packArch, entry))
        {
            return "declares generic target '" + entry + "', which its pack does not list";
        }
    }
    if(kernelArch.empty())
    {
        return {};
    }
    bool packHasGeneric = false;
    for(const auto& entry : packArch)
    {
        if(isGenericShapedArchName(entry))
        {
            packHasGeneric = true;
            if(!lists(kernelArch, entry))
            {
                return "declares arch " + describeArch(kernelArch)
                       + " without the pack's generic target '" + entry + "'";
            }
        }
    }
    if(packHasGeneric)
    {
        for(const auto& entry : kernelArch)
        {
            if(!lists(packArch, entry))
            {
                return "declares arch '" + entry + "', which its generic-target pack does not list";
            }
        }
    }
    return {};
}

/// `arch`: every entry must be non-empty, non-repeated, and a plausible gfx base id.
/// archSupports is a case-sensitive exact compare, so `""`, `" gfx942"`, or `"gfx94"`
/// would otherwise silently disable the pack everywhere with nothing louder than an
/// INFO decline line to say why. Empty stays legal for the list itself -- that is what
/// "arch-independent" parses as.
inline std::vector<std::string> requireArchList(const nlohmann::json& object,
                                                const std::string& where)
{
    auto values = optionalStringArray(object, "arch", where);
    for(const auto& value : values)
    {
        if(value.empty())
        {
            fail("key 'arch' in " + where + " must not contain an empty string");
        }
        if(!isPlausibleArchBaseId(value))
        {
            std::string message = "key 'arch' in ";
            message += where;
            message += " has '";
            message += value;
            message += value.find(':') == std::string::npos
                           ? "', which is not a bare gfx target id (e.g. 'gfx942')"
                           : "', which carries a feature suffix; name the base target "
                             "(e.g. 'gfx942')";
            fail(message);
        }
    }
    requireNoDuplicates(values, "arch entry", where);
    for(const auto& value : values)
    {
        if(isGenericShapedArchName(value) && findGenericTarget(value) == nullptr)
        {
            std::string message = "key 'arch' in ";
            message += where;
            message += " names '";
            message += value;
            message += "', a generic target absent from the generic target table";
            fail(message);
        }
    }
    for(size_t i = 0; i < values.size(); ++i)
    {
        for(size_t j = i + 1; j < values.size(); ++j)
        {
            if(const auto shared = sharedGenericMember(values[i], values[j]); !shared.empty())
            {
                std::string message = "key 'arch' in ";
                message += where;
                message += " lists '";
                message += values[i];
                message += "' and '";
                message += values[j];
                message += "', which both cover ";
                message += shared;
                fail(message);
            }
        }
    }
    return values;
}

/// Parses a UED's `graph_match` object, which must carry exactly one arm. `nodes` is
/// compiled here against the op-schema registry. `native` stays a symbol until the set is
/// validated.
/// @param where Locates the object in structural errors.
/// @param engine Names the UED in pattern errors. RFC 0020 §15 requires a pattern error to
///        name the UED and the node.
inline GraphMatch parseGraphMatch(const nlohmann::json& object,
                                  const std::string& where,
                                  const std::string& engine)
{
    requireObject(object, where);
    requireKnownKeys(object, GRAPH_MATCH_KEYS, where);
    const auto nodes = object.find("nodes");
    const bool hasNodes = nodes != object.end();
    const bool hasNative = object.contains("native");
    if(hasNodes && hasNative)
    {
        fail(where + " carries both 'nodes' and 'native'; name exactly one");
    }
    if(!hasNodes && !hasNative)
    {
        fail(where + " carries neither 'nodes' nor 'native'; name exactly one");
    }
    if(hasNative)
    {
        return NativeGraphMatch{requireString(object, "native", where)};
    }
    return compileGraphPattern(*nodes, engine);
}

inline EngineDescriptor parseEngineDescriptor(const nlohmann::json& root, const std::string& where)
{
    requireKnownKeys(root, UED_KEYS, where);
    for(const auto key : UED_REQUIRED_KEYS)
    {
        static_cast<void>(requireKey(root, key, where));
    }

    EngineDescriptor engine;
    engine.id = requireId(root, "id", where);
    engine.name = requireString(root, "name", where);
    requireScopedName(engine.name, where);
    engine.revision = declaredRevisionOf(root, where);
    // Roles are independently optional, but an authored role is always an arch map. @p label
    // names where the role is authored: the engine, or one of its slots.
    const auto readRole = [](const nlohmann::json& holder,
                             const char* key,
                             const std::string& label,
                             const auto& readValue) {
        const auto found = holder.find(key);
        if(found == holder.end())
        {
            return;
        }
        if(!found->is_object() || found->empty())
        {
            fail(label + ": '" + key + "' must be a non-empty arch -> id map");
        }
        for(const auto& entry : found->items())
        {
            if(entry.key() != "default" && !isPlausibleArchBaseId(entry.key()))
            {
                fail(label + ": '" + key + "' has an invalid architecture key '" + entry.key()
                     + "'");
            }
            readValue(*found, entry.key());
        }
    };
    // RFC 0019 §3.1: every role maps an arch to a list of UHDs -- the scoring roles one per
    // metric, the candidate generators for the JIT spaces that will consume them. A single id
    // reads as a one-element list.
    const auto readList = [](const char* key,
                             std::map<std::string, std::vector<DescriptorId>>& into,
                             const std::string& label) {
        return [key, &into, &label](const nlohmann::json& role, const std::string& arch) {
            const auto& value = role.at(arch);
            const std::string entryWhere = label + ": '" + key + "' entry for '" + arch + "'";
            auto& ids = into[arch];
            if(value.is_string())
            {
                ids.push_back(requireId(role, arch, label));
                return;
            }
            if(!value.is_array() || value.empty())
            {
                fail(entryWhere + " must be a UUID or a non-empty list of UUIDs");
            }
            for(const auto& element : value)
            {
                if(!element.is_string())
                {
                    fail(entryWhere + " must list UUID strings");
                }
                DescriptorId id{};
                try
                {
                    id = hipdnn_flatbuffers_sdk::utilities::parseUuid(element.get<std::string>());
                }
                catch(const std::invalid_argument& error)
                {
                    fail(entryWhere + " holds a value that is not a UUID: " + error.what());
                }
                // A repeated id would read as a second model (RFC 0020 §4.6, `uniqueItems`).
                if(std::find(ids.begin(), ids.end(), id) != ids.end())
                {
                    fail(entryWhere + " lists " + element.get<std::string>() + " twice");
                }
                ids.push_back(id);
            }
        };
    };

    // RFC 0021 §4: with `slots` present the selection members move into the slots, so none
    // of them may stay on the engine.
    const bool slotted = root.contains("slots");
    if(slotted)
    {
        requireSlotVersion(root, "slots", where);
        for(const char* member :
            {"metadata", "sort_kernel_catalog", "knobs", "predict_applicable_kernels"})
        {
            if(root.contains(member))
            {
                fail("key '" + std::string(member) + "' in " + where
                     + " must not appear beside 'slots'; declare it per slot");
            }
        }
    }

    readRole(root,
             "sort_kernel_catalog",
             where,
             readList("sort_kernel_catalog", engine.sortKernelCatalog, where));
    readRole(
        root, "predict_engine", where, readList("predict_engine", engine.predictEngine, where));
    readRole(root,
             "predict_applicable_kernels",
             where,
             readList("predict_applicable_kernels", engine.predictApplicableKernels, where));

    if(slotted)
    {
        const auto& slots = root.at("slots");
        if(!slots.is_array() || slots.empty())
        {
            fail("key 'slots' in " + where + " must be a non-empty array of slots");
        }
        for(size_t index = 0; index < slots.size(); ++index)
        {
            const auto& slotJson = slots[index];
            const std::string entryWhere = "slots[" + std::to_string(index) + "] in " + where;
            requireObject(slotJson, entryWhere);
            requireKnownKeys(
                slotJson, {"name", "metadata", "sort_kernel_catalog", "knobs"}, entryWhere);

            SlotDescriptor slot;
            slot.name = requireString(slotJson, "name", entryWhere);
            requireSlotName(slot.name, where);
            if(std::any_of(
                   engine.slots.begin(),
                   engine.slots.end(),
                   [&slot](const SlotDescriptor& earlier) { return earlier.name == slot.name; }))
            {
                fail("slot name '" + slot.name + "' is declared more than once in " + where);
            }
            const std::string slotWhere = where + " slot '" + slot.name + "'";
            slot.metadataSchemaId = requireId(slotJson, "metadata", slotWhere);
            readRole(slotJson,
                     "sort_kernel_catalog",
                     slotWhere,
                     readList("sort_kernel_catalog", slot.sortKernelCatalog, slotWhere));
            slot.knobs = optionalStringArray(slotJson, "knobs", slotWhere);
            requireNoDuplicates(slot.knobs, "knob", slotWhere);
            engine.slots.push_back(std::move(slot));
        }
    }
    else
    {
        engine.metadataSchemaId = requireId(root, "metadata", where);
        engine.knobs = optionalStringArray(root, "knobs", where);
        requireNoDuplicates(engine.knobs, "knob", where);
    }

    const auto behaviorNotes = optionalStringArray(root, "behavior_notes", where);
    requireNoDuplicates(behaviorNotes, "behavior note", where);
    for(const auto& note : behaviorNotes)
    {
        engine.behaviorNotes.push_back(behaviorNoteFromString(note, where));
    }

    // An absent key leaves numericalNotes unset (no claim); an authored list, even an
    // empty one, is the engine's explicit claim.
    if(root.contains("numerical_notes"))
    {
        const auto numericalNotes = optionalStringArray(root, "numerical_notes", where);
        requireNoDuplicates(numericalNotes, "numerical note", where);
        std::vector<int32_t> mapped;
        mapped.reserve(numericalNotes.size());
        for(const auto& note : numericalNotes)
        {
            mapped.push_back(numericalNoteFromString(note, where));
        }
        engine.numericalNotes = std::move(mapped);
    }

    // The graph schema this engine's descriptors were authored against. Absent leaves
    // the struct's baseline default, so an engine declaring nothing behaves as it did
    // before the field existed. Gating is match-time and belongs to the engine
    // (Descriptors.hpp); the loader only carries the value.
    if(const auto it = root.find("sdk_version"); it != root.end())
    {
        try
        {
            engine.sdkVersion
                = hipdnn_data_sdk::utilities::Version{requireString(root, "sdk_version", where)};
        }
        catch(const std::invalid_argument& error)
        {
            fail("key 'sdk_version' in " + where + " is not a version: " + error.what());
        }
    }

    // Without `graph_match`, the engine binds nothing and its packs' UMDs alone decide
    // whether it applies. Parsed last so a pattern error can name the engine.
    if(const auto it = root.find("graph_match"); it != root.end())
    {
        const auto described
            = describeDescriptor("engine", engine.name, engine.id) + " in " + where;
        auto graphMatch = parseGraphMatch(*it, where + " graph_match", described);
        if(auto* native = std::get_if<NativeGraphMatch>(&graphMatch))
        {
            engine.graphMatchNativeSymbol = std::move(native->symbol);
        }
        else if(auto* pattern
                = std::get_if<std::shared_ptr<const CompiledGraphPattern>>(&graphMatch))
        {
            engine.graphMatchPattern = std::move(*pattern);
        }
    }

    // RFC 0021 §6: the bound token holding the shared workspace region's size. Only a slotted
    // engine has a shared region, and only a native graph match can publish the token.
    if(root.contains("shared_workspace"))
    {
        requireSlotVersion(root, "shared_workspace", where);
        if(!slotted)
        {
            fail("key 'shared_workspace' in " + where + " requires 'slots'");
        }
        engine.sharedWorkspaceToken = requireString(root, "shared_workspace", where);
        if(engine.graphMatchNativeSymbol.empty())
        {
            fail("key 'shared_workspace' in " + where + " requires a native graph_match");
        }
    }
    return engine;
}

inline MatchDescriptor parseMatchDescriptor(const nlohmann::json& root, const std::string& where)
{
    // `kernel_fields` and `allow_override_shape` (RFC 0018 A.1) are deliberately
    // unsupported and fail as unknown keys; see the file header.
    requireKnownKeys(
        root, {"version", "revision", "id", "name", "scope", "match_symbol", "criteria"}, where);

    MatchDescriptor matcher;
    matcher.id = requireId(root, "id", where);
    matcher.name = requireString(root, "name", where);
    matcher.scope = matchScopeFromString(requireString(root, "scope", where), where);
    // One that declares neither states no check; one that declares both hides a
    // conjunction a pack states by listing two matchers (RFC 0018 A.1).
    const bool native = root.contains("match_symbol");
    if(native == root.contains("criteria"))
    {
        fail(where + " must declare exactly one of 'match_symbol' and 'criteria'");
    }
    if(native)
    {
        matcher.matchSymbol = requireString(root, "match_symbol", where);
    }
    else
    {
        matcher.criteriaJson = root.at("criteria");
        matcher.criteria
            = compileCriteria(matcher.criteriaJson, matcher.scope, "key 'criteria' in " + where);
    }
    matcher.revision = declaredRevisionOf(root, where);
    return matcher;
}

/// The keys a UDD's declarative arm may carry. `launches` and `intermediates` are listed so
/// compileLaunch refuses them as not supported yet rather than as unknown keys.
inline constexpr std::array<std::string_view, 7> UDD_DECLARATIVE_KEYS = {"grid",
                                                                         "block",
                                                                         "shared_mem_bytes",
                                                                         "workspace_bytes",
                                                                         "args_signature",
                                                                         "launches",
                                                                         "intermediates"};

inline DispatchDescriptor parseDispatchDescriptor(const nlohmann::json& root,
                                                  const std::string& where)
{
    std::vector<std::string_view> known{"version", "id", "name", "dispatch_symbol"};
    known.insert(known.end(), UDD_DECLARATIVE_KEYS.begin(), UDD_DECLARATIVE_KEYS.end());
    requireKnownKeys(root, known.data(), known.data() + known.size(), where);

    DispatchDescriptor dispatch;
    dispatch.id = requireId(root, "id", where);
    dispatch.name = requireString(root, "name", where);
    // A UDD that declares neither arm says nothing about how to launch; one that declares
    // both leaves two launches for one kernel.
    const bool native = root.contains("dispatch_symbol");
    const bool declarative
        = std::any_of(std::begin(UDD_DECLARATIVE_KEYS),
                      std::end(UDD_DECLARATIVE_KEYS),
                      [&root](std::string_view key) { return root.contains(key); });
    if(native == declarative)
    {
        fail(where
             + " must declare exactly one of 'dispatch_symbol' and the declarative launch keys"
               " ('grid', 'block', 'shared_mem_bytes', 'workspace_bytes', 'args_signature')");
    }
    if(native)
    {
        dispatch.dispatchSymbol = requireString(root, "dispatch_symbol", where);
        // The reserved name belongs to the handler that runs every declarative launch; an
        // authored UDD naming it would run that handler with no compiled launch.
        const std::string_view symbol = dispatch.dispatchSymbol;
        const bool reserved
            = symbol.substr(0, DECLARATIVE_LAUNCH_SYMBOL.size()) == DECLARATIVE_LAUNCH_SYMBOL
              && (symbol.size() == DECLARATIVE_LAUNCH_SYMBOL.size()
                  || symbol[DECLARATIVE_LAUNCH_SYMBOL.size()] == '.');
        if(reserved)
        {
            fail(where + " names dispatch_symbol '" + dispatch.dispatchSymbol
                 + "', which is reserved for declarative launches");
        }
    }
    else
    {
        dispatch.launch = compileLaunch(root, dispatch.name, "UDD in " + where);
        dispatch.launchJson = dispatch.launch->source();
        dispatch.dispatchSymbol = std::string(DECLARATIVE_LAUNCH_SYMBOL);
    }
    return dispatch;
}

/// Reads `signature`: the packager-derived list of arguments the host is expected to
/// marshal, one object per argument in declaration order.
///
/// Shape-checked rather than merely type-checked, for the reason requireSha256Shape is: a
/// field nothing validates is a field that can drift into nonsense and still load. `name`
/// is the one optional key, because clang emits argument names for some producers and not
/// others -- requiring it would make every HIP-compiled kernel unloadable. An empty array
/// is accepted and means a kernel taking no arguments; that is why the key itself is
/// required, since absence would otherwise be indistinguishable from it.
inline std::vector<KernelArgument> requireKernelSignature(const nlohmann::json& object,
                                                          const std::string& where)
{
    const auto& value = requireKey(object, "signature", where);
    if(!value.is_array())
    {
        fail("key 'signature' in " + where + " must be an array of argument objects");
    }

    // Sizes and offsets are kernarg-segment quantities: unsigned, and small. A negative or
    // out-of-range value is a broken producer, not a large kernel.
    const auto requireUint32
        = [](const nlohmann::json& entry, std::string_view key, const std::string& entryWhere) {
              const auto& field = requireKey(entry, key, entryWhere);
              if(!field.is_number_unsigned())
              {
                  fail("key '" + std::string(key) + "' in " + entryWhere
                       + " must be a non-negative integer");
              }
              const auto raw = field.get<uint64_t>();
              if(raw > std::numeric_limits<uint32_t>::max())
              {
                  fail("key '" + std::string(key) + "' in " + entryWhere
                       + " is too large for a kernel argument");
              }
              return static_cast<uint32_t>(raw);
          };

    std::vector<KernelArgument> signature;
    signature.reserve(value.size());
    for(std::size_t index = 0; index < value.size(); ++index)
    {
        // Positional, because argument lists are compared positionally and an index is the
        // only locator an unnamed argument has.
        const std::string entryWhere = where + " signature[" + std::to_string(index) + "]";
        const auto& entry = value[index];
        requireObject(entry, entryWhere);
        requireKnownKeys(entry, {"kind", "size", "offset", "name"}, entryWhere);

        KernelArgument argument;
        argument.kind = requireString(entry, "kind", entryWhere);
        argument.size = requireUint32(entry, "size", entryWhere);
        argument.offset = requireUint32(entry, "offset", entryWhere);
        if(entry.contains("name"))
        {
            // requireString rejects the empty string, which is what keeps "omitted" and
            // "named nothing" from collapsing into the same parsed value.
            argument.name = requireString(entry, "name", entryWhere);
        }
        signature.push_back(std::move(argument));
    }
    return signature;
}

/// Reads `max_flat_workgroup_size` and `group_segment_fixed_size`: the limits the packager
/// read out of the code object's metadata for the kernel (KernelLaunchLimits). Both or
/// neither, because the packager records them together; neither leaves the limits zero, the
/// value that says none were recorded. `max_flat_workgroup_size` is at least 1, since no
/// kernel runs a workgroup of zero work-items.
inline KernelLaunchLimits parseKernelLaunchLimits(const nlohmann::json& object,
                                                  const std::string& where)
{
    const bool hasMaxFlat = object.contains("max_flat_workgroup_size");
    const bool hasStatic = object.contains("group_segment_fixed_size");
    if(hasMaxFlat != hasStatic)
    {
        fail(where
             + " must carry both 'max_flat_workgroup_size' and 'group_segment_fixed_size', "
               "or neither; it carries only '"
             + (hasMaxFlat ? "max_flat_workgroup_size" : "group_segment_fixed_size") + "'");
    }
    KernelLaunchLimits limits;
    if(!hasMaxFlat)
    {
        return limits;
    }
    const auto requireUint32 = [&object, &where](std::string_view key, uint64_t lowest) {
        const auto& field = object.at(std::string(key));
        if(!field.is_number_unsigned() || field.get<uint64_t>() < lowest
           || field.get<uint64_t>() > std::numeric_limits<uint32_t>::max())
        {
            fail("key '" + std::string(key) + "' in " + where + " must be an integer in ["
                 + std::to_string(lowest) + ", "
                 + std::to_string(std::numeric_limits<uint32_t>::max()) + "]");
        }
        return static_cast<uint32_t>(field.get<uint64_t>());
    };
    limits.maxFlatWorkgroupSize = requireUint32("max_flat_workgroup_size", 1);
    limits.staticSharedMemBytes = requireUint32("group_segment_fixed_size", 0);
    return limits;
}

inline KernelSource parseKernelSource(const nlohmann::json& root, const std::string& where)
{
    requireObject(root, where);
    // The union of every kind's keys, checked ahead of the kind switch so that a key
    // belonging to a kind this build cannot dispatch fails with the honest "no
    // implementation yet" below rather than a misleading "unknown key".
    requireKnownKeys(root,
                     {"kind",
                      "source_file",
                      "entry_point",
                      "library",
                      "toc_key",
                      "symbol",
                      "sha256",
                      "signature",
                      "identity",
                      "max_flat_workgroup_size",
                      "group_segment_fixed_size"},
                     where);

    KernelSource source;
    const std::string kindText = requireString(root, "kind", where);
    source.kind = kernelSourceKindFromString(kindText, where);
    // Kinds are accepted only where an adapter can call them: the dispatch handler never
    // inspects source.kind, so accepting one it cannot serve would let applicability
    // advertise a kernel that throws at plan-build time instead of failing cleanly at load.
    if(source.kind == KernelSourceKind::EMBEDDED_SOURCE)
    {
        // Not cross-checked against the provider's embedded kernel map: that map is
        // provider-specific with no plugin_sdk-level registry to check against. A
        // typo'd source_file/entry_point reaches getKernelSrc() and throws at
        // plan-build time -- the same late-failure mode the match/dispatch/score
        // pre-flight in loadValidatedDescriptorSets() closes for those three. Not
        // closed here without a provider-populated registry to query.
        source.sourceFile = requireString(root, "source_file", where);
        source.entryPoint = requireString(root, "entry_point", where);
    }
    else if(source.kind == KernelSourceKind::KPACK)
    {
        // All five are mandatory: the packager emits them together, and an adapter needs
        // every one of them to name a code object and vouch for it. Only sha256, signature
        // and the optional identity and launch limits are checked past non-empty, and only
        // for shape -- see requireSha256Shape, requireKernelSignature and
        // parseKernelLaunchLimits.
        source.library = requireString(root, "library", where);
        source.tocKey = requireString(root, "toc_key", where);
        source.symbol = requireString(root, "symbol", where);
        source.sha256 = requireString(root, "sha256", where);
        requireSha256Shape(source.sha256, "sha256", where);
        source.signature = requireKernelSignature(root, where);
        // Optional: the packager stamps it only on a code object it compiled from rocKE IR.
        if(root.contains("identity"))
        {
            source.identity = requireString(root, "identity", where);
            requireSha256Shape(source.identity, "identity", where);
        }
        // Optional: a pack from an older packager records none, and then only the device's
        // limits are checked (launchLimitError()).
        source.launchLimits = parseKernelLaunchLimits(root, where);
    }
    else
    {
        fail("kernel source kind '" + kindText + "' in " + where
             + " has no implementation yet; only 'embedded_source' and 'kpack' can be dispatched");
    }
    return source;
}

/// A launch name is a lowercase identifier, `^[a-z][a-z0-9_]*$`: the rule
/// `rocke.helpers.KernelModule` enforces on the producing side for a role. It names a
/// launch in a diagnostic and in a native pack's lookup, never a path or a symbol.
inline bool isLaunchName(std::string_view name)
{
    const auto isLower = [](unsigned char c) { return c >= 'a' && c <= 'z'; };
    const auto isDigit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    return !name.empty() && isLower(static_cast<unsigned char>(name.front()))
           && std::all_of(name.begin(), name.end(), [&](unsigned char c) {
                  return isLower(c) || isDigit(c) || c == '_';
              });
}

/// The `sources` map of a multi-launch UKD: at least two entries, each a launch name
/// mapped to a complete `kpack` kernel source. One entry says what `kernel_source` says, so
/// it is refused rather than accepted as a second spelling of one fact. Entries may share a
/// library and toc_key (one module, several kernels) and may even name the same symbol: a
/// kernel run twice with different arguments is one entry per launch.
///
/// A repeated key is not detected here: the DOM keeps the last value, as it does for every
/// other descriptor object, and the packer never emits one.
inline std::map<std::string, KernelSource> parseKernelSources(const nlohmann::json& root,
                                                              const std::string& where)
{
    requireObject(root, where);
    if(root.size() < 2)
    {
        fail("key 'sources' in " + where + " must hold at least two launches, not "
             + std::to_string(root.size()) + "; a single launch is spelled 'kernel_source'");
    }

    std::map<std::string, KernelSource> sources;
    for(const auto& item : root.items())
    {
        const std::string& name = item.key();
        if(!isLaunchName(name))
        {
            std::string message = "launch name '";
            message += name;
            message += "' in ";
            message += where;
            message += " must be a lowercase identifier matching ^[a-z][a-z0-9_]*$";
            fail(message);
        }
        std::string entryWhere = where;
        entryWhere += " launch '";
        entryWhere += name;
        entryWhere += '\'';
        auto source = parseKernelSource(item.value(), entryWhere);
        if(source.kind != KernelSourceKind::KPACK)
        {
            fail(entryWhere
                 + " must be a 'kpack' kernel source: the launches of one kernel are "
                   "exported by a packed code object");
        }
        sources.emplace(name, std::move(source));
    }
    return sources;
}

/// UKD: one launchable kernel, in either spelling -- alone in a `.ukd.json`, or inline in
/// a KDP's `kernelDescriptors`. One function because there is one schema; @p entryLabel is
/// the caller's locator. A file exists so a kernel can ship separately from the pack that
/// binds it, or be shared by packs of different engines.
///
/// Callers gate `version` before calling this: the FILE_TYPES walk for a file,
/// parseInlineKernelDescriptor() for an entry. A new caller must gate too, or it reads a
/// descriptor this build may not understand. The one rule checked here is the one that
/// depends on the document's own version: `sources` needs UKD 1.1.
/// `arch` is optional in both spellings: the devices this one kernel runs on, which must
/// stay within what its pack claims. Absent, it inherits the pack.
inline KernelDescriptor parseKernelDescriptor(const nlohmann::json& root,
                                              const std::string& entryLabel)
{
    requireKnownKeys(
        root,
        {"version", "id", "name", "kernel_source", "sources", "metadata", "priority", "arch"},
        entryLabel);

    KernelDescriptor kernel;
    kernel.id = requireId(root, "id", entryLabel);
    kernel.name = requireString(root, "name", entryLabel);
    const std::string where = "kernel '" + kernel.name + "'";
    const bool hasSource = root.contains("kernel_source");
    const bool hasSources = root.contains("sources");
    if(hasSource == hasSources)
    {
        fail(where
             + " must carry exactly one of 'kernel_source' (one launch) or 'sources' "
               "(several launches), "
             + std::string(hasSource ? "not both" : "and carries neither"));
    }
    const auto requireMinor = [&](int minor, const std::string& carried) {
        const auto version
            = parseDescriptorVersion(requireString(root, "version", entryLabel), entryLabel);
        if(version.minor < minor)
        {
            fail(where + " carries " + carried + ", which needs UKD "
                 + std::to_string(UKD_VERSION_MAJOR) + "." + std::to_string(minor)
                 + "; its version says " + std::to_string(version.major) + "."
                 + std::to_string(version.minor));
        }
    };
    if(hasSources)
    {
        requireMinor(UKD_SOURCES_MINOR, "'sources'");
        kernel.sources = parseKernelSources(root.at("sources"), where + " sources");
    }
    else
    {
        kernel.source = parseKernelSource(root.at("kernel_source"), where + " kernel_source");
    }
    const auto identified
        = !kernel.source.identity.empty()
          || std::any_of(kernel.sources.begin(), kernel.sources.end(), [](const auto& launch) {
                 return !launch.second.identity.empty();
             });
    if(identified)
    {
        requireMinor(UKD_IDENTITY_MINOR, "a source 'identity'");
    }
    const auto limited
        = kernel.source.launchLimits != KernelLaunchLimits{}
          || std::any_of(kernel.sources.begin(), kernel.sources.end(), [](const auto& launch) {
                 return launch.second.launchLimits != KernelLaunchLimits{};
             });
    if(limited)
    {
        requireMinor(UKD_LAUNCH_LIMITS_MINOR,
                     "a source 'max_flat_workgroup_size' and 'group_segment_fixed_size'");
    }

    if(const auto it = root.find("metadata"); it != root.end())
    {
        requireObject(*it, where + " metadata");
        for(const auto& item : it->items())
        {
            // Parsed by JSON kind only. The values are checked and coerced against the
            // engine's KMD during set resolution, which is the first point the schema is
            // known.
            kernel.metadata.emplace(
                item.key(),
                metadataValueFromJson(item.value(), where + " metadata '" + item.key() + "'"));
        }
    }

    if(const auto it = root.find("priority"); it != root.end())
    {
        if(!it->is_number_integer())
        {
            fail(where + " priority must be an integer");
        }
        kernel.priority = requireInt64(*it, where + " priority");
    }

    kernel.arch = requireArchList(root, entryLabel);
    return kernel;
}

/// A kernel spelled inside its pack: the same descriptor, plus the locator and the version
/// gate a file gets from the walk instead. Takes the pack's file, so a diagnostic about an
/// inline kernel names the file it is spelled in rather than only its shape.
///
/// The rest of the descriptor is only validated if the version is acceptable.
inline std::optional<KernelDescriptor> parseInlineKernelDescriptor(const nlohmann::json& root,
                                                                   const std::string& packWhere)
{
    const std::string where = "a 'kernelDescriptors' entry in " + packWhere;
    requireObject(root, where);
    if(!versionIsSupported(root, UKD_VERSION_MAJOR, UKD_VERSION_MINOR, where))
    {
        return std::nullopt;
    }
    return parseKernelDescriptor(root, where);
}

/// A UUID string from an array-valued key, with the key named in any failure. Shared by
/// `matchers` and the bare-id form of `kernelDescriptors`.
inline DescriptorId
    requireUuidEntry(const nlohmann::json& value, const char* key, const std::string& where)
{
    if(!value.is_string())
    {
        fail("key '" + std::string(key) + "' in " + where + " must be an array of UUID strings");
    }
    try
    {
        return hipdnn_flatbuffers_sdk::utilities::parseUuid(value.get<std::string>());
    }
    catch(const std::invalid_argument& error)
    {
        fail("key '" + std::string(key) + "' in " + where
             + " holds a value that is not a UUID: " + error.what());
    }
}

/// Everything a KDP declares except its kernels. The header rules run against the whole
/// document root, `kernelDescriptors` included -- the key must be present and an array --
/// but its elements are left to addPackKernelEntry(), so a header whose kernels array is
/// empty, as the scan builds it, reads the same as the full document.
inline KernelDescriptorPack parseKernelDescriptorPackHeader(const nlohmann::json& root,
                                                            const std::string& where)
{
    requireKnownKeys(root,
                     {"version",
                      "id",
                      "name",
                      "arch",
                      "matchers",
                      "engine",
                      "dispatch",
                      "slot",
                      "kernelDescriptors"},
                     where);

    KernelDescriptorPack pack;
    pack.id = requireId(root, "id", where);
    pack.name = requireString(root, "name", where);
    pack.engineId = requireId(root, "engine", where);
    pack.dispatchId = requireId(root, "dispatch", where);
    pack.arch = requireArchList(root, where);
    // RFC 0021 §4: the slot this pack's kernels serve. Whether it is required depends on the
    // engine, which only resolution can see.
    if(root.contains("slot"))
    {
        requireSlotVersion(root, "slot", where);
        pack.slot = requireString(root, "slot", where);
        requireSlotName(pack.slot, where);
    }

    const auto& matcherIds = requireKey(root, "matchers", where);
    if(!matcherIds.is_array())
    {
        fail("key 'matchers' in " + where + " must be an array of UUID strings");
    }
    for(const auto& matcherId : matcherIds)
    {
        pack.matcherIds.push_back(requireUuidEntry(matcherId, "matchers", where));
    }

    if(!requireKey(root, "kernelDescriptors", where).is_array())
    {
        fail("key 'kernelDescriptors' in " + where + " must be an array");
    }
    return pack;
}

/// One element of a KDP's `kernelDescriptors`, in document order.
inline void addPackKernelEntry(KernelDescriptorPack& pack,
                               const nlohmann::json& entry,
                               const std::string& where)
{
    // A string references a standalone `.ukd.json` by id, resolved once the whole tree
    // is read; an object is the kernel itself. Anything else fails as a malformed
    // entry, since only these two spellings name a kernel.
    if(entry.is_string())
    {
        pack.kernelIds.push_back(requireUuidEntry(entry, "kernelDescriptors", where));
        return;
    }
    auto kernel = parseInlineKernelDescriptor(entry, where);
    if(!kernel)
    {
        return;
    }
    // Checked here rather than at resolution, because an inline kernel has exactly
    // one parent and it is already parsed: a kernel reaching past its pack is a
    // property of this file alone, so it fails the file instead of every pack that
    // might bind it.
    if(!archCovers(pack.arch, kernel->arch))
    {
        fail("kernel '" + kernel->name + "' in " + where + " declares arch "
             + describeArch(kernel->arch) + ", which reaches past the pack's "
             + describeArch(pack.arch));
    }
    if(const auto violation = genericArchViolation(pack.arch, kernel->arch); !violation.empty())
    {
        std::string message = "kernel '";
        message += kernel->name;
        message += "' in ";
        message += where;
        message += ' ';
        message += violation;
        fail(message);
    }
    pack.kernels.push_back(std::move(*kernel));
}

/// RFC 0017 §4's version accept rule without its warning, for deciding early whether a
/// header is worth acting on. The walk still runs versionIsSupported() on the finished
/// document, which is what reports a rejected version.
inline bool versionAccepted(const nlohmann::json& document, int major, int minor)
{
    const auto it = document.find("version");
    if(it == document.end() || !it->is_string())
    {
        return false;
    }
    try
    {
        const auto version = parseDescriptorVersion(it->get<std::string>(), {});
        return version.major == major && version.minor <= minor;
    }
    catch(const std::exception&)
    {
        return false;
    }
}

/// What one pass over a KDP's text learned. When the pack's only `kernelDescriptors` is its
/// last top-level key -- the layout the packer writes -- and the header before it passes
/// the version rule, the header was validated as the kernels began and the kernels were
/// parsed as they streamed past, so @c pack or @c headerError is set and the text is not
/// read again. Otherwise, unless the walk's own version check declines the file first, the
/// loader validates the finished header and reads the kernels in a second pass.
///
/// Parsing during the scan logs as it goes. The WARNs a streamed header and its kernels
/// emit (extension keys, kernels skipped for their version) are logged before the rest of
/// the text is lexed, so they can precede a syntax error that then fails the file; and a
/// layout that falls back to the second pass parses that header and those kernels again,
/// logging the same WARNs a second time.
struct PackScan
{
    /// Top-level `kernelDescriptors` arrays in the text; with a repeated key a DOM keeps
    /// the last value, so a second pass reads the last one.
    size_t kernelArrays = 0;
    /// A top-level key followed the first kernels array, so the header the kernels were
    /// parsed against was not the whole header.
    bool keysAfterKernels = false;
    std::optional<KernelDescriptorPack> pack;
    std::exception_ptr headerError;
    std::exception_ptr kernelError; ///< the first kernel entry that failed, if any
};

/// The single pass's TopLevelArraySax handler. Only the first kernels array streams, and
/// only when the header so far passes the version rule; a version this build rejects is
/// left to the walk's own check, which reports it only for well-formed text. The first
/// failure, header or kernel, is kept rather than thrown, so a later syntax error still wins.
class PackScanHandler
{
public:
    PackScanHandler(const nlohmann::json& header,
                    PackScan& scan,
                    const std::string& where,
                    int major,
                    int minor)
        : _header(header)
        , _scan(scan)
        , _where(where)
        , _major(major)
        , _minor(minor)
    {
    }

    /// The header so far is the whole header whenever the kernels are the last key, which
    /// parseKernelDescriptorPack() confirms before using what this parsed.
    bool openArray(size_t ordinal)
    {
        if(ordinal != 1 || !versionAccepted(_header, _major, _minor))
        {
            return false;
        }
        try
        {
            _scan.pack = parseKernelDescriptorPackHeader(_header, _where);
            return true;
        }
        catch(const std::exception&)
        {
            _scan.headerError = std::current_exception();
            return false;
        }
    }

    bool element(const nlohmann::json& entry)
    {
        try
        {
            addPackKernelEntry(*_scan.pack, entry, _where);
            return true;
        }
        catch(const std::exception&)
        {
            // A DOM walk stops at the first bad entry; the rest are lexed, not parsed.
            _scan.kernelError = std::current_exception();
            return false;
        }
    }

private:
    const nlohmann::json& _header;
    PackScan& _scan;
    const std::string& _where;
    int _major;
    int _minor;
};

/// One pass over a KDP's text. @p header receives the document with each top-level
/// `kernelDescriptors` array left empty, which is all the header rules read, and the
/// kernels of the first array are parsed one small document at a time as they stream
/// past (see PackScanHandler). Throws what a DOM parse of @p text would on a syntax
/// error; what the scan learned lands in @p scan.
inline void scanKernelDescriptorPack(std::string_view text,
                                     nlohmann::json& header,
                                     PackScan& scan,
                                     const std::string& where,
                                     int major,
                                     int minor)
{
    PackScanHandler handler(header, scan, where, major, minor);
    TopLevelArraySax<PackScanHandler> sax("kernelDescriptors", &header, handler);
    nlohmann::json::sax_parse(text,
                              &sax,
                              nlohmann::json::input_format_t::json,
                              /*strict=*/true,
                              /*ignore_comments=*/true);
    scan.kernelArrays = sax.arrays();
    scan.keysAfterKernels = sax.keysAfterArray();
}

/// The second pass's TopLevelArraySax handler, for the layouts the single pass cannot
/// finish -- a key after the kernels, a repeated `kernelDescriptors`. It streams the last
/// kernels array, the one a DOM keeps, into @c pack; an exception from a kernel ends the
/// walk there, as it ends a loop over the DOM array.
struct PackKernelsHandler
{
    KernelDescriptorPack& pack;
    const std::string& where;
    size_t lastArray;

    bool openArray(size_t ordinal) const
    {
        return ordinal == lastArray;
    }
    bool element(const nlohmann::json& entry)
    {
        addPackKernelEntry(pack, entry, where);
        return true;
    }
};

/// A KDP from its scan. In the packer's layout -- one `kernelDescriptors`, the last key --
/// the header and kernels were already parsed during the scan, and their first failure is
/// raised here, header before kernel, as a single DOM walk raised it. Any other layout
/// validates the finished header and reads the kernels in a second pass over @p text,
/// which has already proven well formed.
inline KernelDescriptorPack parseKernelDescriptorPack(const nlohmann::json& header,
                                                      std::string_view text,
                                                      PackScan& scan,
                                                      const std::string& where)
{
    if(scan.kernelArrays == 1 && !scan.keysAfterKernels)
    {
        if(scan.headerError)
        {
            std::rethrow_exception(scan.headerError);
        }
        if(scan.pack)
        {
            if(scan.kernelError)
            {
                std::rethrow_exception(scan.kernelError);
            }
            return std::move(*scan.pack);
        }
    }

    auto pack = parseKernelDescriptorPackHeader(header, where);
    PackKernelsHandler handler{pack, where, scan.kernelArrays};
    TopLevelArraySax<PackKernelsHandler> sax("kernelDescriptors", nullptr, handler);
    nlohmann::json::sax_parse(text,
                              &sax,
                              nlohmann::json::input_format_t::json,
                              /*strict=*/true,
                              /*ignore_comments=*/true);
    return pack;
}

/// The catalog identity of a freshly parsed descriptor: the id alone for the five types a
/// shard ships once, (id, sorted arch) for the two it ships per arch. The sort is on a
/// copy -- the descriptor's own `arch` stays as authored, like `kernelIds` does, and
/// nothing reads its order.
template <typename T>
inline DescriptorId catalogKey(const T& descriptor)
{
    return descriptor.id;
}

inline ArchKey catalogKey(const KernelDescriptorPack& descriptor)
{
    auto arch = descriptor.arch;
    std::sort(arch.begin(), arch.end());
    return ArchKey{descriptor.id, std::move(arch)};
}

inline ArchKey catalogKey(const KernelDescriptor& descriptor)
{
    auto arch = descriptor.arch;
    std::sort(arch.begin(), arch.end());
    return ArchKey{descriptor.id, std::move(arch)};
}

/// How a key reads in the log. Two entries sharing an id must be distinguishable, or a
/// per-arch conflict names the same thing twice.
inline std::string keyDescription(const DescriptorId& id)
{
    return "id=" + toString(id);
}

inline std::string keyDescription(const ArchKey& key)
{
    std::string text = "id=" + toString(key.first) + " arch=[";
    for(size_t i = 0; i < key.second.size(); ++i)
    {
        text += (i == 0 ? "" : ",") + key.second[i];
    }
    return text + "]";
}

/// Inserts a freshly parsed descriptor, resolving a repeated key against what is already
/// held: identical content is a duplicate shard and is dropped, differing content from a
/// later root is refused, and differing content from the same root poisons the entry so
/// neither definition is used. "Identical" is operator== on the parsed descriptors; no
/// file is read again.
template <typename Map, typename T>
inline void insertCatalogEntry(Map& map, T descriptor, const std::filesystem::path& path)
{
    auto key = catalogKey(descriptor);
    const auto description = keyDescription(key);
    const std::string name = descriptor.name;

    // Looked up before inserting so the newcomer is still whole when it is compared.
    const auto it = map.find(key);
    if(it == map.end())
    {
        map.emplace(std::move(key), CatalogEntry<T>{std::move(descriptor), path, {}, false, false});
        HIPDNN_PLUGIN_LOG_INFO("descriptor loader: loaded " << path << " " << description
                                                            << " name='" << name << "'");
        return;
    }
    // Equality of the parsed descriptors, not of bytes: whitespace, comments and key
    // order never survive into the parsed descriptor, and neither does int-vs-float
    // spelling of kernel metadata (numerically equal values compare equal), so treating
    // them as a real collision would fail a duplicate shard over a formatting choice --
    // e.g. a per-arch layout shipping one shared UED. Unknown `x-`/`_` keys and
    // `provenance` are not part of the parsed descriptor and so not of the comparison.
    // Fields stamped from where a file was found (directories, the tree root, a UHD's
    // resolved artifact path) are left out too, so per-arch shard copies of one file still
    // collapse; a UHD's authored artifact path and model digest are compared instead.
    // RFC 0020 §13.2.1's drop-all rule exists because keep-the-first leaves which
    // definition won up to load order; with identical content there is no second
    // definition to choose between. Nothing is re-read or retained for this: the
    // incumbent already holds its parsed descriptor.
    const bool same = it->second.descriptor == descriptor;
    if(same)
    {
        HIPDNN_PLUGIN_LOG_INFO("descriptor loader: duplicate identical descriptor "
                               << path << " " << description << " name='" << name
                               << "', already loaded from " << it->second.path << "; skipping");
        return;
    }
    // A settled incumbent came from an earlier root, so there is a defensible answer to
    // "which one meant it": the tree that was installed, not the one dropped in beside
    // it. Refusing the newcomer is what keeps a drop-in additive -- poisoning the entry
    // here would let any operator-controlled file delete a shipped engine, and at a
    // severity the default log level (off) never shows. HIPDNN_DESCRIPTOR_DIR remains the
    // way to replace a tree wholesale.
    if(it->second.settled)
    {
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: "
                                << path << " redefines " << description << " name='" << name
                                << "' already loaded from " << it->second.path
                                << " under an earlier root; ignoring the redefinition");
        return;
    }
    HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: " << path << " and " << it->second.path
                                                  << " both define " << description << " name='"
                                                  << name << "' with different contents"
                                                  << "; ignoring both");
    // Never cleared by a later file: once two files disagree about what an id means,
    // no third file can decide which of them was right. A later root does not repair it
    // either -- the refusal above keeps the poisoned entry, since the disagreement is
    // between two files that both outrank the newcomer.
    it->second.conflicted = true;
}

/// The descriptor a cross-reference names, or nullptr when it is missing or conflicted.
template <typename T>
inline const T* findDescriptor(const DescriptorMap<T>& map, const DescriptorId& id)
{
    const auto it = map.find(id);
    if(it == map.end() || it->second.conflicted)
    {
        return nullptr;
    }
    return &it->second.descriptor;
}

/// What a pack's `kernelDescriptors` reference resolved to, or why it did not.
struct KernelMatch
{
    const KernelDescriptor* kernel = nullptr;
    std::string reason; ///< empty iff @c kernel is set; the pack's drop diagnostic otherwise
    /// The file that defined @c kernel, whose directory a referenced kernel resolves its own
    /// relative paths against -- a per-arch shard layout puts it elsewhere than the pack's.
    /// Set iff @c kernel is.
    std::filesystem::path path;
    /// The root @c path was found under, which is the containment boundary for anything
    /// the kernel names. A referenced kernel can come from a different root than its pack,
    /// so this travels with @c path rather than being taken from the pack. Set iff
    /// @c kernel is.
    std::filesystem::path treeRoot;
};

/// The kernel @p id names, as seen by a pack targeting @p packArch.
///
/// Identity is the id. The arch half of the catalog key exists only because per-arch
/// shards ship one id more than once, so this reads the id's whole range and then decides
/// by arch rather than rebuilding a key it would have to guess. One definition is the
/// ordinary case and the decision reduces to a check: a kernel may restrict itself to
/// part of what its pack claims, never to anything outside it.
inline KernelMatch findKernelForPack(const KernelMap& kernels,
                                     const DescriptorId& id,
                                     const std::vector<std::string>& packArch)
{
    const CatalogEntry<KernelDescriptor>* covered = nullptr;
    bool ambiguous = false;
    bool exists = false;
    std::string reaching;

    // Entries sharing an id are contiguous from the empty-arch key, which sorts first.
    for(auto it = kernels.lower_bound(ArchKey{id, {}});
        it != kernels.end() && it->first.first == id;
        ++it)
    {
        exists = true;
        const auto& candidate = it->second.descriptor;
        if(archCovers(packArch, candidate.arch))
        {
            ambiguous = covered != nullptr;
            covered = &it->second;
        }
        else if(archOverlaps(packArch, candidate.arch))
        {
            // Reaches past the pack on one arch while serving it on another. Named
            // separately because "defined only for another arch" reads as a missing
            // shard, and this is an authoring error in the file that is present.
            reaching = describeArch(candidate.arch);
        }
    }

    const std::string names = "names kernel " + toString(id);
    if(ambiguous)
    {
        // Two definitions this pack can reach, so which one it dispatches would depend on
        // catalog order. Nothing in the format ranks them, and an arch-specific spelling
        // silently shadowing an arch-independent one is the shadowing the drop-in rule
        // refuses elsewhere.
        return {
            nullptr, names + ", which several descriptors define within the pack's arch", {}, {}};
    }
    if(covered != nullptr)
    {
        // A conflicted definition is unusable, and falling through to another would hide
        // the collision the conflict recorded.
        return covered->conflicted
                   ? KernelMatch{nullptr, names + ", which no descriptor defines", {}, {}}
                   : KernelMatch{&covered->descriptor, {}, covered->path, covered->treeRoot};
    }
    if(!reaching.empty())
    {
        return {nullptr,
                names + ", which declares arch " + reaching + " reaching past the pack's "
                    + describeArch(packArch),
                {},
                {}};
    }
    return {nullptr,
            exists ? names + ", which is defined only for another arch"
                   : names + ", which no descriptor defines",
            {},
            {}};
}

/// Checks and completes one kernel's metadata against its engine's KMD, mirroring the
/// rules KernelIngestorStateManager::completeMetadata enforces so a violation drops one
/// pack here rather than throwing out of the state manager and taking the whole engine.
inline bool
    coerceKernelMetadata(KernelDescriptor& kernel, const MetadataSchema& schema, std::string& error)
{
    for(const auto& field : schema.fields)
    {
        const auto it = kernel.metadata.find(field.name);
        if(it == kernel.metadata.end())
        {
            if(!field.defaultValue.has_value())
            {
                error = "kernel '" + kernel.name + "' omits metadata field '" + field.name
                        + "', which declares no default";
                return false;
            }
            continue;
        }
        if(!coerceToDeclaredType(it->second, field.type))
        {
            error = "kernel '" + kernel.name + "' supplies metadata field '" + field.name
                    + "' with a value of the wrong type";
            return false;
        }
    }

    for(const auto& entry : kernel.metadata)
    {
        const std::string& name = entry.first;
        const auto declared
            = std::find_if(schema.fields.begin(),
                           schema.fields.end(),
                           [&name](const MetadataField& field) { return field.name == name; });
        if(declared == schema.fields.end())
        {
            error = "kernel '" + kernel.name + "' supplies metadata field '" + name
                    + "', which schema '" + schema.name + "' does not declare";
            return false;
        }
    }
    return true;
}

/// RFC 0020 §12: an engine named in HIPDNN_DISABLE_ENGINES is skipped before
/// registration. An entry may be the UED `name`, the 64-bit engine id it hashes to
/// (decimal or `0x` hex), or the UED's own UUID; an entry matching nothing is ignored,
/// since one list is expected to span providers. Read per load, not cached, since a
/// cached first read would make this order-dependent inside a shared test binary.
inline bool isEngineDisabled(const EngineDescriptor& engine)
{
    const auto list = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DISABLE_ENGINES", "");
    if(list.empty())
    {
        return false;
    }

    const auto equalsIgnoringCase = [](std::string_view lhs, std::string_view rhs) {
        return lhs.size() == rhs.size()
               && std::equal(lhs.begin(), lhs.end(), rhs.begin(), [](char a, char b) {
                      return std::tolower(static_cast<unsigned char>(a))
                             == std::tolower(static_cast<unsigned char>(b));
                  });
    };

    const int64_t engineId = hipdnn_data_sdk::utilities::engineNameToId(engine.name);
    const auto hex = hipdnn_data_sdk::utilities::formatEngineIdHex(engineId);
    const auto decimal = std::to_string(engineId);
    const auto uuid = toString(engine.id);

    for(size_t begin = 0; begin <= list.size();)
    {
        const auto comma = std::min(list.find(',', begin), list.size());
        auto entry = std::string_view{list}.substr(begin, comma - begin);
        begin = comma + 1;

        while(!entry.empty() && std::isspace(static_cast<unsigned char>(entry.front())) != 0)
        {
            entry.remove_prefix(1);
        }
        while(!entry.empty() && std::isspace(static_cast<unsigned char>(entry.back())) != 0)
        {
            entry.remove_suffix(1);
        }
        if(entry.empty())
        {
            continue;
        }

        if(entry == engine.name || entry == decimal || equalsIgnoringCase(entry, hex)
           || equalsIgnoringCase(entry, uuid))
        {
            HIPDNN_PLUGIN_LOG_INFO("descriptor loader: engine '"
                                   << engine.name << "' id=" << hex
                                   << " is disabled by HIPDNN_DISABLE_ENGINES; skipping it");
            return true;
        }
    }
    return false;
}

/// Each row names the suffix it matches and the `major`/`minor` this build accepts for
/// it -- six independent pairs rather than one shared pair, so raising one type's
/// version cannot silently widen what the other five accept.
inline constexpr std::array FILE_TYPES{
    FileType{SUFFIX_KMD,
             1,
             0,
             false,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 auto parsed = parseMetadataSchema(f.document, f.path.string());
                 insertCatalogEntry(c.schemas, std::move(parsed), f.path);
             }},
    FileType{SUFFIX_UHD,
             1,
             uhd::parser_detail::UHD_VERSION_MINOR,
             false,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 insertCatalogEntry(
                     c.heuristics, parseHeuristicDescriptor(f.document, f.path), f.path);
             }},
    FileType{SUFFIX_UED,
             1,
             1,
             false,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 auto parsed = parseEngineDescriptor(f.document, f.path.string());
                 insertCatalogEntry(c.engines, std::move(parsed), f.path);
             }},
    FileType{SUFFIX_UMD,
             1,
             0,
             false,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 auto parsed = parseMatchDescriptor(f.document, f.path.string());
                 insertCatalogEntry(c.matchers, std::move(parsed), f.path);
             }},
    FileType{SUFFIX_UDD,
             1,
             0,
             false,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 insertCatalogEntry(
                     c.dispatches, parseDispatchDescriptor(f.document, f.path.string()), f.path);
             }},
    FileType{SUFFIX_KDP,
             1,
             1,
             true,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 insertCatalogEntry(
                     c.packs,
                     parseKernelDescriptorPack(f.document, f.text, *f.pack, f.path.string()),
                     f.path);
             }},
    FileType{SUFFIX_UKD,
             UKD_VERSION_MAJOR,
             UKD_VERSION_MINOR,
             false,
             [](DescriptorCatalog& c, const DescriptorFile& f) {
                 insertCatalogEntry(
                     c.kernels, parseKernelDescriptor(f.document, f.path.string()), f.path);
             }},
};
static_assert(FILE_TYPES.size() == 7, "one row per descriptor file type");

/// The row @p filename's suffix selects, or nullptr if it names no descriptor type.
///
/// Requires a non-empty stem, so a bare `.ued.json` is not a descriptor. C++17: no
/// std::string_view::ends_with (the project is set to 17 in projects/hipdnn/CMakeLists.txt).
inline const FileType* findFileType(std::string_view filename)
{
    for(const auto& candidate : FILE_TYPES)
    {
        if(filename.size() > candidate.suffix.size()
           && filename.compare(filename.size() - candidate.suffix.size(),
                               candidate.suffix.size(),
                               candidate.suffix)
                  == 0)
        {
            return &candidate;
        }
    }
    return nullptr;
}

/// @p p as text for a log line; a name not representable in the native encoding (e.g. an
/// unpaired UTF-16 surrogate on Windows) yields a placeholder instead of throwing.
inline std::string pathText(const std::filesystem::path& p) noexcept
{
    try
    {
        return p.string();
    }
    catch(...)
    {
        return "<unprintable path>";
    }
}

/// @brief Appends every descriptor file under @p root to @p files, sorted by path.
///
/// Sorted per root rather than across all of them, so an earlier root's files stay ahead
/// of a later one's and the incumbent of a conflicting pair never depends on how the two
/// roots happen to be spelled. Never throws.
inline void
    collectDescriptorFiles(const std::filesystem::path& root,
                           std::vector<std::pair<std::filesystem::path, const FileType*>>& files)
{
    // Collected locally so this root's group can be sorted before it joins @p files.
    std::vector<std::pair<std::filesystem::path, const FileType*>> found;
    std::error_code error;
    if(!std::filesystem::is_directory(root, error))
    {
        // INFO, not WARN: a root that does not exist is the normal state of an optional
        // drop-in tree, and only the caller knows whether ending with nothing is a fault.
        HIPDNN_PLUGIN_LOG_INFO("descriptor loader: no descriptor directory at " << pathText(root));
        return;
    }

    // `arch` prunes at match time only, not here -- the calling device is unknown at
    // load. It is still read at load, as part of a pack's and a standalone kernel's
    // catalog key; what stays irrelevant is the file's folder (the walk is recursive; a
    // file's directory means nothing to the loader). Every directory is opened
    // separately, so a directory that fails to open or read costs only its own subtree.
    // The error_code overloads are used throughout since this loader promises never to
    // throw.
    std::vector<std::filesystem::path> pending{root};
    while(!pending.empty())
    {
        const std::filesystem::path dir = std::move(pending.back());
        pending.pop_back();
        std::filesystem::directory_iterator it(dir, error);
        if(error)
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: cannot read " << pathText(dir) << ": "
                                                                      << error.message());
            error.clear();
            continue;
        }
        while(it != std::filesystem::directory_iterator())
        {
            try
            {
                // Valid until the increment below, which runs after the last use.
                const std::filesystem::directory_entry& entry = *it;
                std::error_code dirError;
                // Links (symlinks and Windows junctions) are not followed, so a link cycle
                // cannot repeat descriptors, matching recursive_directory_iterator's default.
                if(entry.symlink_status(dirError).type() == std::filesystem::file_type::directory)
                {
                    pending.push_back(entry.path());
                }
                std::error_code entryError;
                if(entry.is_regular_file(entryError))
                {
                    // filename()/extension() can throw std::system_error on a name not
                    // representable in the native encoding (e.g. an unpaired UTF-16
                    // surrogate on Windows) -- from a function that promises never to throw,
                    // hence the try around this whole entry rather than an error_code
                    // overload that does not exist for these two calls.
                    const std::string entryName = entry.path().filename().string();
                    if(const auto* fileType = detail::findFileType(entryName))
                    {
                        found.emplace_back(entry.path(), fileType);
                    }
                    else
                    {
                        // Lowercased so `pointwise.KDP.JSON` still warns instead of vanishing
                        // in silence: findFileType() stays case-sensitive on purpose, only
                        // this "did the author mean a descriptor" check widens. `.jsonc`
                        // warns too -- it is never a loadable extension, so it always lands
                        // here.
                        std::string extension = entry.path().extension().string();
                        std::transform(extension.begin(),
                                       extension.end(),
                                       extension.begin(),
                                       [](unsigned char c) { return std::tolower(c); });
                        if(extension == ".json" || extension == ".jsonc")
                        {
                            // A .json naming no descriptor type is skipped before it is
                            // opened. WARN, not ERROR: an unrelated JSON file under the root
                            // is legitimate, but a misspelled suffix silently costs an
                            // engine, and this is the only place that can say so.
                            HIPDNN_PLUGIN_LOG_WARN(
                                "descriptor loader: "
                                << entry.path()
                                << " is not a descriptor filename (expected "
                                   "<name>.{kmd,uhd,ued,umd,udd,kdp,ukd}.json); skipping");
                        }
                    }
                }
                else if(entryError)
                {
                    HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: skipping " << entry.path() << ": "
                                                                           << entryError.message());
                }
            }
            catch(const std::exception& filenameError)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: skipping an entry under "
                                        << pathText(dir) << ": " << filenameError.what());
            }
            it.increment(error);
            if(error)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: could not continue walking "
                                        << pathText(dir) << ": " << error.message());
                error.clear();
                break;
            }
        }
    }
    // Sorted before parsing so which file of a conflicting pair is reported as the
    // incumbent, and the order the load lines appear in, never depend on the filesystem.
    std::sort(found.begin(), found.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });
    files.insert(files.end(), found.begin(), found.end());
}

/// Marks everything read so far as belonging to an earlier root, which is what makes a
/// later root additive: insertCatalogEntry refuses a redefinition of a settled entry.
///
/// Also stamps @p root onto everything that root contributed. An entry is this root's iff
/// it is not yet settled -- every earlier root's entries were settled by its own call --
/// so the same pass that closes a root identifies its entries for free. The seven
/// FileType insert rows never see the root, which is why the stamp lands here rather than
/// at insertion.
inline void settleCatalog(DescriptorCatalog& catalog, const std::filesystem::path& root)
{
    const auto settle = [&root](auto& map) {
        for(auto& entry : map)
        {
            if(entry.second.settled)
            {
                continue;
            }
            entry.second.treeRoot = root;
            entry.second.settled = true;
        }
    };
    settle(catalog.schemas);
    settle(catalog.heuristics);
    settle(catalog.engines);
    settle(catalog.matchers);
    settle(catalog.dispatches);
    settle(catalog.packs);
    settle(catalog.kernels);
}

/// Parses one descriptor file's text.
///
/// Comments are allowed, trailing commas are not. RFC 0020 §4.3's authored form strips `//`
/// and `/* */` comments before validation. That is narrower than common "JSONC" (VS Code,
/// tsconfig), so a trailing comma is still an nlohmann parse_error.101. Only the parser
/// sees comments. `insertCatalogEntry` compares parsed documents, so a comment cannot make
/// two copies of one descriptor look like a collision.
///
/// A key repeated within one object fails the parse, naming the key and @p where. nlohmann
/// silently keeps the last occurrence, so `{"native": "a", "native": "b"}` would load as
/// `b` while a reviewer reads `a`.
inline nlohmann::json parseDescriptorDocument(std::istream& input, const std::string& where)
{
    // One key set per open object, innermost last. Arrays open no set because a key always
    // belongs to the nearest enclosing object.
    std::vector<std::unordered_set<std::string>> openObjects;
    const nlohmann::json::parser_callback_t rejectDuplicateKeys
        = [&openObjects,
           &where](int /*depth*/, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
              switch(event)
              {
              case nlohmann::json::parse_event_t::object_start:
                  openObjects.emplace_back();
                  break;
              case nlohmann::json::parse_event_t::object_end:
                  openObjects.pop_back();
                  break;
              case nlohmann::json::parse_event_t::key:
                  if(const auto& key = parsed.get_ref<const std::string&>();
                     !openObjects.back().insert(key).second)
                  {
                      fail("duplicate key '" + key + "' in " + where);
                  }
                  break;
              default:
                  break;
              }
              return true;
          };
    return nlohmann::json::parse(input,
                                 rejectDuplicateKeys,
                                 /*allow_exceptions=*/true,
                                 /*ignore_comments=*/true);
}

/// Parses one root's files into @p catalog, in the order they were collected.
inline void
    loadDescriptorFiles(const std::vector<std::pair<std::filesystem::path, const FileType*>>& files,
                        DescriptorCatalog& catalog)
{
    for(const auto& [path, fileType] : files)
    {
        nlohmann::json document;
        std::string text;
        PackScan scan;
        try
        {
            // Comments only, no trailing commas: RFC 0020 §4.3's authored form strips
            // `//` and `/* */` before validation, narrower than what "JSONC" commonly
            // implies (VS Code, tsconfig) -- a trailing comma is still a hard nlohmann
            // parse_error.101. Only the parser ever sees the comments --
            // `insertCatalogEntry` compares the parsed descriptors (RFC 0020 §13.2.1), so
            // a comment cannot make two copies of one descriptor look like a collision.
            if(fileType->suffix == SUFFIX_UHD)
            {
                // Size-bounded, and a repeated key is refused rather than resolved to its
                // last spelling: a UHD can name code to load and a model to trust.
                document = uhd::readUhdDocument(path);
            }
            else
            {
                std::ifstream file(path, std::ios::binary);
                if(!file.is_open())
                {
                    HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: failed to open " << path);
                    continue;
                }
                if(fileType->headerOnly)
                {
                    // Read whole, in one read sized up front: a layout the single pass
                    // cannot finish is lexed again. A stream that cannot report its size
                    // leaves the text empty, which fails as an empty input.
                    file.seekg(0, std::ios::end);
                    const std::streamoff size = file.tellg();
                    if(size > 0)
                    {
                        text.resize(static_cast<size_t>(size));
                        file.seekg(0, std::ios::beg);
                        file.read(text.data(), static_cast<std::streamsize>(size));
                        text.resize(static_cast<size_t>(file.gcount()));
                    }
                    scanKernelDescriptorPack(
                        text, document, scan, path.string(), fileType->major, fileType->minor);
                }
                else
                {
                    document = parseDescriptorDocument(file, path.string());
                }
            }
        }
        catch(const std::exception& parseError)
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: failed to parse " << path << ": "
                                                                          << parseError.what());
            continue;
        }

        try
        {
            requireObject(document, "the document root");
            // Version before the insert: a file from a newer toolchain is rejected for the
            // version it names rather than for whatever its body does with keys this build
            // has never heard of, and RFC 0020 §13.2.1's version-before-duplicate ordering
            // is unaffected.
            if(!versionIsSupported(document, fileType->major, fileType->minor, path.string()))
            {
                continue;
            }
            fileType->insert(
                catalog,
                DescriptorFile{document, text, fileType->headerOnly ? &scan : nullptr, path});
        }
        catch(const std::exception& formatError)
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: " << path << " is not a valid descriptor: "
                                                          << formatError.what());
        }
    }
}

} // namespace detail

/**
 * @brief Every descriptor file under @p roots, parsed and keyed by (type, id).
 *
 * Walks each root in turn, taking every file whose name ends in one of the seven type
 * suffixes. The roots feed one catalog, and which root a file came from decides how a
 * repeated id resolves: within one root, identical content collapses and content that
 * disagrees drops both, since nothing ranks two files of one tree. Across roots the
 * earlier tree wins and the later file is refused, so a drop-in root adds descriptors
 * beside the installed ones and cannot delete one by claiming its id.
 *
 * Never throws: a file that fails to open, fails to parse, or violates the authored
 * format is logged at ERROR with its path and the reason, and skipped; a `.json` naming
 * no type is logged at WARN and skipped before it is opened.
 */
inline DescriptorCatalog loadDescriptorCatalog(const std::vector<std::filesystem::path>& roots)
{
    DescriptorCatalog catalog;

    for(const auto& root : roots)
    {
        std::vector<std::pair<std::filesystem::path, const detail::FileType*>> files;
        detail::collectDescriptorFiles(root, files);
        detail::loadDescriptorFiles(files, catalog);
        detail::settleCatalog(catalog, root);
    }

    return catalog;
}

/// @brief The one-root form: every descriptor file under @p root.
inline DescriptorCatalog loadDescriptorCatalog(const std::filesystem::path& root)
{
    return loadDescriptorCatalog(std::vector<std::filesystem::path>{root});
}

/**
 * @brief The descriptor roots the environment names, for a provider assembling its own.
 *
 * A value that is not a directory is dropped with a warning: loadDescriptorCatalog treats
 * a missing root as empty, so a stale or mistyped path would otherwise load nothing
 * silently.
 */
struct EnvironmentDescriptorRoots
{
    /// HIPDNN_DESCRIPTOR_DIR: replaces the provider's own installed tree, so it is the
    /// one variable that can take descriptors away. Empty when unset or unusable.
    std::filesystem::path replacement;
    /// HIPDNN_DESCRIPTOR_RUNTIME_DIR, then each HIPDNN_DESCRIPTOR_PATH entry. Additive:
    /// a later root adds descriptors beside the installed ones, and a file redefining a
    /// shipped id is refused with the shipped definition standing (loadDescriptorCatalog).
    std::vector<std::filesystem::path> additional;
};

/// @brief Reads @ref EnvironmentDescriptorRoots out of the current environment. Each call
/// re-reads it and warns again about an unusable value, so call it once per discovery.
/// A descriptor can name a shared library to load (`custom_library`), so all three
/// variables are read with getSecureEnv(): a secure-execution process ignores them.
inline EnvironmentDescriptorRoots environmentDescriptorRoots()
{
    EnvironmentDescriptorRoots roots;
    const auto usable = [](const char* variable, const std::string& value) {
        std::error_code notFound;
        if(std::filesystem::is_directory(value, notFound))
        {
            return true;
        }
        HIPDNN_PLUGIN_LOG_WARN("descriptor loader: " << variable << " is set to '" << value
                                                     << "', which is not a directory; ignoring it");
        return false;
    };
    if(const auto replacement = hipdnn_data_sdk::utilities::getSecureEnv("HIPDNN_DESCRIPTOR_DIR");
       !replacement.empty() && usable("HIPDNN_DESCRIPTOR_DIR", replacement))
    {
        roots.replacement = replacement;
    }
    if(const auto runtime
       = hipdnn_data_sdk::utilities::getSecureEnv("HIPDNN_DESCRIPTOR_RUNTIME_DIR");
       !runtime.empty() && usable("HIPDNN_DESCRIPTOR_RUNTIME_DIR", runtime))
    {
        roots.additional.emplace_back(runtime);
    }

    // Not existence-checked, unlike the two above: a search path is a list of candidates,
    // and an entry that is simply not installed on this machine is the normal case.
    const auto pathList = hipdnn_data_sdk::utilities::getSecureEnv("HIPDNN_DESCRIPTOR_PATH");
#ifdef _WIN32
    constexpr char PATH_SEPARATOR = ';';
#else
    constexpr char PATH_SEPARATOR = ':';
#endif
    size_t begin = 0;
    while(begin < pathList.size())
    {
        const auto end = pathList.find(PATH_SEPARATOR, begin);
        const auto root = pathList.substr(begin, end == std::string::npos ? end : end - begin);
        if(!root.empty())
        {
            roots.additional.emplace_back(root);
        }
        begin = end == std::string::npos ? pathList.size() : end + 1;
    }
    return roots;
}

namespace detail
{

inline bool dependencyCompatible(const DescriptorDependency& dependency,
                                 const DescriptorId& id,
                                 const hipdnn_data_sdk::utilities::Version& revision)
{
    return dependency.id == id && dependency.revision.major == revision.major
           && dependency.revision.minor <= revision.minor;
}

/// The matcher half of RFC 0019 §8.1, shared by unslotted and slotted engines. Per bound arch:
/// a recorded matcher owned by a pack serving @p arch must be loaded at a compatible
/// revision; one owned only by other-arch packs is ignored; one no pack owns is a contract
/// break on every arch.
inline std::string umdProvenanceError(const HeuristicProvenance& trained,
                                      const std::string& arch,
                                      const std::vector<const KernelDescriptorPack*>& packs,
                                      const std::vector<MatchDescriptor>& matchers)
{
    std::set<DescriptorId> relevant;
    std::set<DescriptorId> owned;
    for(const auto* pack : packs)
    {
        owned.insert(pack->matcherIds.begin(), pack->matcherIds.end());
        if(arch == "default" || pack->arch.empty()
           || std::find(pack->arch.begin(), pack->arch.end(), arch) != pack->arch.end())
        {
            relevant.insert(pack->matcherIds.begin(), pack->matcherIds.end());
        }
    }
    for(const auto& dependency : trained.umd)
    {
        if(relevant.count(dependency.id) == 0 && owned.count(dependency.id) != 0)
        {
            continue;
        }
        const auto found
            = std::find_if(matchers.begin(), matchers.end(), [&](const MatchDescriptor& matcher) {
                  return matcher.id == dependency.id;
              });
        if(relevant.count(dependency.id) == 0 || found == matchers.end()
           || !dependencyCompatible(dependency, found->id, found->revision))
        {
            return "incompatible UMD identity or semantic revision: " + toString(dependency.id);
        }
        relevant.erase(dependency.id);
    }
    if(!relevant.empty())
    {
        return "arch-relevant UMD is missing from training provenance: "
               + toString(*relevant.begin());
    }
    return {};
}

/**
 * @brief Why @p model's recorded training provenance does not match what binds it, or "".
 *
 * RFC 0019 §8.1: checks the UHD's `trained_against` set by UUID and major/minor revision.
 * A model bound to a UED that records provenance must record that set: a
 * `selector_revision` alone would leave the UED, KMD and UMDs it was trained on unchecked.
 * A model recording none reads no features, since UhdParser requires it of one that does.
 *
 * This is the unslotted form: a model naming slot provenance (`slot`, `kmds`) is refused,
 * since the engine has no slots. See slottedProvenanceError() for a slotted engine.
 *
 * @param engine  The UED the model is bound to, or nullptr for an engine that ships no
 *                descriptor set; any recorded descriptor set is then incompatible.
 * @param schema  The KMD @p engine names; nullptr exactly when @p engine is.
 */
inline std::string provenanceError(const HeuristicDescriptor& model,
                                   const std::string& arch,
                                   const EngineDescriptor* engine,
                                   const MetadataSchema* schema,
                                   const std::vector<KernelDescriptorPack>& packs,
                                   const std::vector<MatchDescriptor>& matchers)
{
    if(!model.trainedAgainst.has_value())
    {
        if(engine != nullptr && model.trainedAgainstJson.is_object())
        {
            return "trained_against records no descriptor set, which a model bound to a UED "
                   "must";
        }
        return {};
    }
    if(engine == nullptr || schema == nullptr)
    {
        return "trained_against names a descriptor set, which an engine that ships none "
               "cannot satisfy";
    }
    const auto& trained = *model.trainedAgainst;
    if(!trained.slot.empty() || !trained.kmds.empty())
    {
        return "trained_against names slot provenance ('slot' or 'kmds'), which an engine "
               "that declares no slots cannot satisfy";
    }
    if(!dependencyCompatible(trained.ued, engine->id, engine->revision))
    {
        return "incompatible UED identity or semantic revision";
    }
    if(!dependencyCompatible(trained.kmd, schema->id, schema->revision))
    {
        return "incompatible KMD identity or semantic revision";
    }
    std::vector<const KernelDescriptorPack*> packPointers;
    packPointers.reserve(packs.size());
    for(const auto& pack : packs)
    {
        packPointers.push_back(&pack);
    }
    return umdProvenanceError(trained, arch, packPointers, matchers);
}

/**
 * @brief The lexicographically first `ws.*` token @p extractor's signature reads, or empty when
 *        it reads none; the order does not depend on the extractor's hash order.
 */
inline std::string firstWorkspaceReference(const uhd::FeatureExtractor& extractor)
{
    std::string first;
    for(const auto& reference : extractor.getVariableRefs())
    {
        if(isWorkspaceToken(reference) && (first.empty() || reference < first))
        {
            first = reference;
        }
    }
    return first;
}

/**
 * @brief The `ws.*` token a slot ranker's feature signature reads, or empty when it reads none.
 *
 * The root is reserved for the shared-workspace region and kept out of every slot ranker's
 * feature row (RFC 0021 §6), so such a reference could never be bound. A signature that does
 * not compile reads no token here; the model's own load reports it.
 */
inline std::string workspaceTokenRead(const HeuristicDescriptor& model)
{
    if(model.featuresSignature.empty())
    {
        return {};
    }
    try
    {
        return firstWorkspaceReference(
            uhd::FeatureExtractor(model.featuresSignature, model.categoricalEncoding));
    }
    catch(const std::exception&)
    {
        return {};
    }
}

/**
 * @brief The RFC 0021 §9 counterpart of provenanceError() for a slotted @p engine.
 *
 * @param rankerSlot The slot @p model ranks, or nullptr for an engine-level (`predict_engine`)
 *                   model. A slot ranker names its own slot's KMD (`kmd`) and the `slot` it
 *                   was trained for, and is checked against that slot's packs; an engine-level model
 *                   names every slot's KMD in `kmds` and is checked against every pack.
 */
inline std::string slottedProvenanceError(const HeuristicDescriptor& model,
                                          const std::string& arch,
                                          const EngineDescriptor& engine,
                                          const std::vector<SlotDescriptorSet>& slots,
                                          const SlotDescriptorSet* rankerSlot,
                                          const std::vector<MatchDescriptor>& matchers)
{
    if(rankerSlot != nullptr)
    {
        if(const auto token = workspaceTokenRead(model); !token.empty())
        {
            return "feature signature reads '" + token
                   + "', a shared-workspace token a slotted "
                     "engine reserves";
        }
    }
    if(!model.trainedAgainst.has_value())
    {
        if(model.trainedAgainstJson.is_object())
        {
            return "trained_against records no descriptor set, which a model bound to a UED "
                   "must";
        }
        return {};
    }
    const auto& trained = *model.trainedAgainst;
    if(!dependencyCompatible(trained.ued, engine.id, engine.revision))
    {
        return "incompatible UED identity or semantic revision";
    }
    std::vector<const KernelDescriptorPack*> packPointers;
    if(rankerSlot != nullptr)
    {
        if(!trained.kmds.empty())
        {
            return "trained_against names kmds, but the ranker of slot '" + rankerSlot->name
                   + "' must name its own slot's kmd";
        }
        if(trained.slot.empty())
        {
            return "trained_against names no slot, but the ranker of slot '" + rankerSlot->name
                   + "' must name the slot it was trained for";
        }
        if(trained.slot != rankerSlot->name)
        {
            return "trained_against names slot '" + trained.slot + "', but the ranker serves slot '"
                   + rankerSlot->name + "'";
        }
        if(!dependencyCompatible(trained.kmd, rankerSlot->schema.id, rankerSlot->schema.revision))
        {
            return "incompatible KMD identity or semantic revision for slot '" + rankerSlot->name
                   + "'";
        }
        for(const auto& pack : rankerSlot->packs)
        {
            packPointers.push_back(&pack);
        }
    }
    else
    {
        if(!trained.slot.empty())
        {
            return "trained_against names a single slot, but a slotted engine's predict_engine "
                   "model must name every slot's KMD in kmds";
        }
        if(trained.kmds.empty())
        {
            return "trained_against names kmd, but a slotted engine's predict_engine model must "
                   "name every slot's KMD in kmds";
        }
        for(const auto& entry : trained.kmds)
        {
            const auto declared
                = std::find_if(slots.begin(), slots.end(), [&entry](const SlotDescriptorSet& slot) {
                      return slot.name == entry.slot;
                  });
            if(declared == slots.end())
            {
                return "trained_against kmds names slot '" + entry.slot
                       + "', which the engine does not declare";
            }
            if(!dependencyCompatible(entry.kmd, declared->schema.id, declared->schema.revision))
            {
                return "incompatible KMD identity or semantic revision for slot '" + entry.slot
                       + "'";
            }
        }
        for(const auto& slot : slots)
        {
            const auto named = std::any_of(
                trained.kmds.begin(), trained.kmds.end(), [&slot](const SlotDependency& entry) {
                    return entry.slot == slot.name;
                });
            if(!named)
            {
                return "trained_against kmds does not name slot '" + slot.name + "'";
            }
            for(const auto& pack : slot.packs)
            {
                packPointers.push_back(&pack);
            }
        }
    }
    return umdProvenanceError(trained, arch, packPointers, matchers);
}

/**
 * @brief Whether @p model can be used at all, after the symbol and artifact pre-flight.
 *
 * An unregistered native symbol or an artifact outside the descriptor tree disables the
 * model but keeps the engine (RFC 0019 §11.2). An absent artifact only warns; @p absent
 * says what the engine does meanwhile.
 *
 * @param uhdScorer Selects the registry by role: a `predict_engine` model always
 *                  resolves through uhd::NativeScorerRegistry, even without a feature
 *                  signature.
 */
inline bool usableModel(const std::string& engineName,
                        const std::string& arch,
                        const HeuristicDescriptor& model,
                        const char* absent,
                        bool uhdScorer)
{
    bool usable = true;
    if(model.adapter == UhdAdapter::NATIVE
       && !(uhdScorer || !model.featuresSignature.empty()
                ? uhd::NativeScorerRegistry::isRegistered(model.nativeSymbol)
                : ScoreRegistry::isRegistered(model.nativeSymbol)))
    {
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                << engineName << "' arch='" << arch << "' model="
                                << toString(model.id) << " names unregistered score symbol '"
                                << model.nativeSymbol << "'; disabling model, preserving engine");
        usable = false;
    }
    if(!model.modelArtifactPath.empty())
    {
        std::error_code error;
        const auto resolved
            = std::filesystem::weakly_canonical(model.baseDir / model.modelArtifactPath, error);
        const auto boundary = std::filesystem::weakly_canonical(model.baseDir, error);
        const auto relative = resolved.lexically_relative(boundary);
        if(error || relative.empty() || relative == "." || relative.is_absolute()
           || (!relative.empty() && *relative.begin() == ".."))
        {
            HIPDNN_PLUGIN_LOG_ERROR(
                "descriptor loader: engine '"
                << engineName << "' arch='" << arch << "' model=" << toString(model.id)
                << " artifact '" << model.modelArtifactPath
                << "' is outside its descriptor directory '" << boundary.string()
                << "'; disabling model, preserving engine");
            usable = false;
        }
        else if(!std::filesystem::is_regular_file(resolved, error))
        {
            HIPDNN_PLUGIN_LOG_WARN("descriptor loader: engine '"
                                   << engineName << "' arch='" << arch
                                   << "' model=" << toString(model.id) << " names model artifact '"
                                   << resolved.string() << "', which is absent; " << absent);
        }
    }
    return usable;
}

/// A metric as a diagnostic names it: the metric-less ranker has no name to print.
inline std::string describeMetric(const std::string& metric)
{
    return metric.empty() ? std::string("(none)") : "'" + metric + "'";
}

/// The default ranker for architecture key @p arch (RFC 0019 §3.1): the metric-less
/// `sort_kernel_catalog` UHD if there is one, else the one for DEFAULT_RANKING_METRIC, else
/// nullptr. An exact key lookup: arch fallback is the ranker's job at rank time.
inline const HeuristicDescriptor* defaultRankerFor(
    const std::map<std::string, std::map<std::string, HeuristicDescriptor>>& byMetric,
    const std::string& arch)
{
    for(const std::string& metric :
        {std::string(), std::string(hipdnn_data_sdk::utilities::DEFAULT_RANKING_METRIC)})
    {
        if(const auto rankers = byMetric.find(metric); rankers != byMetric.end())
        {
            if(const auto found = rankers->second.find(arch); found != rankers->second.end())
            {
                return &found->second;
            }
        }
    }
    return nullptr;
}

/// Re-derives DescriptorSet::heuristic and EngineDescriptor::heuristicId from what survived
/// resolution, so both always name the ranker the `default` key would actually use.
inline void refreshDefaultRanker(DescriptorSet& set)
{
    if(const auto* ranker = defaultRankerFor(set.heuristicsByMetric, "default"))
    {
        set.heuristic = *ranker;
        set.engine.heuristicId = ranker->id;
    }
    else
    {
        set.heuristic.reset();
        set.engine.heuristicId.reset();
    }
}

/// The slot counterpart of refreshDefaultRanker: re-derives @p slot's default ranker from
/// what survived resolution. A slot ranker is metric-less, so it is the `""` entry.
inline void refreshSlotDefaultRanker(SlotDescriptorSet& slot)
{
    if(const auto* ranker = defaultRankerFor(slot.heuristicsByMetric, "default"))
    {
        slot.heuristic = *ranker;
    }
    else
    {
        slot.heuristic.reset();
    }
}

} // namespace detail

/**
 * @brief Groups @p catalog into one DescriptorSet per engine whose references all resolve.
 *
 * Engines are walked in ascending id order, and each set's matchers, dispatches and packs
 * are deduplicated and sorted by id, so a DescriptorSet is a deterministic function of the
 * file contents rather than of hash-map or filesystem order. Container::copyEngineIds and
 * the container constructor both walk the resulting vector and must agree index for index.
 *
 * Takes @p catalog by value and moves each pack's kernels into its set rather than copying
 * them: they are the bulk of a large tree, and a pack belongs to exactly one engine. Pass
 * an rvalue; an lvalue caller pays for the copy it asked for.
 */
inline std::vector<DescriptorSet> resolveDescriptorSets(DescriptorCatalog catalog)
{
    std::vector<const CatalogEntry<EngineDescriptor>*> engineEntries;
    engineEntries.reserve(catalog.engines.size());
    for(const auto& [id, entry] : catalog.engines)
    {
        engineEntries.push_back(&entry);
    }
    // DescriptorId is std::array<uint8_t, 16>, so its operator< is the byte-lexicographic
    // order toString() would render -- same ordering, without formatting a UUID per
    // comparison.
    std::sort(engineEntries.begin(), engineEntries.end(), [](const auto* lhs, const auto* rhs) {
        return lhs->descriptor.id < rhs->descriptor.id;
    });

    // RFC 0020 §12: disabled engines leave before anything claims a name, which is what
    // makes the variable the recovery lever for the collision rule below -- disabling one
    // of two same-name UEDs lets the other load.
    engineEntries.erase(std::remove_if(engineEntries.begin(),
                                       engineEntries.end(),
                                       [](const auto* entry) {
                                           return detail::isEngineDisabled(entry->descriptor);
                                       }),
                        engineEntries.end());

    // RFC 0020 §13.2.1: every UED in a name collision is dropped, not just the ones after
    // the first. Load order is filesystem order, so keep-the-first would leave which
    // definition won up to the directory walk. Keyed by hash rather than by the name
    // itself because the hash is what the engine-id space collides in.
    // Conflicted entries are dropped on their own below and must not count toward a
    // name's claim total -- an engine already doomed by disagreeing files would
    // otherwise take a healthy same-named engine down with it via the > 1 rule below.
    std::map<int64_t, int> nameClaims;
    for(const auto* engineEntry : engineEntries)
    {
        if(engineEntry->conflicted)
        {
            continue;
        }
        ++nameClaims[hipdnn_data_sdk::utilities::engineNameToId(engineEntry->descriptor.name)];
    }

    std::vector<DescriptorSet> sets;

    for(const auto* engineEntry : engineEntries)
    {
        const auto& engine = engineEntry->descriptor;
        if(engineEntry->conflicted)
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                    << engine.name << "' id=" << toString(engine.id)
                                    << " is defined by conflicting files; dropping it");
            continue;
        }
        if(nameClaims[hipdnn_data_sdk::utilities::engineNameToId(engine.name)] > 1)
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine name '"
                                    << engine.name << "' is claimed by more than one UED; "
                                    << "dropping every one of them, including id="
                                    << toString(engine.id)
                                    << ". Disable all but one with HIPDNN_DISABLE_ENGINES");
            continue;
        }

        const bool slotted = !engine.slots.empty();
        const MetadataSchema* schema = nullptr;
        std::vector<const MetadataSchema*> slotSchemas;
        // Rejected here rather than left to GenericEngine's constructor, which throws on an
        // undeclared knob: by then copyEngineIds has already advertised the id, so the throw
        // takes the whole provider down instead of costing one engine.
        const auto resolveSchema
            = [&](const std::string& label,
                  const DescriptorId& schemaId,
                  const std::vector<std::string>& knobs) -> const MetadataSchema* {
            const auto* resolved = detail::findDescriptor(catalog.schemas, schemaId);
            if(resolved == nullptr)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: "
                                        << label << " names metadata schema " << toString(schemaId)
                                        << ", which no descriptor defines; dropping it");
                return resolved;
            }
            if(const auto* undeclared = findUndeclaredKnob(knobs, resolved->fields))
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: "
                                        << label << " exposes knob '" << *undeclared
                                        << "', which metadata schema '" << resolved->name
                                        << "' does not declare; dropping it");
                return nullptr;
            }
            return resolved;
        };
        const std::string engineLabel = "engine '" + engine.name + "'";
        if(!slotted)
        {
            schema = resolveSchema(engineLabel, engine.metadataSchemaId, engine.knobs);
            if(schema == nullptr)
            {
                continue;
            }
        }
        else
        {
            // RFC 0021 §8: the per-engine checks run per slot.
            for(const auto& slot : engine.slots)
            {
                const auto* slotSchema = resolveSchema(
                    engineLabel + " slot '" + slot.name + "'", slot.metadataSchemaId, slot.knobs);
                if(slotSchema == nullptr)
                {
                    break;
                }
                slotSchemas.push_back(slotSchema);
            }
            if(slotSchemas.size() != engine.slots.size())
            {
                continue;
            }
        }

        // The whole entry, not just its descriptor: the file a pack came from is what its
        // inline kernels resolve their relative paths against.
        std::vector<CatalogEntry<KernelDescriptorPack>*> packEntries;
        for(auto& [key, entry] : catalog.packs)
        {
            if(!entry.conflicted && entry.descriptor.engineId == engine.id)
            {
                packEntries.push_back(&entry);
            }
        }

        DescriptorSet set;
        set.engine = engine;
        if(slotted)
        {
            for(size_t i = 0; i < engine.slots.size(); ++i)
            {
                auto& slotSet = set.slots.emplace_back();
                slotSet.name = engine.slots[i].name;
                slotSet.schema = *slotSchemas[i];
            }
        }
        else
        {
            set.schema = *schema;
        }
        // Which slot first claimed each kernel id, for the one-slot-per-kernel rule below.
        std::unordered_map<DescriptorId, size_t, DescriptorIdHash> kernelSlot;

        // Keyed by id: deduplicates descriptors two packs share and orders them in one
        // step.
        std::map<DescriptorId, MatchDescriptor> matchers;
        std::map<DescriptorId, DispatchDescriptor> dispatches;
        // RFC 0018 A.5 checks 5 and 6, per (matcher, engine, slot): a matcher several of this
        // engine's packs list is checked once against each KMD those packs declare kernels
        // under, the slot's for a slotted engine. "" means its references all resolve.
        std::map<std::pair<DescriptorId, size_t>, std::string> criteriaErrors;
        // The same pair check for a declarative UDD's launch formulas, per (UDD, engine, slot).
        std::map<std::pair<DescriptorId, size_t>, std::string> launchErrors;
        // What the engine publishes to those checks. The loader sets at most one arm.
        const GraphMatch engineMatch = engineGraphMatch(engine);

        for(auto* packEntry : packEntries)
        {
            // Failure granularity is the pack: a pack whose cross-references dangle or
            // whose kernels contradict the KMD is dropped while the engine keeps its other
            // packs. A duplicate kernel metadata tuple is the exception, for kernels that
            // compete at the same arch tier: an unslotted engine's state manager constructor
            // throws on it, taking the whole engine, and a slotted engine drops the offending
            // pack (RFC 0021 §8). RFC 0017 §10 wants only the colliding kernel dropped; the
            // upgrade is making that constructor log and drop rather than throw, in one place,
            // so hand-built packs get the same behavior.
            // The kernels move; the rest of the pack is copied, because the orphan and
            // unreferenced-kernel diagnostics below still read ids and arch from the catalog.
            auto kernels = std::move(packEntry->descriptor.kernels);
            KernelDescriptorPack pack = packEntry->descriptor;
            pack.kernels = std::move(kernels);
            // An inline kernel is defined by the pack's own file. Referenced kernels are
            // stamped with their own file below. treeRoot comes from the catalog entry
            // rather than the path, since only the loader knows which root it walked.
            for(auto& kernel : pack.kernels)
            {
                kernel.originDirectory = packEntry->path.parent_path();
                kernel.treeRoot = packEntry->treeRoot;
            }
            std::vector<const MatchDescriptor*> packMatchers;
            std::string reason;
            // RFC 0021 §4: `slot` is required for a slotted engine's pack and forbidden for
            // any other.
            size_t slotIndex = 0;
            if(slotted)
            {
                if(pack.slot.empty())
                {
                    reason = "declares no slot, which every pack of slotted engine '" + engine.name
                             + "' must";
                }
                else
                {
                    const auto declared = std::find_if(
                        engine.slots.begin(),
                        engine.slots.end(),
                        [&pack](const SlotDescriptor& slot) { return slot.name == pack.slot; });
                    if(declared == engine.slots.end())
                    {
                        reason = "names slot '" + pack.slot + "', which engine '" + engine.name
                                 + "' does not declare";
                    }
                    else
                    {
                        slotIndex = static_cast<size_t>(declared - engine.slots.begin());
                    }
                }
            }
            else if(!pack.slot.empty())
            {
                reason = "declares slot '" + pack.slot + "', but engine '" + engine.name
                         + "' declares no slots";
            }
            const MetadataSchema& packSchema = slotted ? set.slots[slotIndex].schema : set.schema;

            for(const auto& matcherId : pack.matcherIds)
            {
                if(!reason.empty())
                {
                    break;
                }
                const auto* matcher = detail::findDescriptor(catalog.matchers, matcherId);
                if(matcher == nullptr)
                {
                    reason
                        = "names matcher " + toString(matcherId) + ", which no descriptor defines";
                    break;
                }
                if(matcher->criteria != nullptr)
                {
                    auto [checked, inserted]
                        = criteriaErrors.try_emplace(std::make_pair(matcherId, slotIndex));
                    if(inserted)
                    {
                        checked->second
                            = criteriaReferenceError(*matcher->criteria, engineMatch, packSchema);
                    }
                    if(!checked->second.empty())
                    {
                        reason = "pairs " + describeDescriptor("matcher", matcher->name, matcherId)
                                 + " with engine '" + engine.name + "', but its criteria "
                                 + checked->second;
                        break;
                    }
                }
                packMatchers.push_back(matcher);
            }

            const auto* dispatch = reason.empty()
                                       ? detail::findDescriptor(catalog.dispatches, pack.dispatchId)
                                       : nullptr;
            if(reason.empty() && dispatch == nullptr)
            {
                reason = "names dispatch descriptor " + toString(pack.dispatchId)
                         + ", which no descriptor defines";
            }
            if(reason.empty() && dispatch->launch != nullptr)
            {
                auto [checked, inserted]
                    = launchErrors.try_emplace(std::make_pair(dispatch->id, slotIndex));
                if(inserted)
                {
                    checked->second
                        = launchReferenceError(*dispatch->launch, engineMatch, packSchema);
                }
                if(!checked->second.empty())
                {
                    reason = "pairs " + describeDescriptor("dispatch", dispatch->name, dispatch->id)
                             + " with engine '" + engine.name + "', but its launch "
                             + checked->second;
                }
            }

            // Referenced kernels join the inline ones before either check below, so a
            // `.ukd.json` is validated against the KMD exactly like a kernel spelled in
            // place, and a pack whose kernels are all references is not "empty". Appended
            // rather than interleaved: rank() orders by (score, priority, id), so position
            // never decides selection.
            if(reason.empty())
            {
                for(const auto& kernelId : pack.kernelIds)
                {
                    const auto match
                        = detail::findKernelForPack(catalog.kernels, kernelId, pack.arch);
                    if(match.kernel == nullptr)
                    {
                        // Why it did not resolve is decided where the candidates are in
                        // hand: "no descriptor defines it" reads as a missing file, and
                        // saying that about a kernel present under an arch this pack does
                        // not claim -- what a missing shard stamp looks like -- sends the
                        // reader hunting for the wrong thing.
                        reason = match.reason;
                        break;
                    }
                    if(const auto violation
                       = detail::genericArchViolation(pack.arch, match.kernel->arch);
                       !violation.empty())
                    {
                        reason = "names kernel " + toString(kernelId) + ", which " + violation;
                        break;
                    }
                    pack.kernels.push_back(*match.kernel);
                    pack.kernels.back().originDirectory = match.path.parent_path();
                    pack.kernels.back().treeRoot = match.treeRoot;
                }
            }

            // One id twice -- referenced twice, or referenced and also inline -- reaches
            // the state manager as two identical kernels, which collide on the completed
            // metadata key and throw, costing the whole engine. Dropping the pack keeps
            // the failure at pack granularity, where every other malformed pack lands.
            if(reason.empty())
            {
                std::unordered_set<DescriptorId, DescriptorIdHash> seen;
                seen.reserve(pack.kernels.size());
                for(const auto& kernel : pack.kernels)
                {
                    if(!seen.insert(kernel.id).second)
                    {
                        reason = "names kernel " + toString(kernel.id) + " more than once";
                        break;
                    }
                }
            }

            // RFC 0021 §4: a kernel serves at most one slot of an engine, so logs and records
            // can name it without its slot. Packs reach here in catalog order, so the first
            // slot to claim a kernel keeps it and the later pack is the one dropped.
            if(reason.empty() && slotted)
            {
                for(const auto& kernel : pack.kernels)
                {
                    const auto claim = kernelSlot.find(kernel.id);
                    if(claim != kernelSlot.end() && claim->second != slotIndex)
                    {
                        reason = "names kernel " + toString(kernel.id)
                                 + ", which already serves slot '"
                                 + engine.slots[claim->second].name + "' of engine '" + engine.name
                                 + "'; a kernel serves at most one slot";
                        break;
                    }
                }
            }

            if(reason.empty())
            {
                for(auto& kernel : pack.kernels)
                {
                    if(!detail::coerceKernelMetadata(kernel, packSchema, reason))
                    {
                        break;
                    }
                }
            }

            if(reason.empty() && pack.kernels.empty())
            {
                reason = "declares no kernels";
            }

            if(!reason.empty())
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: pack '"
                                        << pack.name << "' id=" << toString(pack.id) << " "
                                        << reason << "; dropping the pack");
                continue;
            }

            for(const auto* matcher : packMatchers)
            {
                matchers.emplace(matcher->id, *matcher);
            }
            dispatches.emplace(dispatch->id, *dispatch);
            for(const auto& kernel : pack.kernels)
            {
                if(slotted)
                {
                    kernelSlot.emplace(kernel.id, slotIndex);
                }
            }
            if(slotted)
            {
                set.slots[slotIndex].packs.push_back(std::move(pack));
            }
            else
            {
                set.packs.push_back(std::move(pack));
            }
        }

        if(!slotted && set.packs.empty())
        {
            // An engine with no kernels can never match, so advertising it is noise.
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                    << engine.name << "' has no loadable kernel pack; dropping it");
            continue;
        }
        // RFC 0021 §8: an empty slot makes a slotted engine decline every graph, which is
        // the engine's state to report, not a reason to withdraw it.
        for(const auto& slot : set.slots)
        {
            if(slot.packs.empty())
            {
                HIPDNN_PLUGIN_LOG_WARN("descriptor loader: engine '"
                                       << engine.name << "' slot '" << slot.name
                                       << "' has no loadable kernel pack; the engine stays "
                                          "registered and declines every graph");
            }
        }

        for(auto& [key, matcher] : matchers)
        {
            set.matchers.push_back(std::move(matcher));
        }
        for(auto& [key, dispatch] : dispatches)
        {
            set.dispatches.push_back(std::move(dispatch));
        }

        // Every role and arch is checked now; artifacts load lazily at rank time. A model
        // whose features this build computes differently (FeatureSemantics.hpp) is refused.
        // Set when a slot ranker declares a metric: RFC 0021 §8 rejects the engine.
        bool slotMetricViolation = false;
        // @p slot is the slot whose ranker @p model is, or nullptr for an engine-level model.
        const auto provenanceError = [&](const HeuristicDescriptor& model,
                                         const std::string& arch,
                                         const SlotDescriptorSet* slot) {
            const auto reason = slotted
                                    ? detail::slottedProvenanceError(
                                          model, arch, engine, set.slots, slot, set.matchers)
                                    : detail::provenanceError(
                                          model, arch, &engine, schema, set.packs, set.matchers);
            return reason.empty() ? uhd::featureSemanticsMismatch(model.featuresSignature,
                                                                  model.trainedAgainstJson)
                                  : reason;
        };
        const auto disabled = [&](const std::string& roleName,
                                  const std::string& arch,
                                  const DescriptorId& id,
                                  const std::string& reason) {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                    << engine.name << "' role=" << roleName << " arch='" << arch
                                    << "' model=" << toString(id) << " disabled: " << reason
                                    << "; engine remains available with declared-order fallback");
        };
        // RFC 0019 §3.1: one UHD per (role, arch key, metric). Two claiming one metric disable
        // that metric on that key, and every refusal marks (metric, arch) unavailable so it
        // never falls back to the `default` key's model.
        const auto resolveScoringRole =
            [&](const std::string& roleName,
                const std::map<std::string, std::vector<DescriptorId>>& references,
                bool ranking,
                std::map<std::string, std::map<std::string, HeuristicDescriptor>>& byMetric,
                std::map<std::string, std::set<std::string>>& unavailable,
                const SlotDescriptorSet* slot) {
                for(const auto& [arch, ids] : references)
                {
                    std::map<std::string,
                             std::vector<std::pair<DescriptorId, const HeuristicDescriptor*>>>
                        declared;
                    bool unidentified = false;
                    for(const auto& id : ids)
                    {
                        const auto* model = detail::findDescriptor(catalog.heuristics, id);
                        if(model == nullptr)
                        {
                            disabled(roleName, arch, id, "missing or invalid UHD descriptor");
                            unidentified = true;
                            continue;
                        }
                        // RFC 0021 §7: a slot has no time of its own, so its ranker predicts
                        // none; a metric would promise a comparable number it cannot give.
                        if(slot != nullptr && !model->score.metric.empty())
                        {
                            HIPDNN_PLUGIN_LOG_ERROR(
                                "descriptor loader: engine '"
                                << engine.name << "' slot '" << slot->name << "' ranker "
                                << toString(id) << " declares score.metric '" << model->score.metric
                                << "'; a slot ranker must be metric-less; dropping the engine");
                            slotMetricViolation = true;
                            continue;
                        }
                        // An estimate is compared across engines, so it needs a named metric
                        // (RFC 0019 §11.1); a ranker may order its own catalog without one.
                        if(!ranking && model->score.metric.empty())
                        {
                            disabled(roleName,
                                     arch,
                                     id,
                                     "declares no score.metric, which every "
                                         + std::string(roleName) + " UHD must");
                            unidentified = true;
                            continue;
                        }
                        declared[model->score.metric].emplace_back(id, model);
                    }
                    for(const auto& [metric, models] : declared)
                    {
                        if(models.size() > 1)
                        {
                            std::string named;
                            for(const auto& entry : models)
                            {
                                named += (named.empty() ? "" : ", ") + toString(entry.first);
                            }
                            HIPDNN_PLUGIN_LOG_ERROR(
                                "descriptor loader: engine '"
                                << engine.name << "' role=" << roleName << " arch='" << arch
                                << "' names more than one UHD for metric "
                                << detail::describeMetric(metric) << " (" << named
                                << "); disabling that metric on that architecture key, engine "
                                   "remains available");
                            unavailable[metric].insert(arch);
                            continue;
                        }
                        const auto& [id, model] = models.front();
                        if(const auto reason = provenanceError(*model, arch, slot); !reason.empty())
                        {
                            disabled(roleName, arch, id, reason);
                            unavailable[metric].insert(arch);
                            continue;
                        }
                        auto& resolved = byMetric[metric].emplace(arch, *model).first->second;
                        resolved.treeRoot = catalog.heuristics.at(id).treeRoot;
                        if(!ranking)
                        {
                            // Backfilled by the loader, so the model agrees with its role map.
                            resolved.engineName = engine.name;
                            resolved.role = roleName;
                            resolved.arch = arch;
                        }
                    }
                    // A missing or metric-less entry may stand for any metric not otherwise
                    // served here, so each is withheld on this key rather than falling back
                    // across arches.
                    if(unidentified)
                    {
                        std::vector<std::string> candidates;
                        if(ranking)
                        {
                            candidates.emplace_back();
                        }
                        for(const auto& metric : hipdnn_data_sdk::utilities::RANKING_METRICS)
                        {
                            candidates.emplace_back(metric.name);
                        }
                        for(const auto& metric : candidates)
                        {
                            if(declared.count(metric) == 0)
                            {
                                unavailable[metric].insert(arch);
                            }
                        }
                    }
                }
            };
        resolveScoringRole("sort_kernel_catalog",
                           engine.sortKernelCatalog,
                           true,
                           set.heuristicsByMetric,
                           set.unavailableHeuristicArches,
                           nullptr);
        resolveScoringRole("predict_engine",
                           engine.predictEngine,
                           false,
                           set.enginePredictionsByMetric,
                           set.unavailableEnginePredictionArches,
                           nullptr);
        // RFC 0021 §4: each slot owns its ranker; resolved against that slot's KMD and packs.
        for(size_t slotIndex = 0; slotIndex < set.slots.size(); ++slotIndex)
        {
            auto& slot = set.slots[slotIndex];
            resolveScoringRole("sort_kernel_catalog slot='" + slot.name + "'",
                               engine.slots[slotIndex].sortKernelCatalog,
                               true,
                               slot.heuristicsByMetric,
                               slot.unavailableHeuristicArches,
                               &slot);
        }
        if(slotMetricViolation)
        {
            continue;
        }
        // Validated for its diagnostics only; nothing consumes a candidate generator yet.
        for(const auto& [arch, ids] : engine.predictApplicableKernels)
        {
            for(const auto& id : ids)
            {
                const auto* model = detail::findDescriptor(catalog.heuristics, id);
                const auto reason = model == nullptr
                                        ? std::string("missing or invalid UHD descriptor")
                                        : provenanceError(*model, arch, nullptr);
                if(!reason.empty())
                {
                    disabled("predict_applicable_kernels", arch, id, reason);
                }
            }
        }
        detail::refreshDefaultRanker(set);
        for(auto& slot : set.slots)
        {
            detail::refreshSlotDefaultRanker(slot);
        }

        sets.push_back(std::move(set));
    }

    // Packs are only ever reached through the per-engine scan above, so a pack naming an
    // id no UED defines would otherwise vanish with no diagnostic -- the one silent
    // failure in a loader where every other rejection is logged. Diagnostics only; never
    // changes what gets loaded.
    std::vector<const CatalogEntry<KernelDescriptorPack>*> orphans;
    for(const auto& [key, entry] : catalog.packs)
    {
        if(!entry.conflicted
           && catalog.engines.find(entry.descriptor.engineId) == catalog.engines.end())
        {
            orphans.push_back(&entry);
        }
    }
    for(const auto* entry : orphans)
    {
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: pack '"
                                << entry->descriptor.name
                                << "' id=" << toString(entry->descriptor.id) << " names engine "
                                << toString(entry->descriptor.engineId)
                                << ", which no descriptor defines; dropping it");
    }

    // Same argument one level down: a standalone kernel is reachable only through a pack's
    // reference list, so one nobody names does nothing and says nothing. WARN, not ERROR --
    // an unreferenced kernel costs no engine, and a typo'd reference already dropped its
    // pack loudly above; this is the other half of that story.
    std::vector<const CatalogEntry<KernelDescriptor>*> unreferenced;
    for(const auto& kernelEntry : catalog.kernels)
    {
        if(kernelEntry.second.conflicted)
        {
            continue;
        }
        const DescriptorId& kernelId = kernelEntry.first.first;
        // Naming the id is not enough: a gfx942 pack naming this id resolves to the gfx942
        // kernel, which says nothing about the gfx950 entry under the same id. The pack
        // must actually resolve to *this* entry.
        const bool named
            = std::any_of(catalog.packs.begin(), catalog.packs.end(), [&](const auto& packEntry) {
                  const auto& pack = packEntry.second.descriptor;
                  const auto& ids = pack.kernelIds;
                  return !packEntry.second.conflicted
                         && std::find(ids.begin(), ids.end(), kernelId) != ids.end()
                         && detail::findKernelForPack(catalog.kernels, kernelId, pack.arch).kernel
                                == &kernelEntry.second.descriptor;
              });
        if(!named)
        {
            unreferenced.push_back(&kernelEntry.second);
        }
    }
    // No sort: catalog.kernels is ordered by (id, arch), and an id alone no longer orders
    // these -- it repeats across shards.
    for(const auto* entry : unreferenced)
    {
        HIPDNN_PLUGIN_LOG_WARN("descriptor loader: kernel '"
                               << entry->descriptor.name << "' id="
                               << toString(entry->descriptor.id) << " loaded from " << entry->path
                               << ", but no pack references it; it will never be dispatched");
    }

    return sets;
}

/// Why a declared L1 model was refused, and what that refusal means downstream.
struct DeclaredModelRefusal
{
    /// RFC 0019 §11.2: UNAVAILABLE means this build has no answer; INVALID means a model
    /// is present and failed its contract.
    hipdnn_flatbuffers_sdk::data_objects::PredictionStatus status;
    std::string reason;
};

/// One opaque engine's resolved L1 binding: the models its provider declared, keyed by the
/// metric each declares and then by architecture exactly as the declaration spelled it, and
/// the (metric, architecture) pairs whose declared model this build refused.
struct DeclaredEnginePredictions
{
    std::map<std::string, std::map<std::string, HeuristicDescriptor>> byMetric;
    /// Separate from absent pairs, which mean nothing was declared or deployed.
    std::map<std::string, std::map<std::string, DeclaredModelRefusal>> refused;
};

/**
 * @brief The `predict_engine` models an engine with no UED declared by UUID.
 *
 * RFC 0019 Open Question 7: an engine with no UED binds its L1 model by naming the UHD's
 * UUID in provider code; @p declared is that declaration. Each declared id gets the same
 * pre-flight, provenance and feature-semantics checks as a UED role reference, and the
 * model must record @p selectorRevision: a stale L1 estimate would change which engine
 * is selected, so it is refused rather than warned about.
 *
 * Never throws, and no refusal costs the engine. A declared id no descriptor defines
 * leaves the arch unbound, since a declaration may ship ahead of its model (§5).
 *
 * @param engineName       The declaring engine's hipDNN name.
 * @param selectorRevision The selector identity this engine build reports, as passed
 *                         to uhd::predictEngine.
 * @param declared         Arch (`default` or a `gcnArchName` prefix) to UHD ids, one
 *                         per metric; each metric comes from the UHD it names.
 */
inline DeclaredEnginePredictions resolveDeclaredEnginePredictions(
    const DescriptorCatalog& catalog,
    const std::string& engineName,
    const std::string& selectorRevision,
    const std::map<std::string, std::vector<DescriptorId>>& declared)
{
    using hipdnn_flatbuffers_sdk::data_objects::PredictionStatus;
    constexpr const char* ROLE = "predict_engine";
    DeclaredEnginePredictions resolved;
    const auto refuse = [&](const std::string& metric,
                            const std::string& arch,
                            const DescriptorId& id,
                            PredictionStatus status,
                            std::string reason) {
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                << engineName << "' role=" << ROLE << " metric='" << metric
                                << "' arch='" << arch << "' declared model=" << toString(id)
                                << " disabled: " << reason
                                << "; engine remains available with declared-order fallback");
        resolved.refused[metric].insert_or_assign(arch,
                                                  DeclaredModelRefusal{status, std::move(reason)});
    };
    for(const auto& [arch, ids] : declared)
    {
        std::map<std::string, std::vector<std::pair<DescriptorId, const HeuristicDescriptor*>>>
            byMetric;
        for(const auto& id : ids)
        {
            const auto* model = detail::findDescriptor(catalog.heuristics, id);
            if(model == nullptr)
            {
                HIPDNN_PLUGIN_LOG_INFO("descriptor loader: engine '"
                                       << engineName << "' declares " << ROLE << " model "
                                       << toString(id) << " for arch '" << arch
                                       << "', which is not deployed; the engine reports no "
                                          "prediction for it");
                continue;
            }
            // There is no metric to refuse it under, so it is dropped rather than refused.
            if(hipdnn_data_sdk::utilities::findRankingMetric(model->score.metric) == nullptr)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                        << engineName << "' role=" << ROLE << " arch='" << arch
                                        << "' declared model=" << toString(id)
                                        << " names no registered score.metric; dropping it");
                continue;
            }
            byMetric[model->score.metric].emplace_back(id, model);
        }
        for(const auto& [metric, models] : byMetric)
        {
            const auto& [id, model] = models.front();
            if(models.size() > 1)
            {
                refuse(metric,
                       arch,
                       id,
                       PredictionStatus::INVALID,
                       "more than one declared " + std::string(ROLE) + " UHD names metric '"
                           + metric + "' for this architecture");
                continue;
            }
            std::string reason = detail::provenanceError(*model, arch, nullptr, nullptr, {}, {});
            auto status = PredictionStatus::INVALID;
            HeuristicDescriptor bound;
            if(reason.empty())
            {
                bound = *model;
                // Backfilled from the declaration, never authored (§3.1).
                bound.treeRoot = catalog.heuristics.at(id).treeRoot;
                bound.engineName = engineName;
                bound.role = ROLE;
                bound.arch = arch;
                if(!detail::usableModel(engineName,
                                        arch,
                                        bound,
                                        "the engine reports no prediction",
                                        /*uhdScorer=*/true))
                {
                    reason = "model failed its symbol or artifact pre-flight";
                }
                else if(bound.trainedAgainstSelectorRevision.empty())
                {
                    // Unverifiable, so a contract failure (INVALID) rather than a wrong build.
                    reason = "model records no trained_against.selector_revision, so it cannot "
                             "be matched to a provider build";
                }
                else if(bound.trainedAgainstSelectorRevision != selectorRevision)
                {
                    status = PredictionStatus::UNAVAILABLE;
                    reason = "model was trained against " + bound.trainedAgainstSelectorRevision
                             + ", engine reports " + selectorRevision;
                }
                else if(auto mismatch = uhd::featureSemanticsMismatch(bound.featuresSignature,
                                                                      bound.trainedAgainstJson);
                        !mismatch.empty())
                {
                    // Wrong build, not a broken model: refused like a stale selector.
                    status = PredictionStatus::UNAVAILABLE;
                    reason = std::move(mismatch);
                }
            }
            if(!reason.empty())
            {
                refuse(metric, arch, id, status, std::move(reason));
                continue;
            }
            resolved.byMetric[metric].emplace(arch, std::move(bound));
        }
    }
    return resolved;
}

/// @brief The roots form: parses @p roots once and resolves @p declared out of them.
/// A provider that already holds a catalog should pass it rather than pay a second walk.
inline DeclaredEnginePredictions resolveDeclaredEnginePredictions(
    const std::vector<std::filesystem::path>& roots,
    const std::string& engineName,
    const std::string& selectorRevision,
    const std::map<std::string, std::vector<DescriptorId>>& declared)
{
    return resolveDeclaredEnginePredictions(
        loadDescriptorCatalog(roots), engineName, selectorRevision, declared);
}

namespace detail
{

/// The engine names this loader has registered, held in a deque because EngineRegistrar
/// stores a string_view into whatever it was handed: the referenced storage must outlive
/// the process-wide map, and a deque never relocates the elements already in it. Also what
/// tells a name this loader registered on an earlier call apart from a foreign engine's.
inline std::deque<std::string>& registeredEngineNames()
{
    static std::deque<std::string> s_names;
    return s_names;
}

} // namespace detail

/// A descriptor set that passed validation, with the state manager validation built for it.
/// Held as one value so the two cannot be paired wrongly: a caller constructing an engine
/// from the set need not build the state manager a second time.
template <typename THandle>
struct ValidatedSet
{
    DescriptorSet set;
    std::unique_ptr<KernelIngestorStateManager<THandle>> stateManager; ///< Never null.
};

/**
 * @brief Every descriptor set in @p catalog that this provider can actually construct.
 *
 * The provider-facing entry point, and the only place validation happens. A set survives
 * only if every native symbol it names is registered, its name claims an engine id no
 * already-registered engine holds, and a state manager built from it constructs without
 * throwing, so an engine this returns is one the provider can advertise and then serve.
 *
 * Takes a parsed catalog so a provider that also calls resolveDeclaredEnginePredictions
 * walks the trees once. The catalog is taken by value and its pack kernels move into the
 * returned sets (see resolveDescriptorSets), so resolve declared predictions first and
 * pass an rvalue. @p source names the catalog's origin in the summary line.
 *
 * A summary line reports how many sets survived and how many validation dropped. The line
 * is an error if validation drops a set.
 *
 * @warning Native symbols must already be registered when this is called; a set naming an
 *          unregistered symbol is dropped.
 *
 * @return Each surviving set with the state manager validation built for it.
 */
template <typename THandle>
inline std::vector<ValidatedSet<THandle>> loadValidatedDescriptorSets(DescriptorCatalog catalog,
                                                                      std::string_view source
                                                                      = "the descriptor catalog")
{
    std::vector<ValidatedSet<THandle>> validated;
    size_t dropped = 0;

    for(auto& set : resolveDescriptorSets(std::move(catalog)))
    {
        // Checked here rather than inside KernelIngestorStateManager's constructor, where
        // the other cross-reference validation lives, because getDispatchDetails() throws
        // only *after* applicability has told hipDNN the engine will serve the graph --
        // far too late to skip a descriptor.
        bool resolvable = true;
        for(const auto& matcher : set.matchers)
        {
            if(matcher.criteria != nullptr)
            {
                continue;
            }
            const bool registered = matcher.scope == MatchScope::GRAPH
                                        ? GraphCriterionRegistry::isRegistered(matcher.matchSymbol)
                                        : KernelMatcherRegistry::isRegistered(matcher.matchSymbol);
            if(!registered)
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                        << set.engine.name << "' names unregistered match symbol '"
                                        << matcher.matchSymbol << "'; dropping it");
                resolvable = false;
            }
        }
        if(!set.engine.graphMatchNativeSymbol.empty()
           && !GraphMatchRegistry::isRegistered(set.engine.graphMatchNativeSymbol))
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                    << set.engine.name
                                    << "' names unregistered graph_match symbol '"
                                    << set.engine.graphMatchNativeSymbol << "'; dropping it");
            resolvable = false;
        }
        for(const auto& dispatch : set.dispatches)
        {
            if(!DispatchRegistry<THandle>::isRegistered(dispatch.dispatchSymbol))
            {
                HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                        << set.engine.name
                                        << "' names unregistered dispatch symbol '"
                                        << dispatch.dispatchSymbol << "'; dropping it");
                resolvable = false;
            }
        }
        // Prediction models get the same pre-flight as ranking models, per metric: a failed
        // (metric, arch) entry is withheld without touching that arch's other metrics.
        const auto prune =
            [&set](auto& byMetric, auto& unavailable, const char* absent, bool uhdScorer) {
                for(auto metricIt = byMetric.begin(); metricIt != byMetric.end();)
                {
                    auto& byArch = metricIt->second;
                    for(auto modelIt = byArch.begin(); modelIt != byArch.end();)
                    {
                        if(detail::usableModel(
                               set.engine.name, modelIt->first, modelIt->second, absent, uhdScorer))
                        {
                            ++modelIt;
                            continue;
                        }
                        unavailable[metricIt->first].insert(modelIt->first);
                        modelIt = byArch.erase(modelIt);
                    }
                    metricIt = byArch.empty() ? byMetric.erase(metricIt) : std::next(metricIt);
                }
            };
        prune(set.heuristicsByMetric,
              set.unavailableHeuristicArches,
              "kernels will rank by priority, then descriptor id",
              /*uhdScorer=*/false);
        prune(set.enginePredictionsByMetric,
              set.unavailableEnginePredictionArches,
              "the engine reports no prediction",
              /*uhdScorer=*/true);
        for(auto& slot : set.slots)
        {
            // A slot ranker is pruned like an engine-level one, per slot (RFC 0021 §8: the
            // RFC 0019 §6.3 checks run per slot).
            prune(slot.heuristicsByMetric,
                  slot.unavailableHeuristicArches,
                  "kernels will rank by priority, then descriptor id",
                  /*uhdScorer=*/false);
            detail::refreshSlotDefaultRanker(slot);
        }
        detail::refreshDefaultRanker(set);

        // A name hashing onto an engine someone else already registered is dropped and the
        // incumbent stands (RFC 0020 §13.2.1's drop-all applies to UEDs in a collision, not
        // to a hand-written engine); skipped for a name this loader itself registered, so
        // reloading a directory is idempotent. Rarely reachable by design -- §4.2 requires
        // a scoped `namespace:local` name and every built-in is unscoped, so this needs an
        // FNV-1a collision between the two spellings, not a literal name clash.
        //
        // What this check can't see: getEngineIdToNameMap()'s registry is private to one
        // plugin (hidden visibility, --exclude-libs=ALL), so a name colliding with a
        // DIFFERENT plugin's engine is invisible to this local lookup. That collision is
        // still caught, just elsewhere and more harshly: EnginePluginManager::
        // validateBeforeAdding tracks every id already loaded and rejects a later plugin
        // outright on overlap, so the whole plugin fails to load -- every engine it ships,
        // not just the one that collided. In-process pairs neither check can see (two
        // hand-written engines, or anything registering after load) are caught by
        // EngineManager::addEngine, which logs the duplicate instead of letting the map
        // discard it in silence.
        const auto& registered = hipdnn_data_sdk::utilities::getEngineIdToNameMap();
        const auto claimed
            = registered.find(hipdnn_data_sdk::utilities::engineNameToId(set.engine.name));
        const auto& ours = detail::registeredEngineNames();
        if(claimed != registered.end()
           && std::find(ours.begin(), ours.end(), set.engine.name) == ours.end())
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                    << set.engine.name << "' collides with already-registered '"
                                    << claimed->second << "' on engine id "
                                    << hipdnn_data_sdk::utilities::formatEngineIdHex(claimed->first)
                                    << "; dropping it");
            resolvable = false;
        }
        if(!resolvable)
        {
            ++dropped;
            continue;
        }

        std::unique_ptr<KernelIngestorStateManager<THandle>> built;
        try
        {
            // Built to prove the set validates -- Container::copyEngineIds is static and
            // would otherwise advertise an id for a set that fails to construct -- and
            // returned with the set, so an engine constructed from it is not built twice.
            built = makeStateManager<THandle>(set, engineGraphMatch(set.engine));
        }
        catch(const std::exception& error)
        {
            HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: engine '"
                                    << set.engine.name << "' does not validate: " << error.what()
                                    << "; dropping it");
            ++dropped;
            continue;
        }

        // Best-effort: the checks above reject real name collisions, so a throw here means an
        // earlier call already registered this name.
        auto& registeredNames = detail::registeredEngineNames();
        try
        {
            registeredNames.push_back(set.engine.name);
            const hipdnn_data_sdk::utilities::EngineRegistrar registrar{registeredNames.back()};
            static_cast<void>(registrar);
        }
        catch(const std::exception& error)
        {
            registeredNames.pop_back();
            HIPDNN_PLUGIN_LOG_INFO("descriptor loader: engine name '"
                                   << set.engine.name
                                   << "' was not registered for diagnostics: " << error.what());
        }

        validated.push_back(ValidatedSet<THandle>{std::move(set), std::move(built)});
    }

    if(dropped == 0)
    {
        HIPDNN_PLUGIN_LOG_INFO("descriptor loader: "
                               << validated.size() << " descriptor-backed engine(s) loaded from "
                               << source << "; " << dropped << " dropped during validation");
    }
    else
    {
        HIPDNN_PLUGIN_LOG_ERROR("descriptor loader: "
                                << dropped << " descriptor set(s) dropped during validation; "
                                << validated.size() << " descriptor-backed engine(s) loaded from "
                                << source);
    }
    return validated;
}

/// @brief The roots form: reads every descriptor file under @p roots, then validates.
template <typename THandle>
inline std::vector<ValidatedSet<THandle>>
    loadValidatedDescriptorSets(const std::vector<std::filesystem::path>& roots)
{
    std::string from;
    for(const auto& root : roots)
    {
        from += (from.empty() ? "" : ", ") + root.string();
    }
    HIPDNN_PLUGIN_LOG_INFO("descriptor loader: reading descriptor root(s) " << from);
    return loadValidatedDescriptorSets<THandle>(loadDescriptorCatalog(roots), from);
}

/// @brief The one-root form: every constructible descriptor set under @p root.
template <typename THandle>
inline std::vector<ValidatedSet<THandle>>
    loadValidatedDescriptorSets(const std::filesystem::path& root)
{
    return loadValidatedDescriptorSets<THandle>(std::vector<std::filesystem::path>{root});
}

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
