// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/adapter/JitkcKernelCode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/GpuGenericTargets.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <nlohmann/json.hpp>

#include "compilation/CodeObjectLoad.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::KernelSource;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::MetadataValue;

namespace
{

/// The KMD fields `jitkc hipdnn --artifact-fields` adds to an engine. Neither is a knob.
constexpr const char* ARTIFACT_FIELD = "jitkc_artifact";
constexpr const char* DESCRIPTOR_FIELD = "jitkc_descriptor";
/// The KMD field `jitkc hipdnn` adds when a target is generic: a JIT UKD's compile target, the
/// generic target. Not a knob; absent or empty, the entry compiles for the device's processor.
constexpr const char* TARGET_FIELD = "jitkc_target";
/// No descriptor knob may carry this prefix, so metadata under it is never a knob.
constexpr std::string_view RESERVED_PREFIX = "jitkc_";
/// The fusion component of an unfused compile's key.
constexpr const char* UNFUSED = "none";

struct ContextDeleter
{
    void operator()(jitkcContext_t* c) const
    {
        jitkcContextDestroy(c);
    }
};
struct KernelDeleter
{
    void operator()(jitkcKernel_t* k) const
    {
        jitkcKernelDestroy(k);
    }
};
struct KnobsDeleter
{
    void operator()(jitkcKnobs_t* k) const
    {
        jitkcKnobsDestroy(k);
    }
};
struct ArtifactDeleter
{
    void operator()(const jitkcArtifact_t* a) const
    {
        jitkcArtifactDestroy(const_cast<jitkcArtifact_t*>(a));
    }
};

std::string takeDiag(jitkcDiag_t* d)
{
    std::string s = d != nullptr ? jitkcDiagMessage(d) : "";
    jitkcDiagDestroy(d);
    return s;
}

/// jitkc's own messages (compile-worker failures, the in-process fallback) in hipDNN's log.
void jitkcLog(int level, const char* message, void* /*user*/)
{
    if(level <= 0)
    {
        HIPDNN_PLUGIN_LOG_ERROR("jitkc: " << message);
    }
    else if(level == 1)
    {
        HIPDNN_PLUGIN_LOG_WARN("jitkc: " << message);
    }
    else
    {
        HIPDNN_PLUGIN_LOG_INFO("jitkc: " << message);
    }
}

/// What the provider reads from one `jitkc_artifact` string, parsed once per distinct
/// string.
struct ArtifactFacts
{
    std::string symbol;
    std::string target;
    /// The full knob vector the shipped object was compiled from.
    nlohmann::json knobs;
    /// `knobs`, dumped canonically (sorted keys, compact).
    std::string knobKey;
};

/// Reads JITKC_WORKER_PATH from the process environment (matching jitkc::getSecureEnv: ignored in secure
/// execution, since it names the program the compiler runs).
std::string currentWorkerPathEnv()
{
    return hipdnn_data_sdk::utilities::getSecureEnv("JITKC_WORKER_PATH");
}

/// Process-lifetime compiler state: contexts keyed by JITKC_WORKER_PATH, memoized worker
/// availability, loaded descriptors by path, JIT artifacts and failed compiles by compile key,
/// prebuilt artifacts by (UKD id, target), and the parsed `jitkc_artifact` strings.
struct Jit
{
    std::mutex mutex;
    std::mutex probeMutex; // serializes jitkcContextJitAvailable without holding mutex
    std::shared_ptr<jitkcContext_t> defaultContext;
    std::unordered_map<std::string, std::shared_ptr<jitkcContext_t>> contextsByWorkerEnv;
    // Keyed by currentWorkerPathEnv(): empty string means JIT is available; non-empty is the
    // diagnostic from jitkcContextJitAvailable() or a JITKC_FAILURE_SPAWN compile error.
    std::unordered_map<std::string, std::string> workerAvailability;
    std::map<std::string, std::shared_ptr<jitkcKernel_t>> kernels;
    std::map<std::string, std::shared_ptr<const jitkcArtifact_t>> artifacts;
    std::map<std::string, std::string> failed; // compile key -> diagnostic
    std::map<std::string, std::shared_ptr<const jitkcArtifact_t>> prebuilt;
    std::unordered_map<std::string, std::shared_ptr<const ArtifactFacts>> facts;
    std::map<std::string, int64_t>
        specificity; // descriptor|knobs|target -> declined lattice points
    std::set<std::string> refusedKnobs; // knob refusals checkJitkcMatch has logged

    Jit()
    {
        // No disk cache: hipDNN owns code-object caching (RFC 0023 I4). Compiles always run in a
        // supervised jitkc-worker process located by jitkc's worker search order
        // (JITKC_WORKER_PATH, else beside this module, beside the executable, or in
        // JITKC_INSTALL_WORKER_DIR); without one, JIT kernels decline (FOUNDATION 4.2).
        jitkcSetLogCallback(jitkcLog, nullptr);
        defaultContext = createContext();
        contextsByWorkerEnv.emplace(currentWorkerPathEnv(), defaultContext);
    }

    static std::shared_ptr<jitkcContext_t> createContext()
    {
        jitkcContextOptions_t options{};
        options.structSize = sizeof(jitkcContextOptions_t);
        jitkcContext_t* raw = nullptr;
        if(jitkcContextCreate(&options, &raw) != JITKC_STATUS_SUCCESS || raw == nullptr)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                        "jitkc: failed to create compiler context");
        }
        return {raw, ContextDeleter{}};
    }
};

Jit& jit()
{
    static Jit s_jit;
    return s_jit;
}

std::shared_ptr<jitkcContext_t> contextForWorkerEnv(const std::string& workerEnv)
{
    auto& j = jit();
    const std::lock_guard<std::mutex> lock(j.mutex);
    const auto it = j.contextsByWorkerEnv.find(workerEnv);
    if(it != j.contextsByWorkerEnv.end())
    {
        return it->second;
    }
    auto created = Jit::createContext();
    return j.contextsByWorkerEnv.emplace(workerEnv, std::move(created)).first->second;
}

/// The module cache behind prebuiltLoader().
compilation::KpackModuleCache& prebuiltModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

/// The loader for prebuilt jitkc objects, with its own module cache.
const compilation::KpackKernelLoader& prebuiltLoader()
{
    static const compilation::KpackKernelLoader s_loader(prebuiltModuleCache());
    return s_loader;
}

std::string label(const KernelDefinition& kernel)
{
    return hipdnn_plugin_sdk::ingestor::describeDescriptor("kernel", kernel.name, kernel.kernelId);
}

bool isReserved(const std::string& name)
{
    return name.compare(0, RESERVED_PREFIX.size(), RESERVED_PREFIX) == 0;
}

/// The non-empty string metadata field @p name, or null.
const std::string* nonEmptyString(const KernelDefinition& kernel, const char* name)
{
    const auto it = kernel.metadata.find(name);
    if(it == kernel.metadata.end())
    {
        return nullptr;
    }
    const auto* value = std::get_if<std::string>(&it->second);
    return value != nullptr && !value->empty() ? value : nullptr;
}

/// A UKD resolved for jitkc: its source, its descriptor, and its canonical knob vector.
struct JitkcEntry
{
    const KernelSource* source = nullptr;
    std::shared_ptr<jitkcKernel_t> descriptor;
    std::string descriptorPath;
    /// The UKD's `jitkc_artifact` text and what it says; null when it carries none.
    const std::string* artifactJson = nullptr;
    std::shared_ptr<const ArtifactFacts> artifact;
    std::string knobKey;
};

// The path confinement IngestorKernelCode.hpp applies to a kpack archive, kept here for the
// descriptor and archive a jitkc UKD names, so the shared header stays as it is.
/// Whether @p relative, a lexically_relative() result, leaves the directory it was measured
/// from: it is empty (no relative form exists) or its first component is `..`. A name that
/// merely starts with two dots (`..cache`) stays inside.
inline bool jitkcLeavesBoundary(const std::filesystem::path& relative)
{
    return relative.empty() || *relative.begin() == "..";
}

/// The file @p relativePath names, resolved against the kernel's originDirectory and
/// confined to the descriptor tree the kernel was loaded from. @p subject opens every
/// diagnostic (who asked, for which authored path), and @p fileNoun names what the path
/// reaches ("archive", "descriptor").
/// @throws HipdnnPluginException INVALID_VALUE when the path resolves outside the tree, or
///         reaches its file through a link inside it.
inline std::filesystem::path
    resolveInsideDescriptorTree(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                const std::string& relativePath,
                                const std::string& subject,
                                const std::string& fileNoun)
{
    // The path is authored relative to the descriptor that declared it; originDirectory
    // is the loader-supplied anchor that makes it nameable. weakly_canonical because the
    // target need not exist -- when it does not, the open failure is the diagnostic, not a
    // filesystem exception.
    std::error_code ignored;
    const std::filesystem::path origin
        = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    std::filesystem::path resolved
        = std::filesystem::weakly_canonical(origin / relativePath, ignored);

    // A descriptor names a file shipped inside the tree it was loaded from, never one
    // elsewhere on the filesystem. weakly_canonical normalises `..` and absolute paths
    // rather than rejecting them, so without this a descriptor could name any readable
    // file and have it loaded. Compare canonical forms: the lexical check alone would miss
    // a symlink out of the tree.
    //
    // The boundary is the TREE, not the descriptor's own directory. One archive ships per
    // arch shard, at the shard root, so a descriptor authored in a child folder -- which is
    // every production layout, since packing preserves the authored subpath -- has to climb
    // out of its own directory to reach it.
    //
    // treeRoot rather than a derived arch-shard root: it is what the loader actually
    // walked, so it needs no filesystem probing and assumes nothing about how deep a shard
    // sits under it. A kernel built in memory carries neither path, but an empty treeRoot
    // narrows the boundary to the descriptor's own directory rather than opening a hole,
    // so fall back to origin.
    const std::filesystem::path boundary
        = kernel.treeRoot.empty() ? origin
                                  : std::filesystem::weakly_canonical(kernel.treeRoot, ignored);
    if(resolved != boundary && jitkcLeavesBoundary(resolved.lexically_relative(boundary)))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            subject + " resolves to '" + resolved.string()
                + "', which is outside the descriptor tree '" + boundary.string() + "'");
    }

    // Reject a path that reaches its file through a link -- a POSIX symlink or a Windows
    // junction -- inside the tree.
    //
    // Walked over the UN-canonicalised join: weakly_canonical has already resolved the
    // symlinks in whatever prefix exists, so testing `resolved` would find none. Scoped
    // strictly below `boundary` because a tree under a symlinked prefix is ordinary.
    //
    // Each component must BE an ordinary file or directory rather than merely not be one
    // named kind. MSVC reports a junction as file_type::junction, so is_symlink answers
    // false for one -- and mklink /J needs no privilege, unlike a symlink.
    //
    // This refuses a path that IS a link at validation time and does not close the
    // time-of-check/time-of-use race: kpack_open and jitkc's descriptor load are path-only.
    std::filesystem::path prefix;
    for(const auto& component : origin / relativePath)
    {
        prefix /= component;
        if(component == "." || component == "..")
        {
            continue;
        }
        const std::filesystem::path below = prefix.lexically_relative(boundary);
        if(below == "." || jitkcLeavesBoundary(below))
        {
            continue;
        }
        // symlink_status, not status: the latter follows the link and reports the
        // target's kind, which is exactly the answer that must not be trusted here.
        const std::filesystem::file_type kind
            = std::filesystem::symlink_status(prefix, ignored).type();

        // not_found is allowed through so the file's own absence is reported by whatever
        // opens it, which names it, rather than as a link that is not there either.
        if(kind != std::filesystem::file_type::regular
           && kind != std::filesystem::file_type::directory
           && kind != std::filesystem::file_type::not_found)
        {
            std::string message = subject;
            message += " reaches its ";
            message += fileNoun;
            message += " through the link '";
            message += prefix.string();
            message += "' inside the descriptor tree '";
            message += boundary.string();
            message += '\'';
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                                           std::move(message));
        }
    }
    return resolved;
}

/// The archive a KPACK source's `library` names, confined like a descriptor (local copy).
inline std::filesystem::path
    resolveKpackLibrary(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                        const hipdnn_plugin_sdk::ingestor::KernelSource& source,
                        const std::string& label)
{
    return resolveInsideDescriptorTree(kernel,
                                       source.library,
                                       "kpack kernel source for " + label + ": library '"
                                           + source.library + "'",
                                       "archive");
}

/// The jitkc descriptor at @p relative, resolved inside the descriptor tree the UKD was
/// loaded from by the rule the kpack adapter applies to its archive (no escape, no link).
std::pair<std::shared_ptr<jitkcKernel_t>, std::string>
    loadDescriptor(const KernelDefinition& kernel, const std::string& relative)
{
    const auto path = resolveInsideDescriptorTree(
        kernel, relative, label(kernel) + ": jitkc descriptor '" + relative + "'", "descriptor");
    // jitkc's C API takes UTF-8 paths; path::string() would be the ANSI code page on Windows.
    const auto utf8 = path.u8string(); // std::string before C++20, std::u8string from C++20
    std::string key(utf8.begin(), utf8.end());
    auto& j = jit();
    const std::lock_guard<std::mutex> lock(j.mutex);
    const auto it = j.kernels.find(key);
    if(it != j.kernels.end())
    {
        return {it->second, std::move(key)};
    }
    jitkcKernel_t* raw = nullptr;
    jitkcDiag_t* diag = nullptr;
    if(jitkcKernelLoadFile(j.defaultContext.get(), key.c_str(), &raw, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    "jitkc: cannot load '" + key + "': " + takeDiag(diag));
    }
    std::shared_ptr<jitkcKernel_t> loaded(raw, KernelDeleter{});
    j.kernels.emplace(key, loaded);
    return {std::move(loaded), std::move(key)};
}

/// What a `jitkc_artifact` string says, parsed on first sight and shared after.
/// The deepest nesting of `[` and `{` in a JSON text, outside strings; the scan stops once it
/// passes @p limit. Read before parsing, so a deeply nested value never reaches the recursive
/// serializer (a refusal message dumps it) or the parser's own stack.
size_t jsonNestingPast(const std::string& text, size_t limit)
{
    size_t depth = 0;
    bool inString = false;
    bool escaped = false;
    for(const char c : text)
    {
        if(inString)
        {
            if(escaped)
            {
                escaped = false;
            }
            else if(c == '\\')
            {
                escaped = true;
            }
            else if(c == '"')
            {
                inString = false;
            }
            continue;
        }
        if(c == '"')
        {
            inString = true;
        }
        else if(c == '[' || c == '{')
        {
            if(++depth > limit)
            {
                return depth;
            }
        }
        else if((c == ']' || c == '}') && depth > 0)
        {
            --depth;
        }
    }
    return depth;
}

/// The deepest `jitkc_artifact` a UKD may carry: the 64 levels jitkc allows any JSON input
/// (RFC 0029 section 4.4). An artifact `jitkc hipdnn` writes nests three.
constexpr size_t MAX_ARTIFACT_NESTING = 64;

std::shared_ptr<const ArtifactFacts> artifactFacts(const KernelDefinition& kernel,
                                                   const std::string& text)
{
    auto& j = jit();
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.facts.find(text);
        if(it != j.facts.end())
        {
            return it->second;
        }
    }
    const auto malformed = [&](const std::string& why) {
        return HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                     label(kernel) + ": its jitkc_artifact " + why);
    };
    if(jsonNestingPast(text, MAX_ARTIFACT_NESTING) > MAX_ARTIFACT_NESTING)
    {
        throw malformed("nests deeper than " + std::to_string(MAX_ARTIFACT_NESTING) + " levels");
    }
    const nlohmann::json parsed = nlohmann::json::parse(text, nullptr, false);
    if(parsed.is_discarded() || !parsed.is_object())
    {
        throw malformed("is not a JSON object");
    }
    const auto symbol = parsed.find("symbol");
    const auto target = parsed.find("target");
    const auto knobs = parsed.find("knobs");
    if(symbol == parsed.end() || !symbol->is_string() || target == parsed.end()
       || !target->is_string() || knobs == parsed.end() || !knobs->is_object())
    {
        throw malformed("lacks a string 'symbol', a string 'target' or an object 'knobs'");
    }
    // A knob is an enum (string), an int or a bool; any other value would be dropped from
    // the compiled vector, so it is refused here instead.
    for(const auto& [name, value] : knobs->items())
    {
        if(!value.is_string() && !value.is_boolean() && !value.is_number_integer())
        {
            throw malformed("gives knob '" + name + "' the value " + value.dump()
                            + ", which is not a string, an integer or a bool");
        }
    }
    auto facts = std::make_shared<ArtifactFacts>();
    facts->symbol = symbol->get<std::string>();
    facts->target = target->get<std::string>();
    facts->knobs = *knobs;
    facts->knobKey = facts->knobs.dump();
    const std::lock_guard<std::mutex> lock(j.mutex);
    return j.facts.emplace(text, std::move(facts)).first->second;
}

/// @p values without the `jitkc_*` fields, as a JSON object like an artifact's `knobs`. No
/// descriptor knob carries that prefix, so the knob vector loses nothing.
nlohmann::json metadataKnobs(const std::map<std::string, MetadataValue>& values)
{
    nlohmann::json knobs = nlohmann::json::object();
    for(const auto& [name, value] : values)
    {
        if(isReserved(name))
        {
            continue;
        }
        std::visit([&knobs, &key = name](const auto& v) { knobs[key] = v; }, value);
    }
    return knobs;
}

JitkcEntry resolveEntry(const KernelDefinition& kernel)
{
    JitkcEntry entry;
    entry.source = hipdnn_plugin_sdk::ingestor::singleLaunchSource(kernel);
    const std::string* relative = nullptr;
    if(entry.source != nullptr && entry.source->kind == KernelSourceKind::JITKC)
    {
        relative = &entry.source->sourceFile;
    }
    else if(entry.source != nullptr && entry.source->kind == KernelSourceKind::KPACK)
    {
        relative = nonEmptyString(kernel, DESCRIPTOR_FIELD);
    }
    if(relative == nullptr)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    label(kernel)
                                        + " is neither a single-launch 'jitkc' kernel nor a "
                                          "'kpack' kernel naming a jitkc descriptor in "
                                        + DESCRIPTOR_FIELD);
    }
    std::tie(entry.descriptor, entry.descriptorPath) = loadDescriptor(kernel, *relative);
    entry.artifactJson = nonEmptyString(kernel, ARTIFACT_FIELD);
    if(entry.artifactJson != nullptr)
    {
        entry.artifact = artifactFacts(kernel, *entry.artifactJson);
        entry.knobKey = entry.artifact->knobKey;
    }
    else
    {
        entry.knobKey = metadataKnobs(kernel.metadata).dump();
    }
    return entry;
}

/// Runs prebuilt on the device processor @p processor: a `kpack` object compiled for it, or for
/// a generic target with it as a member (the plugin SDK's generic-targets table). A generic
/// object runs on every member as it is; it is never recompiled for the member.
bool isPrebuiltEligible(const JitkcEntry& entry, const std::string& processor)
{
    return entry.source->kind == KernelSourceKind::KPACK && entry.artifact != nullptr
           && (entry.artifact->target == processor
               || hipdnn_plugin_sdk::genericTargetContains(entry.artifact->target, processor));
}

/// The target the entry's instance was declared for, on @p context's device: every compile,
/// compile key and argument check of the entry uses it, so an instance is compiled for exactly
/// the target it declares.
/// 1. A prebuilt-eligible entry: its artifact's target (the processor, or the generic target
///    its object was compiled for).
/// 2. Otherwise a UKD with `jitkc_target`: that target, when it is the device's processor or a
///    generic target with it as a member.
/// 3. Otherwise the device's processor.
/// @throws HipdnnPluginException NOT_APPLICABLE when the UKD's `jitkc_target` is neither the
///         device's processor nor a generic target containing it: the device cannot run what it
///         names, so the entry is declined, never compiled.
std::string instanceTarget(const JitkcEntry& entry,
                           const KernelDefinition& kernel,
                           const MatchContext& context)
{
    std::string processor = deviceJitkcTarget(context);
    if(isPrebuiltEligible(entry, processor))
    {
        return entry.artifact->target;
    }
    if(const std::string* declared = nonEmptyString(kernel, TARGET_FIELD))
    {
        if(*declared != processor
           && !hipdnn_plugin_sdk::genericTargetContains(*declared, processor))
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                        label(kernel) + ": its " + TARGET_FIELD + " '" + *declared
                                            + "' is neither this device's processor '" + processor
                                            + "' nor a generic target containing it");
        }
        return *declared;
    }
    return processor;
}

std::string compileKey(const JitkcEntry& entry, const std::string& target, const char* fusionJson)
{
    return entry.descriptorPath + "|" + entry.knobKey + "|" + target + "|"
           + (fusionJson != nullptr ? fusionJson : UNFUSED);
}

/// The knob names @p descriptor declares (its schema's `knobs`), in descriptor order.
std::vector<std::string> declaredKnobs(const jitkcKernel_t& descriptor)
{
    const char* schemaText = jitkcKernelSchemaJson(&descriptor);
    const nlohmann::json schema
        = nlohmann::json::parse(schemaText != nullptr ? schemaText : "", nullptr, false);
    std::vector<std::string> names;
    if(schema.is_discarded() || !schema.contains("knobs") || !schema["knobs"].is_array())
    {
        return names;
    }
    for(const auto& knob : schema["knobs"])
    {
        const auto name = knob.find("name");
        if(name != knob.end() && name->is_string())
        {
            names.push_back(name->get<std::string>());
        }
    }
    return names;
}

/// Sets every knob of @p values (a JSON object, name -> value) on @p raw. @p origin names
/// where the values come from in a refusal ("metadata field", "jitkc_artifact knob").
/// @throws HipdnnPluginException INVALID_VALUE, naming the kernel and the field, when a name is
///         not a knob @p descriptor declares, a value is not a string, an integer or a bool, or
///         jitkc refuses the value (any non-success status, with its diagnostic). Nothing is
///         skipped: a field left unset would compile the descriptor's default, another kernel
///         than the one the UKD claims.
void setKnobs(jitkcKnobs_t* raw,
              const KernelDefinition& kernel,
              const jitkcKernel_t& descriptor,
              const nlohmann::json& values,
              const std::string& origin)
{
    const std::vector<std::string> declared
        = values.empty() ? std::vector<std::string>{} : declaredKnobs(descriptor);
    for(const auto& item : values.items())
    {
        const std::string& name = item.key();
        const nlohmann::json& value = item.value();
        const auto refuse = [&](const std::string& why) {
            std::string message = label(kernel);
            message.append(": ").append(origin).append(" '").append(name).append("' ").append(why);
            return HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE, message);
        };
        if(std::find(declared.begin(), declared.end(), name) == declared.end())
        {
            std::string list;
            for(const auto& knob : declared)
            {
                list += (list.empty() ? "" : ", ") + knob;
            }
            throw refuse("is not a knob of jitkc descriptor '"
                         + std::string(jitkcKernelName(&descriptor)) + "', which declares "
                         + (list.empty() ? std::string("none") : list));
        }
        jitkcDiag_t* diag = nullptr;
        jitkcStatus_t status = JITKC_STATUS_SUCCESS;
        if(value.is_string())
        {
            status = jitkcKnobsSetEnum(
                raw, name.c_str(), value.get_ref<const std::string&>().c_str(), &diag);
        }
        else if(value.is_boolean())
        {
            status = jitkcKnobsSetBool(raw, name.c_str(), value.get<bool>() ? 1 : 0, &diag);
        }
        else if(value.is_number_integer()
                && (!value.is_number_unsigned()
                    || value.get<uint64_t>()
                           <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())))
        {
            status = jitkcKnobsSetInt(raw, name.c_str(), value.get<int64_t>(), &diag);
        }
        else
        {
            throw refuse("has the value " + value.dump()
                         + ", which is not a string, a 64-bit integer or a bool");
        }
        const std::string message = takeDiag(diag);
        if(status != JITKC_STATUS_SUCCESS)
        {
            throw refuse("is refused by jitkc (" + std::string(jitkcStatusString(status))
                         + "): " + message);
        }
    }
}

/// The knob vector: the artifact's `knobs` when the UKD carries one, else the UKD's metadata
/// without the `jitkc_*` fields. Either way every non-reserved metadata field must be a knob
/// the descriptor declares, with a value it accepts (setKnobs).
std::unique_ptr<jitkcKnobs_t, KnobsDeleter> knobsFor(const JitkcEntry& entry,
                                                     const KernelDefinition& kernel)
{
    const auto create = [&] {
        jitkcKnobs_t* raw = nullptr;
        if(jitkcKnobsCreate(entry.descriptor.get(), &raw) != JITKC_STATUS_SUCCESS || raw == nullptr)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                        label(kernel) + ": jitkc could not create a knob vector");
        }
        return std::unique_ptr<jitkcKnobs_t, KnobsDeleter>(raw);
    };
    auto knobs = create();
    const nlohmann::json metadata = metadataKnobs(kernel.metadata);
    if(entry.artifact != nullptr)
    {
        setKnobs(
            knobs.get(), kernel, *entry.descriptor, entry.artifact->knobs, "jitkc_artifact knob");
        // The metadata is not compiled, but it is what the engine matches on: it must name
        // knobs too, never a field the shipped object ignores.
        const auto checked = create();
        setKnobs(checked.get(), kernel, *entry.descriptor, metadata, "metadata field");
        return knobs;
    }
    setKnobs(knobs.get(), kernel, *entry.descriptor, metadata, "metadata field");
    return knobs;
}

/// JIT-compiles the entry's knob vector with @p fusionJson and loads it.
JitkcLoadedKernel compileEntry(const MatchContext& context,
                               const KernelDefinition& kernel,
                               const JitkcEntry& entry,
                               const std::string& target,
                               const char* fusionJson)
{
    const std::string name = label(kernel);
    const std::string key = compileKey(entry, target, fusionJson);
    // The entry's own knobs first, before any memoized compile of its key: a field that is not a
    // declared knob, a value of another type or outside its domain declines this candidate
    // (logged), not a broken plan. Not remembered under the key: another entry with the same key
    // (a prebuilt one whose metadata differs) has its own fields.
    std::unique_ptr<jitkcKnobs_t, KnobsDeleter> knobs;
    try
    {
        knobs = knobsFor(entry, kernel);
    }
    catch(const HipdnnPluginException& e)
    {
        HIPDNN_PLUGIN_LOG_WARN("jitkc JIT for " << name << " on " << target
                                                << " refused; kernel skipped: " << e.what());
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                    "jitkc JIT for " + name + " on " + target + ": " + e.what());
    }
    std::shared_ptr<const jitkcArtifact_t> artifact;
    {
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.artifacts.find(key);
        if(it != j.artifacts.end())
        {
            artifact = it->second;
        }
    }
    if(!artifact)
    {
        // A compile failure declines this kernel for this key only: logged once, remembered
        // (checkJitkcMatch skips an unfused key from then on), and thrown with a status the plan
        // builder treats as "this candidate does not build" (it moves to the next one)
        // rather than a malformed descriptor. A fused failure leaves the unfused key, and
        // the prebuilt path, untouched.
        const auto decline = [&](const std::string& why) {
            {
                auto& j = jit();
                const std::lock_guard<std::mutex> lock(j.mutex);
                j.failed.emplace(key, why);
            }
            HIPDNN_PLUGIN_LOG_WARN("jitkc JIT for " << name << " on " << target
                                                    << " failed; kernel skipped: " << why);
            return HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                         "jitkc JIT for " + name + " on " + target + ": " + why);
        };
        {
            auto& j = jit();
            const std::lock_guard<std::mutex> lock(j.mutex);
            const auto it = j.failed.find(key);
            if(it != j.failed.end())
            {
                throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                            "jitkc JIT for " + name + " on " + target
                                                + " failed earlier: " + it->second);
            }
        }
        const std::string workerEnv = currentWorkerPathEnv();
        const auto ctx = contextForWorkerEnv(workerEnv);
        const jitkcCompileOptions_t options{sizeof(jitkcCompileOptions_t), 0, fusionJson, 0};
        jitkcArtifact_t* raw = nullptr;
        jitkcDiag_t* diag = nullptr;
        const auto start = std::chrono::steady_clock::now();
        if(const jitkcStatus_t s = jitkcCompile(ctx.get(),
                                                entry.descriptor.get(),
                                                knobs.get(),
                                                target.c_str(),
                                                &options,
                                                &raw,
                                                &diag);
           s != JITKC_STATUS_SUCCESS)
        {
            const jitkcFailure_t failure = jitkcDiagFailure(diag);
            const bool cached = jitkcDiagCached(diag) != 0;
            const std::string message = takeDiag(diag);
            if(s == JITKC_STATUS_PARSE_ERROR || s == JITKC_STATUS_INVALID_ARGUMENT)
            {
                // The descriptor or kernel file is malformed: the author's mistake stops the build.
                throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                            "jitkc JIT for " + name + " on " + target + ": "
                                                + message);
            }
            if(failure == JITKC_FAILURE_SPAWN)
            {
                // Worker-level failure, not a kernel-specific compile failure: memoize against
                // this worker configuration so checkJitkcMatch() declines subsequent JIT queries
                // without poisoning this compile key if JITKC_WORKER_PATH later changes.
                const std::string why = std::string(jitkcStatusString(s)) + " ("
                                        + jitkcFailureString(failure) + ")"
                                        + (cached ? " [remembered failure]" : "") + ": " + message;
                {
                    auto& j = jit();
                    const std::lock_guard<std::mutex> lock(j.mutex);
                    j.workerAvailability.insert_or_assign(workerEnv,
                                                          message.empty() ? why : message);
                }
                HIPDNN_PLUGIN_LOG_WARN("jitkc JIT for " << name << " on " << target
                                                        << " failed; kernel skipped: " << why);
                throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                            "jitkc JIT for " + name + " on " + target + ": " + why);
            }
            throw decline(std::string(jitkcStatusString(s))
                          + (failure != JITKC_FAILURE_NONE
                                 ? std::string(" (") + jitkcFailureString(failure) + ")"
                                 : std::string())
                          + (cached ? " [remembered failure]" : "") + ": " + message);
        }
        artifact = std::shared_ptr<const jitkcArtifact_t>(raw, ArtifactDeleter{});
        using Ms = std::chrono::duration<double, std::milli>;
        const double ms = Ms(std::chrono::steady_clock::now() - start).count();
        const std::string what = fusionJson != nullptr ? std::string(", fusion ") + fusionJson
                                                       : std::string(", unfused");
        HIPDNN_PLUGIN_LOG_INFO("jitkc JIT " << name << " on " << target << ": " << ms << " ms"
                                            << what);
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        j.artifacts.emplace(key, artifact);
        j.workerAvailability.insert_or_assign(workerEnv, std::string{});
    }
    const void* bytes = nullptr;
    size_t size = 0;
    jitkcArtifactCodeObject(artifact.get(), &bytes, &size);
    const std::vector<uint8_t> codeObject(static_cast<const uint8_t*>(bytes),
                                          static_cast<const uint8_t*>(bytes) + size);
    auto loaded = compilation::loadCodeObjectOnDevice(
        codeObject, jitkcArtifactSymbol(artifact.get()), context.deviceId, name);
    return JitkcLoadedKernel{
        artifact, IngestorKernelCode{std::move(loaded.program), std::move(loaded.kernel)}, false};
}

/// The shipped object of a prebuilt-eligible entry, with the artifact built over its bytes.
JitkcLoadedKernel loadPrebuilt(const MatchContext& context,
                               const KernelDefinition& kernel,
                               const JitkcEntry& entry,
                               const std::string& target)
{
    const KernelSource& source = *entry.source;
    const std::string name = label(kernel);
    const std::filesystem::path archive = resolveKpackLibrary(kernel, source, name);
    const std::string memoKey
        = hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId) + "|" + target;
    const auto& loader = prebuiltLoader();
    const std::string& deviceArch = context.deviceProperties.gcnArchName;

    std::shared_ptr<const jitkcArtifact_t> artifact;
    {
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.prebuilt.find(memoKey);
        if(it != j.prebuilt.end())
        {
            artifact = it->second;
        }
    }

    std::unique_ptr<compilation::ICompiledProgram> program;
    if(artifact)
    {
        program = loader.load(archive,
                              source.tocKey,
                              deviceArch,
                              context.deviceId,
                              source.symbol,
                              source.sha256,
                              name);
    }
    else
    {
        // The launch metadata is built over the code object's verified bytes; load() then
        // maps the same archive entry, verified against the same sha256. That is a second
        // read on a kernel's first load only: the artifact is memoized below.
        // A failed read answers as load() does: a digest mismatch indicts the descriptor
        // (INVALID_VALUE), any other stage the environment (INTERNAL_ERROR).
        const compilation::KpackCodeObject codeObject = [&] {
            std::string matched;
            try
            {
                return compilation::readVerifiedKpackCodeObject(
                    archive.string(), source.tocKey, deviceArch, source.sha256, matched);
            }
            catch(const compilation::KpackModuleLoadFailure& failure)
            {
                throw HipdnnPluginException(failure.stage()
                                                    == compilation::KpackLoadStage::DIGEST_MISMATCH
                                                ? HIPDNN_PLUGIN_STATUS_INVALID_VALUE
                                                : HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                            "prebuilt jitkc kernel " + name + ", symbol '"
                                                + source.symbol + "': " + failure.what());
            }
        }();
        auto loadedProgram = loader.load(archive,
                                         source.tocKey,
                                         deviceArch,
                                         context.deviceId,
                                         source.symbol,
                                         source.sha256,
                                         name);
        const auto refuse = [&](const std::string& why) {
            return HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                         "prebuilt jitkc kernel " + name + ": " + why);
        };
        jitkcArtifact_t* raw = nullptr;
        jitkcDiag_t* diag = nullptr;
        if(jitkcArtifactLoad(
               codeObject.data(), codeObject.size(), entry.artifactJson->c_str(), &raw, &diag)
           != JITKC_STATUS_SUCCESS)
        {
            throw refuse("its jitkc_artifact does not load: " + takeDiag(diag));
        }
        std::shared_ptr<const jitkcArtifact_t> candidate(raw, ArtifactDeleter{});
        const std::string symbol = jitkcArtifactSymbol(candidate.get());
        if(symbol != source.symbol)
        {
            throw refuse("its jitkc_artifact names symbol '" + symbol + "', but the UKD's is '"
                         + source.symbol + "'");
        }
        // The artifact's target needs no check here: only an entry whose artifact targets
        // this device's processor, or a generic target with it as a member, is
        // prebuilt-eligible, and eligibility is what routed it here.

        // `signature` was read from the object by the packer, so this ties the launch
        // metadata to the bytes it launches.
        if(!hasArgumentLayout(*candidate, source.signature))
        {
            throw refuse("its jitkc_artifact lays out the kernel arguments differently from "
                         "the object's signature "
                         + hipdnn_plugin_sdk::ingestor::describeKernelSignature(source.signature));
        }
        program = std::move(loadedProgram);
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        artifact = j.prebuilt.emplace(memoKey, std::move(candidate)).first->second;
    }

    auto runnable = program->getKernel(source.symbol);
    return JitkcLoadedKernel{
        std::move(artifact),
        IngestorKernelCode{
            loader,
            KpackSource{archive,
                        source.tocKey,
                        source.symbol,
                        source.sha256,
                        name,
                        std::string(hipdnn_plugin_sdk::stripArchFeatures(deviceArch)),
                        deviceArch},
            context.deviceId,
            std::move(program),
            std::move(runnable)},
        true};
}

} // namespace

JitkcArgs makeJitkcArgs()
{
    jitkcArgs_t* raw = nullptr;
    jitkcArgsCreate(&raw);
    return JitkcArgs(raw);
}

std::string deviceJitkcTarget(const MatchContext& context)
{
    return std::string(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName));
}

void resetJitkcPrebuiltCaches()
{
    prebuiltModuleCache().clear();
    auto& j = jit();
    const std::lock_guard<std::mutex> lock(j.mutex);
    j.prebuilt.clear();
}

std::string computeJitkcCompileKey(const KernelDefinition& kernel,
                                   const std::string& target,
                                   const char* fusionJson)
{
    return compileKey(resolveEntry(kernel), target, fusionJson);
}

std::string jitkcWorkerUnavailableReason()
{
    const std::string workerEnv = currentWorkerPathEnv();
    auto& j = jit();
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.workerAvailability.find(workerEnv);
        if(it != j.workerAvailability.end())
        {
            return it->second;
        }
    }

    // Serialize probes separately from j.mutex so concurrent ApplicabilityPool threads do not
    // race to spawn duplicate workers while unfused prebuilt and descriptor lookups stay unblocked.
    const std::lock_guard<std::mutex> probeLock(j.probeMutex);
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.workerAvailability.find(workerEnv);
        if(it != j.workerAvailability.end())
        {
            return it->second;
        }
    }

    const auto ctx = contextForWorkerEnv(workerEnv);
    jitkcDiag_t* diag = nullptr;
    std::string reason;
    if(jitkcContextJitAvailable(ctx.get(), nullptr, &diag) != JITKC_STATUS_SUCCESS)
    {
        reason = takeDiag(diag);
        if(reason.empty())
        {
            reason = "jitkc: compile worker unavailable";
        }
    }
    else
    {
        jitkcDiagDestroy(diag);
    }

    const std::lock_guard<std::mutex> lock(j.mutex);
    j.workerAvailability.insert_or_assign(workerEnv, reason);
    return reason;
}

std::string checkJitkcMatch(const MatchContext& context,
                            const KernelDefinition& kernel,
                            const jitkcArgs_t& problem,
                            bool requiresJit)
{
    const JitkcEntry entry = resolveEntry(kernel);
    const bool prebuilt = isPrebuiltEligible(entry, deviceJitkcTarget(context));
    std::string target;
    try
    {
        target = instanceTarget(entry, kernel, context);
    }
    catch(const HipdnnPluginException& e)
    {
        return e.what();
    }
    const bool needsJit = requiresJit || !prebuilt;
    if(!requiresJit && !prebuilt)
    {
        // A knob vector whose unfused JIT compile failed in this process is skipped: the
        // engine declines it instead of failing (and recompiling) at every plan build. A
        // prebuilt entry needs no compile for an unfused plan, so no failure declines it.
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.failed.find(compileKey(entry, target, nullptr));
        if(it != j.failed.end())
        {
            return "jitkc: an earlier JIT compile of this kernel failed in this process: "
                   + it->second;
        }
    }
    std::unique_ptr<jitkcKnobs_t, KnobsDeleter> knobs;
    try
    {
        knobs = knobsFor(entry, kernel);
    }
    catch(const HipdnnPluginException& e)
    {
        // The UKD's knobs are wrong whatever the problem: declined, and logged once per
        // message so the catalog error is visible without flooding the log.
        bool first = false;
        {
            auto& j = jit();
            const std::lock_guard<std::mutex> lock(j.mutex);
            first = j.refusedKnobs.insert(e.what()).second;
        }
        if(first)
        {
            HIPDNN_PLUGIN_LOG_WARN("jitkc: kernel declined: " << e.what());
        }
        return e.what();
    }
    jitkcDiag_t* diag = nullptr;
    if(jitkcKernelCheckArgs(entry.descriptor.get(), knobs.get(), target.c_str(), &problem, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        return takeDiag(diag);
    }
    if(needsJit)
    {
        if(std::string unavailable = jitkcWorkerUnavailableReason(); !unavailable.empty())
        {
            // HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1 (set on the jitkc integration lanes): a missing
            // or unrunnable worker is a broken install, not a graph this kernel does not serve. The
            // kernel matches, and the plan build's compile fails with the worker's diagnostic, so
            // the case fails instead of being declined (which a lane reports as a skip).
            if(hipdnn_data_sdk::utilities::getSecureEnv("HIPKERNELPROVIDER_JITKC_REQUIRE_JIT")
               == "1")
            {
                HIPDNN_PLUGIN_LOG_ERROR(
                    "jitkc: no compile worker (HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1, "
                    "so the plan build fails instead of declining): "
                    << unavailable);
                return {};
            }
            return unavailable;
        }
    }
    return {};
}

namespace
{

/// The descriptor's integer scalar params (`i8`..`i64`, `u8`..`u64`), in descriptor order: the
/// problem values its param facts, applicability and launch formulas can read.
std::vector<std::string> integerParams(const jitkcKernel_t& descriptor)
{
    const char* schemaText = jitkcKernelSchemaJson(&descriptor);
    const nlohmann::json schema
        = nlohmann::json::parse(schemaText != nullptr ? schemaText : "", nullptr, false);
    std::vector<std::string> names;
    if(schema.is_discarded() || !schema.contains("params") || !schema["params"].is_array())
    {
        return names;
    }
    for(const auto& param : schema["params"])
    {
        const auto name = param.find("name");
        const auto type = param.find("type");
        if(name == param.end() || !name->is_string() || type == param.end() || !type->is_string())
        {
            continue;
        }
        const auto& t = type->get_ref<const std::string&>();
        if(t.size() >= 2 && (t[0] == 'i' || t[0] == 'u')
           && (t.substr(1) == "8" || t.substr(1) == "16" || t.substr(1) == "32"
               || t.substr(1) == "64"))
        {
            names.push_back(name->get<std::string>());
        }
    }
    return names;
}

} // namespace

int64_t jitkcSpecificity(const MatchContext& context, const KernelDefinition& kernel)
{
    const JitkcEntry entry = resolveEntry(kernel);
    const std::string target = instanceTarget(entry, kernel, context);
    const std::string key = entry.descriptorPath + "|" + entry.knobKey + "|" + target;
    auto& j = jit();
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.specificity.find(key);
        if(it != j.specificity.end())
        {
            return it->second;
        }
    }
    const auto knobs = knobsFor(entry, kernel);
    const auto params = integerParams(*entry.descriptor);
    int64_t declined = 0;
    for(int64_t point = 0; point < JITKC_SPECIFICITY_LATTICE; ++point)
    {
        const auto args = makeJitkcArgs();
        for(size_t index = 0; index < params.size(); ++index)
        {
            const auto stride = static_cast<int64_t>(2 * index + 1);
            jitkcArgsSetInt(args.get(),
                            params[index].c_str(),
                            1 + (point * stride) % JITKC_SPECIFICITY_LATTICE);
        }
        jitkcDiag_t* diag = nullptr;
        if(jitkcKernelCheckArgs(
               entry.descriptor.get(), knobs.get(), target.c_str(), args.get(), &diag)
           != JITKC_STATUS_SUCCESS)
        {
            ++declined;
        }
        jitkcDiagDestroy(diag);
    }
    const std::lock_guard<std::mutex> lock(j.mutex);
    return j.specificity.emplace(key, declined).first->second;
}

bool isJitkcShippedFor(const MatchContext& context, const KernelDefinition& kernel)
{
    return isPrebuiltEligible(resolveEntry(kernel), deviceJitkcTarget(context));
}

std::string jitkcInstanceTarget(const MatchContext& context, const KernelDefinition& kernel)
{
    return instanceTarget(resolveEntry(kernel), kernel, context);
}

bool isJitkcProcessorSpecificFor(const MatchContext& context, const KernelDefinition& kernel)
{
    return jitkcInstanceTarget(context, kernel) == deviceJitkcTarget(context);
}

double jitkcInstanceRankScore(int64_t specificity,
                              double tieBreak,
                              bool processorSpecific,
                              bool shipped)
{
    // log1p of a finite magnitude stays below 710, so the folded tie-break stays inside
    // [1/8, 7/8), and the two bonuses (2^-35 and 2^-36, far above the ulp at a specificity of
    // JITKC_SPECIFICITY_LATTICE; together below 2^-34) never carry it to the next specificity.
    // The processor bonus exceeds the shipped one, so a processor-specific entry ranks before
    // a generic-target one of the same tie-break whether or not either is shipped.
    constexpr double SPAN = 2048.0;
    constexpr double SHIPPED_BONUS = 1.0 / 68719476736.0; // 2^-36
    constexpr double PROCESSOR_BONUS = 2.0 * SHIPPED_BONUS;
    double folded = 0.125;
    if(std::isfinite(tieBreak))
    {
        folded = 0.5 + std::copysign(std::log1p(std::fabs(tieBreak)), tieBreak) / SPAN;
    }
    else if(tieBreak > 0.0)
    {
        folded = 0.875 - 4.0 * SHIPPED_BONUS;
    }
    return static_cast<double>(specificity) + folded + (processorSpecific ? PROCESSOR_BONUS : 0.0)
           + (shipped ? SHIPPED_BONUS : 0.0);
}

JitkcLoadedKernel loadJitkcKernel(const MatchContext& context,
                                  const KernelDefinition& kernel,
                                  const char* fusionJson)
{
    const JitkcEntry entry = resolveEntry(kernel);
    // A fused plan of a prebuilt generic entry compiles for the generic target too.
    const std::string target = instanceTarget(entry, kernel, context);
    if(fusionJson == nullptr && isPrebuiltEligible(entry, deviceJitkcTarget(context)))
    {
        return loadPrebuilt(context, kernel, entry, target);
    }
    return compileEntry(context, kernel, entry, target, fusionJson);
}

bool hasArgumentLayout(const jitkcArtifact_t& artifact,
                       const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature)
{
    size_t count = 0;
    jitkcArtifactArgOffsets(&artifact, nullptr, 0, &count);
    std::vector<uint32_t> offsets(count);
    jitkcArtifactArgOffsets(&artifact, offsets.data(), offsets.size(), &count);
    if(count != signature.size())
    {
        return false;
    }
    uint32_t offset = 0;
    for(size_t i = 0; i < count; ++i)
    {
        // The SDK accepts any size; a zero-size argument occupies no kernel argument, so it is
        // no layout of this artifact (and has no alignment).
        if(signature[i].size == 0)
        {
            return false;
        }
        const uint32_t alignment = std::min<uint32_t>(signature[i].size, 8);
        offset = (offset + alignment - 1) / alignment * alignment;
        if(offsets[i] != offset)
        {
            return false;
        }
        offset += signature[i].size;
    }
    return true;
}

std::optional<IngestorKernelCode> compileJitkcForSignature(
    const MatchContext& context,
    const KernelDefinition& kernel,
    const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature)
{
    const auto* source = hipdnn_plugin_sdk::ingestor::singleLaunchSource(kernel);
    if(source == nullptr || source->kind != KernelSourceKind::JITKC)
    {
        return std::nullopt;
    }
    // Declines (NOT_APPLICABLE) on a failed compile; see loadJitkcKernel.
    auto loaded = loadJitkcKernel(context, kernel, nullptr);
    if(!hasArgumentLayout(*loaded.artifact, signature))
    {
        throw HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            label(kernel)
                + ": the jitkc kernel's arguments are not laid out as the pack's prebuilt "
                  "kernel's");
    }
    return std::move(loaded.code);
}

void applyJitkcLaunchDims(IngestorKernelCode& code,
                          const jitkcArtifact_t& artifact,
                          const jitkcArgs_t& args)
{
    std::array<uint32_t, 3> grid = {1, 1, 1};
    std::array<uint32_t, 3> block = {1, 1, 1};
    uint32_t lds = 0;
    jitkcDiag_t* diag = nullptr;
    if(jitkcArtifactLaunchDims(&artifact, &args, grid.data(), block.data(), &lds, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    "jitkc launch geometry: " + takeDiag(diag));
    }
    code.setGridSize(grid[0], grid[1], grid[2]);
    code.setBlockSize(block[0], block[1], block[2]);
    code.setSharedMemBytes(lds);
}

void launchJitkc(const IngestorKernelCode& code,
                 const jitkcArtifact_t& artifact,
                 const jitkcArgs_t& args,
                 hipStream_t stream)
{
    size_t size = 0;
    jitkcArtifactPackKernargs(&artifact, &args, nullptr, 0, &size, nullptr);
    std::vector<uint8_t> buffer(size);
    jitkcDiag_t* diag = nullptr;
    if(jitkcArtifactPackKernargs(&artifact, &args, buffer.data(), buffer.size(), &size, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    "jitkc kernel arguments: " + takeDiag(diag));
    }
    size_t count = 0;
    jitkcArtifactArgOffsets(&artifact, nullptr, 0, &count);
    std::vector<uint32_t> offsets(count);
    jitkcArtifactArgOffsets(&artifact, offsets.data(), offsets.size(), &count);
    // hipModuleLaunchKernel's kernelParams: one pointer per argument, into the packed block.
    std::vector<void*> params(count);
    for(size_t i = 0; i < count; ++i)
    {
        params[i] = buffer.data() + offsets[i];
    }
    code.kernelForStream(stream).launchWithParams(stream, params.data());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
