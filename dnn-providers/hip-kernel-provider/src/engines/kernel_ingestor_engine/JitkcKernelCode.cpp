// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>

#include "compilation/CodeObjectLoad.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModule.hpp"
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

/// A comparison of a conjunct `P op X`.
enum class ParamComparison
{
    EQ,
    NE,
    LT,
    LE,
    GT,
    GE
};

/// The conjuncts `P op X` of a descriptor's applicability that compare an integer param P with an
/// integer literal, knob or let X (op one of == != < <= > >=; `X op P` is stored turned
/// around), and the descriptor's integer knobs with their defaults.
struct ParamBoundForms
{
    struct Form
    {
        std::string param;
        ParamComparison op = ParamComparison::EQ;
        std::string rhs;
        std::optional<int64_t> literal;
        /// The params and the other names (lets) the whole applicability entry reads: jitkc
        /// skips an entry that names a param the args leave out, so the form applies only when
        /// every one of these is known.
        std::vector<std::string> entryParams;
        std::vector<std::string> entryNames;
    };
    std::vector<Form> forms;
    std::unordered_map<std::string, std::optional<int64_t>> intKnobs; ///< name -> default
};

/// One knob vector's bounds on the params: each form whose X has an integer value for it.
struct ParamBound
{
    std::string param;
    ParamComparison op = ParamComparison::EQ;
    int64_t value = 0;
    /// Every param the form's applicability entry reads; the bound applies when all are known.
    std::vector<std::string> entryParams;
};

/// The provider's compile worker pool size when JITKC_WORKER_POOL does not set one: half the
/// hardware threads (the application keeps the rest), at least jitkc's default of 2, at most 8
/// (a worker holds about 120 MB resident on conv kernels; 8 bound the pool near 1 GB).
uint32_t defaultWorkerPoolSize()
{
    const unsigned threads = std::thread::hardware_concurrency();
    return static_cast<uint32_t>(std::clamp(threads / 2u, 2u, 8u));
}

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
    /// Signalled when a compile in `inflight` ends.
    std::condition_variable compiled;
    /// Compile keys being compiled now: a thread that needs one waits for it instead of
    /// compiling it again (concurrent candidates share auxiliary kernels).
    std::set<std::string> inflight;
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
    /// The descriptor path a (UKD origin, tree root, authored path) resolved to: the tree
    /// checks walk the filesystem, so each distinct triple is resolved once.
    std::unordered_map<std::string, std::string> descriptorPaths;
    /// The param bound forms of each descriptor's applicability, by path.
    std::unordered_map<std::string, std::shared_ptr<const ParamBoundForms>> boundForms;
    /// The bounds of each (descriptor, knob vector, target), resolved once.
    std::unordered_map<std::string, std::shared_ptr<const std::vector<ParamBound>>> bounds;

    Jit()
    {
        // jitkc keeps no disk cache of its own; the provider persists JIT artifacts under hipDNN's
        // cache root (persistent JIT cache, below). Compiles always run in a supervised
        // jitkc-worker process located by jitkc's worker search order (JITKC_WORKER_PATH, else
        // beside this module, beside the executable, or in JITKC_INSTALL_WORKER_DIR); without
        // one, JIT kernels decline (FOUNDATION 4.2).
        jitkcSetLogCallback(jitkcLog, nullptr);
        defaultContext = createContext();
        contextsByWorkerEnv.emplace(currentWorkerPathEnv(), defaultContext);
    }

    static std::shared_ptr<jitkcContext_t> createContext()
    {
        jitkcContextOptions_t options{};
        options.structSize = sizeof(jitkcContextOptions_t);
        options.workerPoolSize = defaultWorkerPoolSize();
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

/// The JIT path's loaded modules, by (compile key, device ordinal): each JIT code object is
/// loaded once per device per process, and every plan built from it shares the module. The
/// cache holds its modules until resetJitkcJitCachesForTesting() or process teardown, so a
/// plan's destruction unloads nothing.
struct JitModules
{
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const compilation::KpackModule>> modules;
};

JitModules& jitModules()
{
    static JitModules s_modules;
    return s_modules;
}

/// The module holding @p artifact's code object on @p deviceOrdinal, loaded on first use.
std::shared_ptr<const compilation::KpackModule> jitModule(const std::string& compileKey,
                                                          const jitkcArtifact_t& artifact,
                                                          int deviceOrdinal,
                                                          const std::string& name)
{
    const std::string key = compileKey + "|device " + std::to_string(deviceOrdinal);
    auto& m = jitModules();
    const std::lock_guard<std::mutex> lock(m.mutex);
    const auto it = m.modules.find(key);
    if(it != m.modules.end())
    {
        return it->second;
    }
    const void* bytes = nullptr;
    size_t size = 0;
    jitkcArtifactCodeObject(&artifact, &bytes, &size);
    const std::vector<uint8_t> codeObject(static_cast<const uint8_t*>(bytes),
                                          static_cast<const uint8_t*>(bytes) + size);
    auto module = compilation::loadModuleOnDevice(codeObject, deviceOrdinal, name);
    m.modules.emplace(key, module);
    return module;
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
    /// The `jitkc` source's own `knobs` when the UKD carries no artifact and they are
    /// non-empty; null otherwise.
    const std::map<std::string, MetadataValue>* explicitKnobs = nullptr;
    std::string knobKey;
};

/// The jitkc descriptor at @p relative, resolved inside the descriptor tree the UKD was
/// loaded from by the rule the kpack adapter applies to its archive (no escape, no link).
std::pair<std::shared_ptr<jitkcKernel_t>, std::string>
    loadDescriptor(const KernelDefinition& kernel, const std::string& relative)
{
    auto& j = jit();
    std::string pathKey = kernel.originDirectory.string();
    pathKey.append(1, '\0').append(kernel.treeRoot.string()).append(1, '\0').append(relative);
    std::string key;
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto known = j.descriptorPaths.find(pathKey);
        if(known != j.descriptorPaths.end())
        {
            key = known->second;
        }
    }
    if(key.empty())
    {
        // A refusal throws here and is not remembered: it is asked again, and refused again.
        const auto path
            = resolveInsideDescriptorTree(kernel,
                                          relative,
                                          label(kernel) + ": jitkc descriptor '" + relative + "'",
                                          "descriptor");
        // jitkc's C API takes UTF-8 paths; path::string() would be the ANSI code page on Windows.
        const auto utf8 = path.u8string(); // std::string before C++20, std::u8string from C++20
        key.assign(utf8.begin(), utf8.end());
        const std::lock_guard<std::mutex> lock(j.mutex);
        j.descriptorPaths.emplace(std::move(pathKey), key);
    }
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

/// @p values without the `jitkc_*` fields, dumped as artifactFacts() dumps an artifact's
/// `knobs`. No descriptor knob carries that prefix, so an explicit knob vector loses nothing.
std::string knobKeyOf(const std::map<std::string, MetadataValue>& values)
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
    return knobs.dump();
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
    else if(entry.source->kind == KernelSourceKind::JITKC && !entry.source->knobs.empty())
    {
        entry.explicitKnobs = &entry.source->knobs;
        entry.knobKey = knobKeyOf(*entry.explicitKnobs);
    }
    else
    {
        entry.knobKey = knobKeyOf(kernel.metadata);
    }
    return entry;
}

/// Runs prebuilt on @p target: a `kpack` object compiled for this target's processor (the
/// loader checks the device's features against the code object's).
bool isPrebuiltEligible(const JitkcEntry& entry, const std::string& target)
{
    return entry.source->kind == KernelSourceKind::KPACK && entry.artifact != nullptr
           && entry.artifact->target == hipdnn_plugin_sdk::stripArchFeatures(target);
}

std::string compileKey(const JitkcEntry& entry, const std::string& target, const char* fusionJson)
{
    return entry.descriptorPath + "|" + entry.knobKey + "|" + target + "|"
           + (fusionJson != nullptr ? fusionJson : UNFUSED);
}

/// Sets one knob; a value outside a knob's domain throws. A name the descriptor does not
/// declare throws when @p strict (an explicit knob vector); otherwise it is not a knob (a
/// graph-matching fact a KMD may add) and is skipped.
template <typename SetFn>
void setKnob(const KernelDefinition& kernel, bool strict, SetFn&& set)
{
    jitkcDiag_t* diag = nullptr;
    const jitkcStatus_t s = std::forward<SetFn>(set)(&diag);
    const std::string message = takeDiag(diag);
    if(s == JITKC_STATUS_UNSUPPORTED || (strict && s != JITKC_STATUS_SUCCESS))
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    label(kernel) + ": " + message);
    }
}

/// Sets every knob of @p values on @p raw. When @p strict (an explicit knob vector), every
/// name must be a knob of the descriptor and every value a boolean, an integer or a string.
/// Otherwise (the UKD's metadata) the `jitkc_*` fields, names the descriptor does not declare
/// and values of another type are skipped.
void setKnobValues(jitkcKnobs_t* raw,
                   const KernelDefinition& kernel,
                   const std::map<std::string, MetadataValue>& values,
                   bool strict)
{
    for(const auto& field : values)
    {
        const std::string& name = field.first;
        const auto& value = field.second;
        if(isReserved(name) && !strict)
        {
            continue;
        }
        if(const auto* str = std::get_if<std::string>(&value))
        {
            setKnob(kernel, strict, [&](jitkcDiag_t** d) {
                return jitkcKnobsSetEnum(raw, name.c_str(), str->c_str(), d);
            });
        }
        else if(const auto* i = std::get_if<int64_t>(&value))
        {
            setKnob(kernel, strict, [&](jitkcDiag_t** d) {
                return jitkcKnobsSetInt(raw, name.c_str(), *i, d);
            });
        }
        else if(const auto* b = std::get_if<bool>(&value))
        {
            setKnob(kernel, strict, [&](jitkcDiag_t** d) {
                return jitkcKnobsSetBool(raw, name.c_str(), *b ? 1 : 0, d);
            });
        }
        else if(strict)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                        label(kernel) + ": knob '" + name
                                            + "' is not a boolean, an integer or a string");
        }
    }
}

/// The knob vector: the artifact's `knobs` when the UKD carries one, else the `jitkc`
/// source's own `knobs` when it names them (each one a knob of the descriptor), else the
/// UKD's metadata without the `jitkc_*` fields.
std::unique_ptr<jitkcKnobs_t, KnobsDeleter> knobsFor(const JitkcEntry& entry,
                                                     const KernelDefinition& kernel)
{
    jitkcKnobs_t* raw = nullptr;
    jitkcKnobsCreate(entry.descriptor.get(), &raw);
    std::unique_ptr<jitkcKnobs_t, KnobsDeleter> knobs(raw);
    if(entry.artifact != nullptr)
    {
        for(const auto& item : entry.artifact->knobs.items())
        {
            // Named references, not structured bindings: the lambdas below capture them.
            const std::string& name = item.key();
            const nlohmann::json& value = item.value();
            if(value.is_string())
            {
                const auto& text = value.get_ref<const std::string&>();
                setKnob(kernel, /*strict=*/false, [&](jitkcDiag_t** d) {
                    return jitkcKnobsSetEnum(raw, name.c_str(), text.c_str(), d);
                });
            }
            else if(value.is_boolean())
            {
                setKnob(kernel, /*strict=*/false, [&](jitkcDiag_t** d) {
                    return jitkcKnobsSetBool(raw, name.c_str(), value.get<bool>() ? 1 : 0, d);
                });
            }
            else if(value.is_number_integer())
            {
                setKnob(kernel, /*strict=*/false, [&](jitkcDiag_t** d) {
                    return jitkcKnobsSetInt(raw, name.c_str(), value.get<int64_t>(), d);
                });
            }
        }
        return knobs;
    }
    const bool strict = entry.explicitKnobs != nullptr;
    setKnobValues(raw, kernel, strict ? *entry.explicitKnobs : kernel.metadata, strict);
    return knobs;
}

/// Counters of the persistent JIT cache, for tests and logs.
struct DiskCacheCounters
{
    std::atomic<int64_t> compiles{0};
    std::atomic<int64_t> hits{0};
    std::atomic<int64_t> rejected{0};
};

DiskCacheCounters& diskCacheCounters()
{
    static DiskCacheCounters s_counters;
    return s_counters;
}

/// The schema of a persistent cache record (<key>.json beside <key>.co).
constexpr const char* DISK_CACHE_SCHEMA = "hip-kernel-provider.jitkc-cache/v1";

bool envTruthy(const char* name)
{
    const char* value = std::getenv(name);
    if(value == nullptr || *value == '\0')
    {
        return false;
    }
    const std::string text(value);
    return text != "0" && text != "false" && text != "FALSE" && text != "off" && text != "OFF";
}

std::filesystem::path diskCacheDirectory()
{
    if(envTruthy(JITKC_DISK_CACHE_DISABLE_ENV))
    {
        return {};
    }
    const auto root = hipdnn_data_sdk::utilities::cacheRoot();
    if(root.empty())
    {
        return {};
    }
    const auto directory = root / "hip-kernel-provider" / "jitkc";
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    return error ? std::filesystem::path() : directory;
}

/// jitkc's content key for this compile (descriptor, kernel text, modules and std, knobs,
/// target, fusion request, toolchain), or empty when jitkc cannot give one.
std::string contentKey(jitkcContext_t* context,
                       const JitkcEntry& entry,
                       const jitkcKnobs_t* knobs,
                       const std::string& target,
                       const jitkcCompileOptions_t& options)
{
    std::array<char, JITKC_KEY_BYTES> key{};
    jitkcDiag_t* diag = nullptr;
    if(jitkcCompileKey(context,
                       entry.descriptor.get(),
                       knobs,
                       target.c_str(),
                       &options,
                       key.data(),
                       key.size(),
                       &diag)
       != JITKC_STATUS_SUCCESS)
    {
        takeDiag(diag);
        return {};
    }
    takeDiag(diag);
    return {key.data()};
}

bool readFile(const std::filesystem::path& path, std::string& out)
{
    std::ifstream in(path, std::ios::binary);
    if(!in)
    {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

/// Writes @p bytes to @p path through a temporary file in its directory and a rename, so a
/// reader in any process sees either the old file, no file or the whole new one.
bool writeFileAtomically(const std::filesystem::path& path, const void* bytes, size_t size)
{
    static std::atomic<uint64_t> s_sequence{0};
    thread_local std::mt19937_64 s_random{std::random_device{}()};
    const auto temporary = path.parent_path()
                           / (path.filename().string() + ".tmp." + std::to_string(s_random()) + "."
                              + std::to_string(s_sequence++));
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(static_cast<const char*>(bytes), static_cast<std::streamsize>(size));
        if(!out)
        {
            std::error_code ignored;
            std::filesystem::remove(temporary, ignored);
            return false;
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if(error)
    {
        // Another process may have published the same key first (Windows refuses to replace
        // an existing file); its bytes are this compile's.
        std::filesystem::remove(temporary, error);
        return std::filesystem::exists(path, error);
    }
    return true;
}

/// The artifact persisted under @p key, or null on a miss. A record that is unreadable, of
/// another key, or whose code object does not match its recorded size and digest is a
/// rejected entry: it is removed (and recompiled by the caller).
std::shared_ptr<const jitkcArtifact_t> loadFromDisk(const std::filesystem::path& directory,
                                                    const std::string& key,
                                                    const std::string& name)
{
    const auto recordPath = directory / (key + ".json");
    const auto codePath = directory / (key + ".co");
    std::error_code error;
    if(!std::filesystem::exists(recordPath, error))
    {
        return nullptr;
    }
    const auto reject = [&](const std::string& why) -> std::shared_ptr<const jitkcArtifact_t> {
        ++diskCacheCounters().rejected;
        HIPDNN_PLUGIN_LOG_WARN("jitkc JIT cache entry " << key << " for " << name << " rejected ("
                                                        << why << "); recompiling");
        std::error_code ignored;
        std::filesystem::remove(recordPath, ignored);
        std::filesystem::remove(codePath, ignored);
        return nullptr;
    };
    std::string recordText;
    std::string code;
    if(!readFile(recordPath, recordText) || !readFile(codePath, code))
    {
        return reject("unreadable");
    }
    const auto record = nlohmann::json::parse(recordText, nullptr, false);
    if(!record.is_object() || record.value("schema", "") != DISK_CACHE_SCHEMA
       || record.value("key", "") != key || !record.contains("metadata")
       || !record["metadata"].is_string())
    {
        return reject("not a record of this key");
    }
    if(record.value("size", int64_t{-1}) != static_cast<int64_t>(code.size())
       || record.value("code_object_sha256", "") != utilities::sha256Hex(code.data(), code.size()))
    {
        return reject("code object does not match its record");
    }
    const std::string metadata = record["metadata"].get<std::string>();
    jitkcArtifact_t* raw = nullptr;
    jitkcDiag_t* diag = nullptr;
    if(jitkcArtifactLoad(code.data(), code.size(), metadata.c_str(), &raw, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        return reject("jitkc refused it: " + takeDiag(diag));
    }
    takeDiag(diag);
    std::shared_ptr<const jitkcArtifact_t> artifact(raw, ArtifactDeleter{});
    const auto loaded
        = nlohmann::json::parse(jitkcArtifactMetadataJson(artifact.get()), nullptr, false);
    if(!loaded.is_object() || loaded.value("key", "") != key)
    {
        return reject("its metadata names another key");
    }
    ++diskCacheCounters().hits;
    return artifact;
}

/// Persists @p artifact under @p key: the code object first, then the record naming its size
/// and digest, each atomically, so a reader finds a record only beside its whole code object.
/// A failure is logged and otherwise ignored: the cache is an optimization.
void storeToDisk(const std::filesystem::path& directory,
                 const std::string& key,
                 const jitkcArtifact_t& artifact)
{
    const void* bytes = nullptr;
    size_t size = 0;
    jitkcArtifactCodeObject(&artifact, &bytes, &size);
    const nlohmann::json record{{"schema", DISK_CACHE_SCHEMA},
                                {"key", key},
                                {"size", static_cast<int64_t>(size)},
                                {"code_object_sha256", utilities::sha256Hex(bytes, size)},
                                {"metadata", std::string(jitkcArtifactMetadataJson(&artifact))}};
    const std::string recordText = record.dump();
    if(!writeFileAtomically(directory / (key + ".co"), bytes, size)
       || !writeFileAtomically(directory / (key + ".json"), recordText.data(), recordText.size()))
    {
        HIPDNN_PLUGIN_LOG_WARN("jitkc JIT cache: could not persist " << key << " in "
                                                                     << directory.string());
    }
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
    std::shared_ptr<const jitkcArtifact_t> artifact;
    bool claimed = false;
    {
        // Served from memory, or claimed for this thread to compile; a key another thread is
        // compiling is waited for, then served (or declined) like any other.
        auto& j = jit();
        std::unique_lock<std::mutex> lock(j.mutex);
        j.compiled.wait(lock, [&] { return j.inflight.count(key) == 0; });
        const auto it = j.artifacts.find(key);
        if(it != j.artifacts.end())
        {
            artifact = it->second;
        }
        else if(j.failed.count(key) == 0)
        {
            j.inflight.insert(key);
            claimed = true;
        }
    }
    // Releases the claim however this compile ends (an artifact, a decline or a throw).
    const auto release = [&]() noexcept {
        if(claimed)
        {
            auto& j = jit();
            {
                const std::lock_guard<std::mutex> lock(j.mutex);
                j.inflight.erase(key);
            }
            j.compiled.notify_all();
            claimed = false;
        }
    };
    struct ReleaseOnExit
    {
        const decltype(release)& fn;
        ~ReleaseOnExit()
        {
            fn();
        }
    } const releaseOnExit{release};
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
        std::unique_ptr<jitkcKnobs_t, KnobsDeleter> knobs;
        try
        {
            knobs = knobsFor(entry, kernel);
        }
        catch(const HipdnnPluginException& e)
        {
            // A knob outside its domain, or an explicit knob the descriptor refuses: skip,
            // not a broken plan.
            throw decline(e.what());
        }
        const std::string workerEnv = currentWorkerPathEnv();
        const auto ctx = contextForWorkerEnv(workerEnv);
        const jitkcCompileOptions_t options{sizeof(jitkcCompileOptions_t), 0, fusionJson, 0};
        // The persistent JIT cache: jitkc's content key, looked up under hipDNN's cache root
        // before paying for a compile, and written after one.
        const auto cacheDirectory = diskCacheDirectory();
        const std::string diskKey
            = cacheDirectory.empty() ? std::string()
                                     : contentKey(ctx.get(), entry, knobs.get(), target, options);
        if(!diskKey.empty())
        {
            artifact = loadFromDisk(cacheDirectory, diskKey, name);
            if(artifact)
            {
                HIPDNN_PLUGIN_LOG_INFO("jitkc JIT " << name << " on " << target
                                                    << ": persistent cache hit " << diskKey);
            }
        }
        if(!artifact)
        {
            ++diskCacheCounters().compiles;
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
                    // this worker configuration so checkJitkcMatch() declines subsequent JIT
                    // queries without poisoning this compile key if JITKC_WORKER_PATH later
                    // changes.
                    const std::string why
                        = std::string(jitkcStatusString(s)) + " (" + jitkcFailureString(failure)
                          + ")" + (cached ? " [remembered failure]" : "") + ": " + message;
                    {
                        auto& j = jit();
                        const std::lock_guard<std::mutex> lock(j.mutex);
                        j.workerAvailability.insert_or_assign(workerEnv,
                                                              message.empty() ? why : message);
                    }
                    HIPDNN_PLUGIN_LOG_WARN("jitkc JIT for " << name << " on " << target
                                                            << " failed; kernel skipped: " << why);
                    throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                                "jitkc JIT for " + name + " on " + target + ": "
                                                    + why);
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
            if(!diskKey.empty())
            {
                storeToDisk(cacheDirectory, diskKey, *artifact);
            }
        }
        {
            auto& j = jit();
            const std::lock_guard<std::mutex> lock(j.mutex);
            j.artifacts.emplace(key, artifact);
            j.workerAvailability.insert_or_assign(workerEnv, std::string{});
        }
        release();
    }
    auto loaded = compilation::kernelFromModule(jitModule(key, *artifact, context.deviceId, name),
                                                jitkcArtifactSymbol(artifact.get()),
                                                name);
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
        auto loaded = loader.loadWithCodeObject(archive,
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
        if(jitkcArtifactLoad(loaded.codeObject.data(),
                             loaded.codeObject.size(),
                             entry.artifactJson->c_str(),
                             &raw,
                             &diag)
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
        // this device is prebuilt-eligible, and eligibility is what routed it here.

        // `signature` was read from the object by the packer, so this ties the launch
        // metadata to the bytes it launches.
        if(!hasArgumentLayout(*candidate, source.signature))
        {
            throw refuse("its jitkc_artifact lays out the kernel arguments differently from "
                         "the object's signature "
                         + hipdnn_plugin_sdk::ingestor::describeKernelSignature(source.signature));
        }
        program = std::move(loaded.program);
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

std::string jitkcTargetOf(std::string_view gcnArchName)
{
    const std::string_view processor = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName);
    std::string sramecc;
    std::string xnack;
    size_t pos = processor.size();
    while(pos < gcnArchName.size())
    {
        const size_t next = std::min(gcnArchName.find(':', pos + 1), gcnArchName.size());
        const std::string_view feature = gcnArchName.substr(pos + 1, next - pos - 1);
        if(feature == "sramecc+" || feature == "sramecc-")
        {
            sramecc = feature;
        }
        else if(feature == "xnack+" || feature == "xnack-")
        {
            xnack = feature;
        }
        pos = next;
    }
    std::string target(processor);
    for(const std::string* feature : {&sramecc, &xnack})
    {
        if(!feature->empty())
        {
            target += ":" + *feature;
        }
    }
    return target;
}

std::string deviceJitkcTarget(const MatchContext& context)
{
    return jitkcTargetOf(context.deviceProperties.gcnArchName);
}

void resetJitkcPrebuiltCaches()
{
    prebuiltModuleCache().clear();
    auto& j = jit();
    const std::lock_guard<std::mutex> lock(j.mutex);
    j.prebuilt.clear();
}

size_t jitkcCompileConcurrency()
{
    const auto ctx = contextForWorkerEnv(currentWorkerPathEnv());
    if(ctx == nullptr)
    {
        return 1;
    }
    const auto stats
        = nlohmann::json::parse(jitkcContextWorkerStatsJson(ctx.get()), nullptr, false);
    const auto size = stats.is_object() ? stats.value("pool_size", int64_t{1}) : int64_t{1};
    return static_cast<size_t>(std::max<int64_t>(size, 1));
}

std::filesystem::path jitkcDiskCacheDirectory()
{
    return diskCacheDirectory();
}

JitkcJitCounters jitkcJitCountersForTesting()
{
    const auto& counters = diskCacheCounters();
    return JitkcJitCounters{
        counters.compiles.load(), counters.hits.load(), counters.rejected.load()};
}

void resetJitkcJitCachesForTesting()
{
    auto& j = jit();
    const std::lock_guard<std::mutex> lock(j.mutex);
    j.artifacts.clear();
    j.failed.clear();
    auto& m = jitModules();
    const std::lock_guard<std::mutex> moduleLock(m.mutex);
    m.modules.clear();
}

size_t jitkcJitModuleCountForTesting()
{
    auto& m = jitModules();
    const std::lock_guard<std::mutex> lock(m.mutex);
    return m.modules.size();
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
    const std::string target = deviceJitkcTarget(context);
    const bool needsJit = requiresJit || !isPrebuiltEligible(entry, target);
    if(!requiresJit && !isPrebuiltEligible(entry, target))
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
        if(const std::string unavailable = jitkcWorkerUnavailableReason(); !unavailable.empty())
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

/// @p text without surrounding blanks and without parentheses that enclose all of it.
std::string_view trimmed(std::string_view text)
{
    for(;;)
    {
        while(!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0)
        {
            text.remove_prefix(1);
        }
        while(!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0)
        {
            text.remove_suffix(1);
        }
        if(text.size() < 2 || text.front() != '(' || text.back() != ')')
        {
            return text;
        }
        // Only when the opening parenthesis closes at the end.
        int depth = 0;
        for(size_t i = 0; i < text.size(); ++i)
        {
            if(text[i] == '(')
            {
                ++depth;
            }
            else if(text[i] == ')')
            {
                --depth;
            }
            if(depth == 0 && i + 1 < text.size())
            {
                return text;
            }
        }
        text = text.substr(1, text.size() - 2);
    }
}

/// The parts of @p expression joined by top-level `&&`; empty when a top-level `||` or `?`
/// makes it more than a conjunction (or the parentheses do not balance).
std::vector<std::string_view> conjuncts(std::string_view expression)
{
    std::vector<std::string_view> parts;
    int depth = 0;
    size_t start = 0;
    for(size_t i = 0; i < expression.size(); ++i)
    {
        const char c = expression[i];
        if(c == '(')
        {
            ++depth;
        }
        else if(c == ')')
        {
            --depth;
        }
        else if(depth == 0
                && (c == '?'
                    || (c == '|' && i + 1 < expression.size() && expression[i + 1] == '|')))
        {
            return {};
        }
        else if(depth == 0 && c == '&' && i + 1 < expression.size() && expression[i + 1] == '&')
        {
            parts.push_back(expression.substr(start, i - start));
            start = i + 2;
            ++i;
        }
    }
    if(depth != 0)
    {
        return {};
    }
    parts.push_back(expression.substr(start));
    return parts;
}

bool isIdentifier(std::string_view text)
{
    if(text.empty() || std::isdigit(static_cast<unsigned char>(text.front())) != 0)
    {
        return false;
    }
    return std::all_of(text.begin(), text.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
    });
}

std::optional<int64_t> integerLiteral(std::string_view text)
{
    if(text.empty() || text.size() > 18 || !std::all_of(text.begin(), text.end(), [](char c) {
           return std::isdigit(static_cast<unsigned char>(c)) != 0;
       }))
    {
        return std::nullopt;
    }
    return std::stoll(std::string(text));
}

ParamComparison turnedAround(ParamComparison op)
{
    switch(op)
    {
    case ParamComparison::LT:
        return ParamComparison::GT;
    case ParamComparison::LE:
        return ParamComparison::GE;
    case ParamComparison::GT:
        return ParamComparison::LT;
    case ParamComparison::GE:
        return ParamComparison::LE;
    default:
        return op;
    }
}

bool holds(int64_t lhs, ParamComparison op, int64_t rhs)
{
    if(op == ParamComparison::EQ)
    {
        return lhs == rhs;
    }
    if(op == ParamComparison::NE)
    {
        return lhs != rhs;
    }
    if(op == ParamComparison::LT)
    {
        return lhs < rhs;
    }
    if(op == ParamComparison::LE)
    {
        return lhs <= rhs;
    }
    if(op == ParamComparison::GT)
    {
        return lhs > rhs;
    }
    return lhs >= rhs;
}

const char* spelled(ParamComparison op)
{
    static constexpr std::array<const char*, 6> NAMES{"==", "!=", "<", "<=", ">", ">="};
    return NAMES.at(static_cast<size_t>(op));
}

/// `lhs op rhs` with op one of == != <= >= < >, or nullopt.
std::optional<std::tuple<std::string_view, ParamComparison, std::string_view>>
    comparison(std::string_view text)
{
    static constexpr std::array<std::pair<std::string_view, ParamComparison>, 6> OPS{
        {{"==", ParamComparison::EQ},
         {"!=", ParamComparison::NE},
         {"<=", ParamComparison::LE},
         {">=", ParamComparison::GE},
         {"<", ParamComparison::LT},
         {">", ParamComparison::GT}}};
    for(const auto& [spelling, op] : OPS)
    {
        const auto at = text.find(spelling);
        if(at == std::string_view::npos)
        {
            continue;
        }
        const auto lhs = trimmed(text.substr(0, at));
        const auto rhs = trimmed(text.substr(at + spelling.size()));
        if(rhs.empty() || rhs.front() == '=' || lhs.empty() || lhs.back() == '!')
        {
            return std::nullopt;
        }
        return std::make_tuple(lhs, op, rhs);
    }
    return std::nullopt;
}

/// The identifiers @p text reads as values: not a function called, a field after `.`, a string
/// literal's contents, or true / false.
std::vector<std::string> valueNames(std::string_view text)
{
    std::vector<std::string> names;
    bool inString = false;
    for(size_t i = 0; i < text.size();)
    {
        const char c = text[i];
        if(c == '"')
        {
            inString = !inString;
            ++i;
            continue;
        }
        if(inString || (std::isalpha(static_cast<unsigned char>(c)) == 0 && c != '_'))
        {
            ++i;
            continue;
        }
        size_t end = i;
        while(end < text.size()
              && (std::isalnum(static_cast<unsigned char>(text[end])) != 0 || text[end] == '_'))
        {
            ++end;
        }
        const bool field = i > 0 && text[i - 1] == '.';
        size_t next = end;
        while(next < text.size() && std::isspace(static_cast<unsigned char>(text[next])) != 0)
        {
            ++next;
        }
        const bool call = next < text.size() && text[next] == '(';
        const auto name = text.substr(i, end - i);
        if(!field && !call && name != "true" && name != "false" && name != "target")
        {
            names.emplace_back(name);
        }
        i = end;
    }
    return names;
}

ParamBoundForms parseBoundForms(const nlohmann::json& descriptor)
{
    ParamBoundForms out;
    std::set<std::string, std::less<>> intParams;
    std::set<std::string, std::less<>> params;
    for(const auto& param : descriptor.value("params", nlohmann::json::array()))
    {
        const auto name = param.value("name", std::string());
        params.insert(name);
        const auto type = param.value("type", std::string());
        if(type == "i32" || type == "i64")
        {
            intParams.insert(name);
        }
    }
    std::set<std::string, std::less<>> knobs;
    for(const auto& knob : descriptor.value("knobs", nlohmann::json::array()))
    {
        knobs.insert(knob.value("name", std::string()));
        if(knob.value("type", std::string("int")) != "int")
        {
            continue;
        }
        const auto fallback = knob.find("default");
        out.intKnobs.emplace(knob.value("name", std::string()),
                             fallback != knob.end() && fallback->is_number_integer()
                                 ? std::optional<int64_t>(fallback->get<int64_t>())
                                 : std::nullopt);
    }
    for(const auto& entry : descriptor.value("applicability", nlohmann::json::array()))
    {
        if(!entry.is_string())
        {
            continue;
        }
        const auto& text = entry.get_ref<const std::string&>();
        std::vector<std::string> entryParams;
        std::vector<std::string> entryNames;
        for(auto& name : valueNames(text))
        {
            if(params.count(name) != 0)
            {
                entryParams.push_back(std::move(name));
            }
            else if(knobs.count(name) == 0)
            {
                entryNames.push_back(std::move(name));
            }
        }
        for(const auto part : conjuncts(trimmed(text)))
        {
            const auto parsed = comparison(trimmed(part));
            if(!parsed.has_value())
            {
                continue;
            }
            auto [lhs, op, rhs] = *parsed;
            if(intParams.count(rhs) != 0 && intParams.count(lhs) == 0)
            {
                std::swap(lhs, rhs);
                op = turnedAround(op);
            }
            // P against a literal, a knob or a let; never against another param (a let may still
            // name params, and then it resolves to null and is dropped).
            const auto literal = integerLiteral(rhs);
            if(intParams.count(lhs) == 0 || params.count(rhs) != 0
               || (!literal.has_value() && !isIdentifier(rhs)))
            {
                continue;
            }
            out.forms.push_back(
                {std::string(lhs), op, std::string(rhs), literal, entryParams, entryNames});
        }
    }
    return out;
}

/// The bound forms of the descriptor at @p path, read once.
std::shared_ptr<const ParamBoundForms> boundFormsOf(const std::string& path)
{
    auto& j = jit();
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.boundForms.find(path);
        if(it != j.boundForms.end())
        {
            return it->second;
        }
    }
    ParamBoundForms parsed;
    try
    {
        std::ifstream in(path);
        parsed = parseBoundForms(nlohmann::json::parse(in));
    }
    catch(const std::exception& e)
    {
        // An unreadable descriptor gives no forms: every vector goes to the full check, which
        // reports it.
        HIPDNN_PLUGIN_LOG_INFO("jitkc: no applicability bounds from '" << path
                                                                       << "': " << e.what());
        parsed = ParamBoundForms{};
    }
    auto shared = std::make_shared<const ParamBoundForms>(std::move(parsed));
    const std::lock_guard<std::mutex> lock(j.mutex);
    return j.boundForms.emplace(path, std::move(shared)).first->second;
}

/// The integer value knob @p name takes in the UKD's knob vector (the source knobsFor() reads),
/// or @p fallback when the vector leaves it unset.
std::optional<int64_t> knobInt(const JitkcEntry& entry,
                               const KernelDefinition& kernel,
                               const std::string& name,
                               std::optional<int64_t> fallback)
{
    if(entry.artifact != nullptr)
    {
        const auto it = entry.artifact->knobs.find(name);
        if(it != entry.artifact->knobs.end())
        {
            return it->is_number_integer() ? std::optional<int64_t>(it->get<int64_t>())
                                           : std::nullopt;
        }
        return fallback;
    }
    const auto& values = entry.explicitKnobs != nullptr ? *entry.explicitKnobs : kernel.metadata;
    const auto it = values.find(name);
    if(it != values.end())
    {
        const auto* value = std::get_if<int64_t>(&it->second);
        return value != nullptr ? std::optional<int64_t>(*value) : std::nullopt;
    }
    return fallback;
}

/// The bounds of the UKD's knob vector on @p target: each form whose X is a literal, an integer
/// knob of the vector, or a let jitkc resolves to an integer from the knobs and the target alone.
std::shared_ptr<const std::vector<ParamBound>>
    boundsOf(const JitkcEntry& entry, const KernelDefinition& kernel, const std::string& target)
{
    const std::string key = entry.descriptorPath + "|" + entry.knobKey + "|" + target;
    auto& j = jit();
    {
        const std::lock_guard<std::mutex> lock(j.mutex);
        const auto it = j.bounds.find(key);
        if(it != j.bounds.end())
        {
            return it->second;
        }
    }
    const auto forms = boundFormsOf(entry.descriptorPath);
    std::vector<ParamBound> bounds;
    nlohmann::json lets = nlohmann::json::object();
    bool letsRead = false;
    const auto readLets = [&] {
        if(letsRead)
        {
            return;
        }
        letsRead = true;
        try
        {
            const auto knobs = knobsFor(entry, kernel);
            const JitkcArgs none = makeJitkcArgs();
            const char* text = nullptr;
            jitkcDiag_t* diag = nullptr;
            // jitkcKernelResolveJson's string lives until the next call on the descriptor: read
            // it under the lock.
            const std::lock_guard<std::mutex> lock(j.mutex);
            if(jitkcKernelResolveJson(
                   entry.descriptor.get(), knobs.get(), target.c_str(), none.get(), &text, &diag)
                   == JITKC_STATUS_SUCCESS
               && text != nullptr)
            {
                lets = nlohmann::json::parse(text).value("let", nlohmann::json::object());
            }
            takeDiag(diag);
        }
        catch(const std::exception&)
        {
            lets = nlohmann::json::object();
        }
    };
    for(const auto& form : forms->forms)
    {
        // A name that is not a param or a knob is a let: it must resolve without the params,
        // or jitkc may skip the entry for a param it reads.
        if(!form.entryNames.empty())
        {
            readLets();
        }
        const bool letsResolve = std::all_of(
            form.entryNames.begin(), form.entryNames.end(), [&](const std::string& n) {
                const auto let = lets.find(n);
                return let != lets.end() && !let->is_null();
            });
        if(!letsResolve)
        {
            continue;
        }
        std::optional<int64_t> value = form.literal;
        if(!value.has_value())
        {
            const auto knob = forms->intKnobs.find(form.rhs);
            if(knob != forms->intKnobs.end())
            {
                value = knobInt(entry, kernel, form.rhs, knob->second);
            }
            else
            {
                const auto let = lets.find(form.rhs);
                if(let != lets.end() && let->is_number_integer())
                {
                    value = let->get<int64_t>();
                }
            }
        }
        if(value.has_value())
        {
            bounds.push_back({form.param, form.op, *value, form.entryParams});
        }
    }
    auto shared = std::make_shared<const std::vector<ParamBound>>(std::move(bounds));
    const std::lock_guard<std::mutex> lock(j.mutex);
    return j.bounds.emplace(key, std::move(shared)).first->second;
}

} // namespace

std::vector<std::string> jitkcParamBoundForms(const std::string& descriptorJson)
{
    std::vector<std::string> out;
    for(const auto& form : parseBoundForms(nlohmann::json::parse(descriptorJson)).forms)
    {
        out.push_back(form.param + " " + spelled(form.op) + " " + form.rhs);
    }
    return out;
}

std::string checkJitkcBounds(const MatchContext& context,
                             const KernelDefinition& kernel,
                             const JitkcParamLookup& values)
{
    JitkcEntry entry;
    try
    {
        entry = resolveEntry(kernel);
    }
    catch(const HipdnnPluginException&)
    {
        return {}; // the full check reports it
    }
    for(const auto& bound : *boundsOf(entry, kernel, deviceJitkcTarget(context)))
    {
        const bool known
            = std::all_of(bound.entryParams.begin(),
                          bound.entryParams.end(),
                          [&](const std::string& name) { return values(name).has_value(); });
        const auto value = known ? values(bound.param) : std::nullopt;
        if(value.has_value() && !holds(*value, bound.op, bound.value))
        {
            return "jitkc: the applicability needs " + bound.param + " " + spelled(bound.op) + " "
                   + std::to_string(bound.value) + " (" + bound.param + " is "
                   + std::to_string(*value) + ")";
        }
    }
    return {};
}

std::string checkJitkcMatch(const MatchContext& context,
                            const KernelDefinition& kernel,
                            const jitkcArgs_t& problem,
                            const JitkcParamLookup& values)
{
    if(auto why = checkJitkcBounds(context, kernel, values); !why.empty())
    {
        return why;
    }
    return checkJitkcMatch(context, kernel, problem);
}

JitkcLoadedKernel loadJitkcKernel(const MatchContext& context,
                                  const KernelDefinition& kernel,
                                  const char* fusionJson)
{
    const JitkcEntry entry = resolveEntry(kernel);
    const std::string target = deviceJitkcTarget(context);
    if(fusionJson == nullptr && isPrebuiltEligible(entry, target))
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
                          const jitkcArgs_t& args,
                          const JitkcGridOverride& gridOverride)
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
    for(size_t axis = 0; axis < grid.size(); ++axis)
    {
        const auto& set = gridOverride[axis];
        if(!set.has_value())
        {
            continue;
        }
        if(*set < 1 || *set > int64_t{0xffffffff})
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                        "jitkc launch geometry: a grid of " + std::to_string(*set)
                                            + " workgroups along axis " + std::to_string(axis));
        }
        grid[axis] = static_cast<uint32_t>(*set);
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

namespace
{

static_assert(sizeof(void*) == sizeof(uint64_t), "kernarg pointer slots are 8 bytes");

/// The sentinel of pointer slot @p slot in the first or the second pack.
uint64_t pointerSentinel(size_t slot, bool second)
{
    constexpr uint64_t FIRST = 0xA5A5000000000000ULL;
    constexpr uint64_t SECOND = 0x5A5A000000000000ULL;
    return (second ? SECOND : FIRST) | ((static_cast<uint64_t>(slot) + 1) << 8U);
}

/// The sentinel of f32 slot @p slot in the first or the second pack (exact in f32).
float f32Sentinel(size_t slot, bool second)
{
    const auto index = static_cast<float>(slot);
    return second ? 13579.75F + index : -98765.25F - index;
}

/// The bits jitkc packs for f32 sentinel @p slot.
uint32_t f32SentinelBits(size_t slot, bool second)
{
    const float value = f32Sentinel(slot, second);
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/// The sentinel of i32 slot @p slot in the first or the second pack: distinct per slot and
/// pack, positive in one and negative in the other, so a wider integer param (sign-extended)
/// changes bytes outside the 4-byte slot and is refused.
int32_t i32Sentinel(size_t slot, bool second)
{
    constexpr int32_t FIRST = 0x3A5A0000;
    constexpr int32_t SECOND = -0x25A50000;
    const auto index = static_cast<int32_t>(slot) + 1;
    return second ? SECOND - index : FIRST + index;
}

/// The bits jitkc packs for i32 sentinel @p slot.
uint32_t i32SentinelBits(size_t slot, bool second)
{
    return static_cast<uint32_t>(i32Sentinel(slot, second));
}

[[noreturn]] void refuseKernargs(const std::string& why)
{
    throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                "jitkc kernel arguments: " + why);
}

std::vector<uint8_t> packKernargs(const jitkcArtifact_t& artifact, const jitkcArgs_t& args)
{
    size_t size = 0;
    jitkcDiag_t* diag = nullptr;
    if(jitkcArtifactPackKernargs(&artifact, &args, nullptr, 0, &size, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        refuseKernargs(takeDiag(diag));
    }
    takeDiag(diag);
    if(size > JitkcKernargTemplate::MAX_BYTES)
    {
        refuseKernargs("the block is " + std::to_string(size) + " bytes, over "
                       + std::to_string(JitkcKernargTemplate::MAX_BYTES));
    }
    std::vector<uint8_t> bytes(size);
    diag = nullptr;
    if(jitkcArtifactPackKernargs(&artifact, &args, bytes.data(), bytes.size(), &size, &diag)
       != JITKC_STATUS_SUCCESS)
    {
        refuseKernargs(takeDiag(diag));
    }
    takeDiag(diag);
    return bytes;
}

/// Whether @p bytes hold @p value (an unsigned integer: its object representation is unique)
/// at @p offset.
template <typename T>
bool holds(const std::vector<uint8_t>& bytes, uint32_t offset, const T& value)
{
    static_assert(std::is_unsigned_v<T>, "compare bit patterns, not values");
    return static_cast<size_t>(offset) + sizeof(T) <= bytes.size()
           && std::memcmp(bytes.data() + offset, &value, sizeof(T)) == 0;
}

} // namespace

JitkcKernargTemplate::JitkcKernargTemplate(const jitkcArtifact_t& artifact,
                                           jitkcArgs_t& args,
                                           const std::vector<std::string>& pointerParams,
                                           const std::vector<std::string>& f32Params,
                                           const std::vector<std::string>& i32Params)
{
    const auto setSentinels = [&](bool second) {
        for(size_t i = 0; i < pointerParams.size(); ++i)
        {
            const uint64_t value = pointerSentinel(i, second);
            const void* pointer = nullptr;
            std::memcpy(static_cast<void*>(&pointer), &value, sizeof(pointer));
            jitkcArgsSetPtr(&args, pointerParams[i].c_str(), pointer);
        }
        for(size_t i = 0; i < f32Params.size(); ++i)
        {
            jitkcArgsSetFloat(
                &args, f32Params[i].c_str(), static_cast<double>(f32Sentinel(i, second)));
        }
        for(size_t i = 0; i < i32Params.size(); ++i)
        {
            jitkcArgsSetInt(&args, i32Params[i].c_str(), i32Sentinel(i, second));
        }
    };
    setSentinels(true);
    const auto second = packKernargs(artifact, args);
    setSentinels(false);
    _bytes = packKernargs(artifact, args);

    size_t count = 0;
    jitkcArtifactArgOffsets(&artifact, nullptr, 0, &count);
    if(count > MAX_ARGS)
    {
        refuseKernargs(std::to_string(count) + " arguments, over " + std::to_string(MAX_ARGS));
    }
    _argumentOffsets.resize(count);
    jitkcArtifactArgOffsets(&artifact, _argumentOffsets.data(), _argumentOffsets.size(), &count);

    // Each slot: the one argument offset holding its sentinel in both packs.
    const std::vector<uint8_t> first = _bytes;
    std::vector<bool> inSlot(_bytes.size(), false);
    const auto findSlot = [&](const std::string& param, const auto& inFirst, const auto& inSecond) {
        std::optional<uint32_t> found;
        for(const uint32_t offset : _argumentOffsets)
        {
            if(holds(first, offset, inFirst) && holds(second, offset, inSecond))
            {
                if(found.has_value())
                {
                    refuseKernargs("param '" + param + "' is found at two offsets");
                }
                found = offset;
            }
        }
        if(!found.has_value())
        {
            refuseKernargs("param '" + param + "' is not an argument of the kernel");
        }
        for(size_t b = *found; b < *found + sizeof(inFirst); ++b)
        {
            if(inSlot[b])
            {
                refuseKernargs("param '" + param + "' overlaps another slot");
            }
            inSlot[b] = true;
        }
        // The template holds zeros there; every launch writes the slot.
        std::memset(_bytes.data() + *found, 0, sizeof(inFirst));
        return *found;
    };
    for(size_t i = 0; i < pointerParams.size(); ++i)
    {
        _pointerSlots.push_back(
            findSlot(pointerParams[i], pointerSentinel(i, false), pointerSentinel(i, true)));
    }
    for(size_t i = 0; i < f32Params.size(); ++i)
    {
        _f32Slots.push_back(
            findSlot(f32Params[i], f32SentinelBits(i, false), f32SentinelBits(i, true)));
    }
    for(size_t i = 0; i < i32Params.size(); ++i)
    {
        _i32Slots.push_back(
            findSlot(i32Params[i], i32SentinelBits(i, false), i32SentinelBits(i, true)));
    }
    for(size_t b = 0; b < _bytes.size(); ++b)
    {
        if(first[b] != second[b] && !inSlot[b])
        {
            refuseKernargs("byte " + std::to_string(b)
                           + " changes with a slot's value but lies in no slot");
        }
    }
}

// The block is copied from the template up to its size; the rest is never read.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
JitkcKernargBlock::JitkcKernargBlock(const JitkcKernargTemplate& kernargs)
    : _kernargs(kernargs)
{
    std::memcpy(_bytes.data(), kernargs.bytes().data(), kernargs.bytes().size());
}

void JitkcKernargBlock::setPointer(size_t slot, const void* pointer)
{
    std::memcpy(_bytes.data() + _kernargs.pointerSlots().at(slot),
                static_cast<const void*>(&pointer),
                sizeof(pointer));
}

void JitkcKernargBlock::setF32(size_t slot, float value)
{
    std::memcpy(_bytes.data() + _kernargs.f32Slots().at(slot), &value, sizeof(value));
}

void JitkcKernargBlock::setI32(size_t slot, int32_t value)
{
    std::memcpy(_bytes.data() + _kernargs.i32Slots().at(slot), &value, sizeof(value));
}

void JitkcKernargBlock::launchOnGrid(const IngestorKernelCode& code,
                                     hipStream_t stream,
                                     const std::array<unsigned int, 3>& grid)
{
    const auto& offsets = _kernargs.argumentOffsets();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
    std::array<void*, JitkcKernargTemplate::MAX_ARGS> params;
    for(size_t i = 0; i < offsets.size(); ++i)
    {
        params[i] = _bytes.data() + offsets[i];
    }
    code.kernelForStream(stream).launchWithParamsOnGrid(
        stream, params.data(), grid[0], grid[1], grid[2]);
}

void JitkcKernargBlock::launch(const IngestorKernelCode& code, hipStream_t stream)
{
    // hipModuleLaunchKernel's kernelParams: one pointer per argument, into this block.
    const auto& offsets = _kernargs.argumentOffsets();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
    std::array<void*, JitkcKernargTemplate::MAX_ARGS> params;
    for(size_t i = 0; i < offsets.size(); ++i)
    {
        params[i] = _bytes.data() + offsets[i];
    }
    code.kernelForStream(stream).launchWithParams(stream, params.data());
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
