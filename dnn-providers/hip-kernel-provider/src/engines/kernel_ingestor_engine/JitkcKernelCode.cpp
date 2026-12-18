// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <map>
#include <mutex>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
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

/// Runs prebuilt on @p target: a `kpack` object compiled for exactly this target.
bool isPrebuiltEligible(const JitkcEntry& entry, const std::string& target)
{
    return entry.source->kind == KernelSourceKind::KPACK && entry.artifact != nullptr
           && entry.artifact->target == target;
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
