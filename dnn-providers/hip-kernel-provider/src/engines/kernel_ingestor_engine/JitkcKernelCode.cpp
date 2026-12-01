// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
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

namespace
{

/// The KMD fields `jitkc hipdnn --artifact-fields` adds to an engine. Neither is a knob.
constexpr const char* ARTIFACT_FIELD = "jitkc_artifact";
constexpr const char* DESCRIPTOR_FIELD = "jitkc_descriptor";
/// No descriptor knob may carry this prefix, so metadata under it is never a knob.
constexpr std::string_view RESERVED_PREFIX = "jitkc_";
/// The fusion component of an unfused compile's key.
constexpr const char* UNFUSED = "none";

struct KernelDeleter
{
    void operator()(jitkc_kernel* k) const
    {
        jitkc_kernel_destroy(k);
    }
};
struct KnobsDeleter
{
    void operator()(jitkc_knobs* k) const
    {
        jitkc_knobs_destroy(k);
    }
};
struct ArtifactDeleter
{
    void operator()(const jitkc_artifact* a) const
    {
        jitkc_artifact_destroy(const_cast<jitkc_artifact*>(a));
    }
};

std::string takeDiag(jitkc_diag* d)
{
    std::string s = d != nullptr ? jitkc_diag_message(d) : "";
    jitkc_diag_destroy(d);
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

/// Process-lifetime compiler state: one context, loaded descriptors by path, JIT artifacts
/// and failed compiles by compile key, prebuilt artifacts by (UKD id, target), and the
/// parsed `jitkc_artifact` strings.
struct Jit
{
    std::mutex mutex;
    jitkc_context* context = nullptr;
    std::map<std::string, std::shared_ptr<jitkc_kernel>> kernels;
    std::map<std::string, std::shared_ptr<const jitkc_artifact>> artifacts;
    std::map<std::string, std::string> failed; // compile key -> diagnostic
    std::map<std::string, std::shared_ptr<const jitkc_artifact>> prebuilt;
    std::unordered_map<std::string, std::shared_ptr<const ArtifactFacts>> facts;

    Jit()
    {
        // No disk cache: hipDNN owns code-object caching (RFC 0023 I4). Compiles always run in a
        // supervised jitkc-worker process found beside this plugin (or JITKC_WORKER_PATH); without
        // one, a compile fails ("JIT unavailable") and the engine declines (FOUNDATION 4.2).
        jitkc_set_log_callback(jitkcLog, nullptr);
        jitkc_context_options options{};
        options.struct_size = sizeof(jitkc_context_options);
        jitkc_context_create(&options, &context);
    }
};

Jit& jit()
{
    static Jit s_jit;
    return s_jit;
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
    std::shared_ptr<jitkc_kernel> descriptor;
    std::string descriptorPath;
    /// The UKD's `jitkc_artifact` text and what it says; null when it carries none.
    const std::string* artifactJson = nullptr;
    std::shared_ptr<const ArtifactFacts> artifact;
    std::string knobKey;
};

/// The jitkc descriptor at @p relative, resolved inside the descriptor tree the UKD was
/// loaded from by the rule the kpack adapter applies to its archive (no escape, no link).
std::pair<std::shared_ptr<jitkc_kernel>, std::string> loadDescriptor(const KernelDefinition& kernel,
                                                                     const std::string& relative)
{
    const auto path = resolveInsideDescriptorTree(
        kernel, relative, label(kernel) + ": jitkc descriptor '" + relative + "'", "descriptor");
    std::string key = path.string();
    auto& j = jit();
    const std::lock_guard<std::mutex> lock(j.mutex);
    auto it = j.kernels.find(key);
    if(it != j.kernels.end())
    {
        return {it->second, std::move(key)};
    }
    jitkc_kernel* raw = nullptr;
    jitkc_diag* diag = nullptr;
    if(jitkc_kernel_load_file(j.context, key.c_str(), &raw, &diag) != JITKC_OK)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    "jitkc: cannot load '" + key + "': " + takeDiag(diag));
    }
    std::shared_ptr<jitkc_kernel> loaded(raw, KernelDeleter{});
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

/// The metadata knob vector without the `jitkc_*` fields, dumped as artifactFacts() dumps
/// an artifact's `knobs`.
std::string metadataKnobKey(const KernelDefinition& kernel)
{
    nlohmann::json knobs = nlohmann::json::object();
    for(const auto& [name, value] : kernel.metadata)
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
    else
    {
        entry.knobKey = metadataKnobKey(kernel);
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

/// Sets one knob. A name the descriptor does not declare (a graph-matching fact a KMD may
/// add) is not a knob and is skipped; a value outside a knob's domain throws.
template <typename SetFn>
void setKnob(const KernelDefinition& kernel, SetFn&& set)
{
    jitkc_diag* diag = nullptr;
    const jitkc_status s = std::forward<SetFn>(set)(&diag);
    const std::string message = takeDiag(diag);
    if(s == JITKC_ERROR_UNSUPPORTED)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    label(kernel) + ": " + message);
    }
}

/// The knob vector: the artifact's `knobs` when the UKD carries one, else the UKD's metadata
/// without the `jitkc_*` fields.
std::unique_ptr<jitkc_knobs, KnobsDeleter> knobsFor(const JitkcEntry& entry,
                                                    const KernelDefinition& kernel)
{
    jitkc_knobs* raw = nullptr;
    jitkc_knobs_create(entry.descriptor.get(), &raw);
    std::unique_ptr<jitkc_knobs, KnobsDeleter> knobs(raw);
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
                setKnob(kernel, [&](jitkc_diag** d) {
                    return jitkc_knobs_set_enum(raw, name.c_str(), text.c_str(), d);
                });
            }
            else if(value.is_boolean())
            {
                setKnob(kernel, [&](jitkc_diag** d) {
                    return jitkc_knobs_set_bool(raw, name.c_str(), value.get<bool>() ? 1 : 0, d);
                });
            }
            else if(value.is_number_integer())
            {
                setKnob(kernel, [&](jitkc_diag** d) {
                    return jitkc_knobs_set_int(raw, name.c_str(), value.get<int64_t>(), d);
                });
            }
        }
        return knobs;
    }
    for(const auto& field : kernel.metadata)
    {
        const std::string& name = field.first;
        const auto& value = field.second;
        if(isReserved(name))
        {
            continue;
        }
        if(const auto* str = std::get_if<std::string>(&value))
        {
            setKnob(kernel, [&](jitkc_diag** d) {
                return jitkc_knobs_set_enum(raw, name.c_str(), str->c_str(), d);
            });
        }
        else if(const auto* i = std::get_if<int64_t>(&value))
        {
            setKnob(kernel,
                    [&](jitkc_diag** d) { return jitkc_knobs_set_int(raw, name.c_str(), *i, d); });
        }
        else if(const auto* b = std::get_if<bool>(&value))
        {
            setKnob(kernel, [&](jitkc_diag** d) {
                return jitkc_knobs_set_bool(raw, name.c_str(), *b ? 1 : 0, d);
            });
        }
    }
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
    std::shared_ptr<const jitkc_artifact> artifact;
    {
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        auto it = j.artifacts.find(key);
        if(it != j.artifacts.end())
        {
            artifact = it->second;
        }
    }
    if(!artifact)
    {
        // A compile failure declines this kernel for this key only: logged once, remembered
        // (jitkcCheck skips an unfused key from then on), and thrown with a status the plan
        // builder treats as "this candidate does not build" (it moves to the next one)
        // rather than a malformed descriptor. A fused failure leaves the unfused key, and
        // the prebuilt path, untouched.
        auto decline = [&](const std::string& why) {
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
            auto it = j.failed.find(key);
            if(it != j.failed.end())
            {
                throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                            "jitkc JIT for " + name + " on " + target
                                                + " failed earlier: " + it->second);
            }
        }
        std::unique_ptr<jitkc_knobs, KnobsDeleter> knobs;
        try
        {
            knobs = knobsFor(entry, kernel);
        }
        catch(const HipdnnPluginException& e)
        {
            throw decline(
                e.what()); // a knob outside its domain (UNSUPPORTED): skip, not a broken plan
        }
        const jitkc_compile_options options{sizeof(jitkc_compile_options), 0, fusionJson};
        jitkc_artifact* raw = nullptr;
        jitkc_diag* diag = nullptr;
        const auto start = std::chrono::steady_clock::now();
        if(const jitkc_status s = jitkc_compile(jit().context,
                                                entry.descriptor.get(),
                                                knobs.get(),
                                                target.c_str(),
                                                &options,
                                                &raw,
                                                &diag);
           s != JITKC_OK)
        {
            const jitkc_failure failure = jitkc_diag_failure(diag);
            const bool cached = jitkc_diag_cached(diag) != 0;
            const std::string message = takeDiag(diag);
            if(s == JITKC_ERROR_PARSE || s == JITKC_ERROR_INVALID_ARGUMENT)
            {
                // The descriptor or kernel file is malformed: the author's mistake stops the build.
                throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                            "jitkc JIT for " + name + " on " + target + ": "
                                                + message);
            }
            throw decline(std::string(jitkc_status_string(s))
                          + (failure != JITKC_FAILURE_NONE
                                 ? std::string(" (") + jitkc_failure_string(failure) + ")"
                                 : std::string())
                          + (cached ? " [remembered failure]" : "") + ": " + message);
        }
        artifact = std::shared_ptr<const jitkc_artifact>(raw, ArtifactDeleter{});
        using Ms = std::chrono::duration<double, std::milli>;
        const double ms = Ms(std::chrono::steady_clock::now() - start).count();
        const std::string what = fusionJson != nullptr ? std::string(", fusion ") + fusionJson
                                                       : std::string(", unfused");
        HIPDNN_PLUGIN_LOG_INFO("jitkc JIT " << name << " on " << target << ": " << ms << " ms"
                                            << what);
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        j.artifacts.emplace(key, artifact);
    }
    const void* bytes = nullptr;
    size_t size = 0;
    jitkc_artifact_code_object(artifact.get(), &bytes, &size);
    const std::vector<uint8_t> codeObject(static_cast<const uint8_t*>(bytes),
                                          static_cast<const uint8_t*>(bytes) + size);
    auto loaded = compilation::loadCodeObjectOnDevice(
        codeObject, jitkc_artifact_symbol(artifact.get()), context.deviceId, name);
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

    std::shared_ptr<const jitkc_artifact> artifact;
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
        jitkc_artifact* raw = nullptr;
        jitkc_diag* diag = nullptr;
        if(jitkc_artifact_load(loaded.codeObject.data(),
                               loaded.codeObject.size(),
                               entry.artifactJson->c_str(),
                               &raw,
                               &diag)
           != JITKC_OK)
        {
            throw refuse("its jitkc_artifact does not load: " + takeDiag(diag));
        }
        std::shared_ptr<const jitkc_artifact> candidate(raw, ArtifactDeleter{});
        const std::string symbol = jitkc_artifact_symbol(candidate.get());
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
    jitkc_args* raw = nullptr;
    jitkc_args_create(&raw);
    return JitkcArgs(raw);
}

std::string jitkcTarget(const MatchContext& context)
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

std::string jitkcCompileKey(const KernelDefinition& kernel,
                            const std::string& target,
                            const char* fusionJson)
{
    return compileKey(resolveEntry(kernel), target, fusionJson);
}

std::string jitkcCheck(const MatchContext& context,
                       const KernelDefinition& kernel,
                       const jitkc_args& problem)
{
    const JitkcEntry entry = resolveEntry(kernel);
    const std::string target = jitkcTarget(context);
    if(!isPrebuiltEligible(entry, target))
    {
        // A knob vector whose unfused JIT compile failed in this process is skipped: the
        // engine declines it instead of failing (and recompiling) at every plan build. A
        // prebuilt entry needs no compile for an unfused plan, so no failure declines it.
        auto& j = jit();
        const std::lock_guard<std::mutex> lock(j.mutex);
        auto it = j.failed.find(compileKey(entry, target, nullptr));
        if(it != j.failed.end())
        {
            return "jitkc: an earlier JIT compile of this kernel failed in this process: "
                   + it->second;
        }
    }
    std::unique_ptr<jitkc_knobs, KnobsDeleter> knobs;
    try
    {
        knobs = knobsFor(entry, kernel);
    }
    catch(const HipdnnPluginException& e)
    {
        return e.what();
    }
    jitkc_diag* diag = nullptr;
    if(jitkc_kernel_check_args(entry.descriptor.get(), knobs.get(), target.c_str(), &problem, &diag)
       != JITKC_OK)
    {
        return takeDiag(diag);
    }
    return {};
}

JitkcLoadedKernel loadJitkcKernel(const MatchContext& context,
                                  const KernelDefinition& kernel,
                                  const char* fusionJson)
{
    const JitkcEntry entry = resolveEntry(kernel);
    const std::string target = jitkcTarget(context);
    if(fusionJson == nullptr && isPrebuiltEligible(entry, target))
    {
        return loadPrebuilt(context, kernel, entry, target);
    }
    return compileEntry(context, kernel, entry, target, fusionJson);
}

bool hasArgumentLayout(const jitkc_artifact& artifact,
                       const std::vector<hipdnn_plugin_sdk::ingestor::KernelArgument>& signature)
{
    size_t count = 0;
    jitkc_artifact_arg_offsets(&artifact, nullptr, 0, &count);
    std::vector<uint32_t> offsets(count);
    jitkc_artifact_arg_offsets(&artifact, offsets.data(), offsets.size(), &count);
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
                          const jitkc_artifact& artifact,
                          const jitkc_args& args)
{
    std::array<uint32_t, 3> grid = {1, 1, 1};
    std::array<uint32_t, 3> block = {1, 1, 1};
    uint32_t lds = 0;
    jitkc_diag* diag = nullptr;
    if(jitkc_artifact_launch_dims(&artifact, &args, grid.data(), block.data(), &lds, &diag)
       != JITKC_OK)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                    "jitkc launch geometry: " + takeDiag(diag));
    }
    code.setGridSize(grid[0], grid[1], grid[2]);
    code.setBlockSize(block[0], block[1], block[2]);
    code.setSharedMemBytes(lds);
}

void launchJitkc(const IngestorKernelCode& code,
                 const jitkc_artifact& artifact,
                 const jitkc_args& args,
                 hipStream_t stream)
{
    size_t size = 0;
    jitkc_artifact_pack_kernargs(&artifact, &args, nullptr, 0, &size, nullptr);
    std::vector<uint8_t> buffer(size);
    jitkc_diag* diag = nullptr;
    if(jitkc_artifact_pack_kernargs(&artifact, &args, buffer.data(), buffer.size(), &size, &diag)
       != JITKC_OK)
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                    "jitkc kernel arguments: " + takeDiag(diag));
    }
    size_t count = 0;
    jitkc_artifact_arg_offsets(&artifact, nullptr, 0, &count);
    std::vector<uint32_t> offsets(count);
    jitkc_artifact_arg_offsets(&artifact, offsets.data(), offsets.size(), &count);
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
