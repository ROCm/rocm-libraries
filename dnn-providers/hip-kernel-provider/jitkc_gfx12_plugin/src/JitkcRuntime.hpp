#pragma once

#include <hip/hip_runtime_api.h>
#include <jitkc/jitkc.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace jitkc_plugin
{

inline std::string diagToString(jitkcDiag_t* d)
{
    if(!d)
        return "unknown jitkc error";
    std::string msg = jitkcDiagMessage(d) ? jitkcDiagMessage(d) : "unknown jitkc error";
    jitkcDiagDestroy(d);
    return msg;
}

// RAII buffer guard for speculative/background execution: supports restore_value & reset_to_zero.
class BufferGuard
{
public:
    enum class Mode
    {
        RestoreValue,
        ResetToZero
    };

    BufferGuard(void* devPtr, size_t bytes, Mode mode, hipStream_t stream = nullptr)
        : _devPtr(devPtr)
        , _bytes(bytes)
        , _mode(mode)
        , _stream(stream)
    {
        if(!_devPtr || _bytes == 0)
            return;
        if(_mode == Mode::RestoreValue)
        {
            _backup.resize(_bytes);
            if(hipMemcpyAsync(_backup.data(), _devPtr, _bytes, hipMemcpyDeviceToHost, _stream)
                   != hipSuccess
               || hipStreamSynchronize(_stream) != hipSuccess)
            {
                _backup.clear();
            }
        }
        else if(_mode == Mode::ResetToZero)
        {
            (void)hipMemsetAsync(_devPtr, 0, _bytes, _stream);
        }
    }

    ~BufferGuard()
    {
        if(!_devPtr || _bytes == 0)
            return;
        if(_mode == Mode::RestoreValue && !_backup.empty())
        {
            (void)hipMemcpyAsync(_devPtr, _backup.data(), _bytes, hipMemcpyHostToDevice, _stream);
            (void)hipStreamSynchronize(_stream);
        }
        else if(_mode == Mode::ResetToZero)
        {
            (void)hipMemsetAsync(_devPtr, 0, _bytes, _stream);
            (void)hipStreamSynchronize(_stream);
        }
    }

    BufferGuard(const BufferGuard&) = delete;
    BufferGuard& operator=(const BufferGuard&) = delete;

private:
    void* _devPtr = nullptr;
    size_t _bytes = 0;
    Mode _mode = Mode::RestoreValue;
    hipStream_t _stream = nullptr;
    std::vector<uint8_t> _backup;
};

class JitkcRuntime
{
public:
    static JitkcRuntime& instance()
    {
        static JitkcRuntime rt;
        return rt;
    }

    jitkcContext_t* context()
    {
        std::lock_guard<std::mutex> lock(_mu);
        ensureInitLocked();
        return _ctx;
    }

    const jitkcKernel_t* getKernel(const std::string& descriptorPath)
    {
        std::lock_guard<std::mutex> lock(_mu);
        ensureInitLocked();
        auto it = _kernels.find(descriptorPath);
        if(it != _kernels.end())
            return it->second;

        jitkcKernel_t* k = nullptr;
        jitkcDiag_t* d = nullptr;
        auto st = jitkcKernelLoadFile(_ctx, descriptorPath.c_str(), &k, &d);
        if(st != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "jitkcKernelLoadFile failed for " + descriptorPath + ": " + diagToString(d));
        }
        _kernels[descriptorPath] = k;
        return k;
    }

    // Full cache-key hygiene: uses jitkcCompileKey (covers buildId, toolchain, canonical descriptor,
    // raw kernel text, transitively resolved modules, resolved knobs, target, language, fusion).
    std::string computeCompileKey(const std::string& descriptorPath,
                                  const std::string& knobsJson,
                                  const std::string& target = "gfx1201")
    {
        const jitkcKernel_t* k = getKernel(descriptorPath);
        jitkcKnobs_t* kn = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKnobsCreate(k, &kn) != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "jitkcKnobsCreate failed");
        }
        if(!knobsJson.empty() && knobsJson != "{}")
        {
            if(jitkcKnobsSetJson(kn, knobsJson.c_str(), &d) != JITKC_STATUS_SUCCESS)
            {
                jitkcKnobsDestroy(kn);
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    "jitkcKnobsSetJson failed: " + diagToString(d));
            }
        }
        jitkcCompileOptions_t opts{};
        opts.structSize = sizeof(opts);
        char keyBuf[JITKC_KEY_BYTES]{};
        jitkcContext_t* ctx = context();
        auto st = jitkcCompileKey(ctx, k, kn, target.c_str(), &opts, keyBuf, sizeof(keyBuf), &d);
        jitkcKnobsDestroy(kn);
        if(st != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "jitkcCompileKey failed: " + diagToString(d));
        }
        return std::string(keyBuf);
    }

    bool isCached(const std::string& descriptorPath,
                  const std::string& knobsJson,
                  const std::string& target = "gfx1201")
    {
        const std::string key = computeCompileKey(descriptorPath, knobsJson, target);
        {
            std::lock_guard<std::mutex> lock(_mu);
            if(_artifacts.find(key) != _artifacts.end())
                return true;
        }
        const auto dir = cacheDir();
        if(!dir.empty())
        {
            std::error_code ec;
            if(std::filesystem::exists(dir / (key + ".co"), ec)
               && std::filesystem::exists(dir / (key + ".json"), ec))
            {
                return true;
            }
        }
        return false;
    }

    const jitkcArtifact_t* compileCached(const std::string& descriptorPath,
                                         const std::string& knobsJson,
                                         const std::string& target = "gfx1201",
                                         jitkcContext_t* overrideCtx = nullptr)
    {
        const std::string cacheKey = computeCompileKey(descriptorPath, knobsJson, target);
        {
            std::lock_guard<std::mutex> lock(_mu);
            auto it = _artifacts.find(cacheKey);
            if(it != _artifacts.end())
            {
                _memHits.fetch_add(1, std::memory_order_relaxed);
                return it->second;
            }
        }

        // Check persistent on-disk cache
        if(const jitkcArtifact_t* diskArt = tryLoadFromDisk(cacheKey))
        {
            _diskHits.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(_mu);
            auto [it, inserted] = _artifacts.emplace(cacheKey, const_cast<jitkcArtifact_t*>(diskArt));
            if(!inserted)
            {
                jitkcArtifactDestroy(const_cast<jitkcArtifact_t*>(diskArt));
            }
            return it->second;
        }

        const jitkcKernel_t* k = getKernel(descriptorPath);
        jitkcKnobs_t* kn = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKnobsCreate(k, &kn) != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "jitkcKnobsCreate failed");
        }
        if(!knobsJson.empty() && knobsJson != "{}")
        {
            if(jitkcKnobsSetJson(kn, knobsJson.c_str(), &d) != JITKC_STATUS_SUCCESS)
            {
                jitkcKnobsDestroy(kn);
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    "jitkcKnobsSetJson failed: " + diagToString(d));
            }
        }

        jitkcCompileOptions_t opts{};
        opts.structSize = sizeof(opts);
        opts.emit = 0;
        opts.fusionJson = nullptr;

        jitkcArtifact_t* art = nullptr;
        jitkcContext_t* ctx = overrideCtx ? overrideCtx : context();
        auto st = jitkcCompile(ctx, k, kn, target.c_str(), &opts, &art, &d);
        jitkcKnobsDestroy(kn);
        if(st != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "jitkcCompile failed for " + descriptorPath + " knobs=" + knobsJson + ": "
                    + diagToString(d));
        }
        _compiles.fetch_add(1, std::memory_order_relaxed);

        // Save to persistent on-disk cache before prepare
        saveToDisk(cacheKey, art);

        if(jitkcArtifactPrepare(art, 0, &d) != JITKC_STATUS_SUCCESS)
        {
            if(d)
                jitkcDiagDestroy(d);
        }

        std::lock_guard<std::mutex> lock(_mu);
        auto [it, inserted] = _artifacts.emplace(cacheKey, art);
        if(!inserted)
        {
            jitkcArtifactDestroy(art);
        }
        return it->second;
    }

    // Compile and inspect ELF .note resources; step down once if VGPR > 128 or scratch spill > 0.
    const jitkcArtifact_t* compileWithElfCheck(
        const std::string& descriptorPath,
        const std::string& knobsJson,
        const std::function<std::string(const std::string&)>& stepDownFn,
        const std::string& target = "gfx1201",
        jitkcContext_t* overrideCtx = nullptr)
    {
        const jitkcArtifact_t* art = compileCached(descriptorPath, knobsJson, target, overrideCtx);
        jitkcElfResources_t res{};
        jitkcDiag_t* d = nullptr;
        if(jitkcArtifactReadElfResources(art, &res, &d) == JITKC_STATUS_SUCCESS)
        {
            const bool needsStepDown
                = (res.scratchBytes > 0 || res.vgprSpillCount > 0 || res.vgprCount > 240);
            if(needsStepDown && stepDownFn)
            {
                const std::string nextKnobs = stepDownFn(knobsJson);
                if(!nextKnobs.empty() && nextKnobs != knobsJson)
                {
                    const jitkcArtifact_t* alt
                        = compileCached(descriptorPath, nextKnobs, target, overrideCtx);
                    jitkcElfResources_t altRes{};
                    jitkcDiag_t* d2 = nullptr;
                    if(jitkcArtifactReadElfResources(alt, &altRes, &d2) == JITKC_STATUS_SUCCESS)
                    {
                        HIPDNN_PLUGIN_LOG_INFO(
                            "jitkc ELF step-down: " << descriptorPath
                            << " vgpr " << res.vgprCount << "->" << altRes.vgprCount
                            << " scratch " << res.scratchBytes << "->" << altRes.scratchBytes
                            << " lds " << res.ldsBytes << "->" << altRes.ldsBytes);
                        if(altRes.scratchBytes <= res.scratchBytes
                           && (altRes.vgprCount < res.vgprCount || res.scratchBytes > 0))
                        {
                            return alt;
                        }
                    }
                    if(d2)
                        jitkcDiagDestroy(d2);
                }
            }
        }
        else if(d)
        {
            jitkcDiagDestroy(d);
        }
        return art;
    }

    // Track 2: enqueue async background specialization; invokes onReady(art) on completion.
    void submitAsyncCompile(const std::string& descriptorPath,
                            const std::string& knobsJson,
                            const std::function<std::string(const std::string&)>& stepDownFn,
                            std::function<void(const jitkcArtifact_t*)> onReady,
                            const std::string& target = "gfx1201")
    {
        if(isCached(descriptorPath, knobsJson, target))
        {
            const auto* art = compileWithElfCheck(descriptorPath, knobsJson, stepDownFn, target);
            if(onReady)
                onReady(art);
            return;
        }
        std::lock_guard<std::mutex> lock(_bgMu);
        ensureBgThreadLocked();
        _bgQueue.push_back(BgTask{descriptorPath, knobsJson, target, stepDownFn, std::move(onReady)});
        _bgPending.fetch_add(1, std::memory_order_release);
        _bgCv.notify_one();
    }

    void waitForBackground()
    {
        std::unique_lock<std::mutex> lock(_bgMu);
        _bgDoneCv.wait(lock, [this] {
            return _bgQueue.empty() && _bgPending.load(std::memory_order_acquire) == 0;
        });
    }

    bool checkArgs(const std::string& descriptorPath,
                   const std::string& knobsJson,
                   const jitkcArgs_t* args,
                   const std::string& target = "gfx1201")
    {
        const jitkcKernel_t* k = getKernel(descriptorPath);
        jitkcKnobs_t* kn = nullptr;
        if(jitkcKnobsCreate(k, &kn) != JITKC_STATUS_SUCCESS)
            return false;
        jitkcDiag_t* d = nullptr;
        if(!knobsJson.empty() && knobsJson != "{}")
        {
            if(jitkcKnobsSetJson(kn, knobsJson.c_str(), &d) != JITKC_STATUS_SUCCESS)
            {
                if(d)
                    jitkcDiagDestroy(d);
                jitkcKnobsDestroy(kn);
                return false;
            }
        }
        auto st = jitkcKernelCheckArgs(k, kn, target.c_str(), args, &d);
        if(d)
            jitkcDiagDestroy(d);
        jitkcKnobsDestroy(kn);
        return st == JITKC_STATUS_SUCCESS;
    }

    uint64_t memHits() const { return _memHits.load(std::memory_order_relaxed); }
    uint64_t diskHits() const { return _diskHits.load(std::memory_order_relaxed); }
    uint64_t compiles() const { return _compiles.load(std::memory_order_relaxed); }

private:
    struct BgTask
    {
        std::string descPath;
        std::string knobsJson;
        std::string target;
        std::function<std::string(const std::string&)> stepDownFn;
        std::function<void(const jitkcArtifact_t*)> onReady;
    };

    JitkcRuntime() = default;
    ~JitkcRuntime()
    {
        {
            std::lock_guard<std::mutex> lock(_bgMu);
            _bgStop = true;
            _bgCv.notify_all();
        }
#ifdef _WIN32
        if(_bgThread.joinable())
        {
            // Process/DLL teardown on Windows: detach and let OS reclaim to avoid loader-lock deadlock or UAF.
            _bgThread.detach();
            return;
        }
#else
        if(_bgThread.joinable())
            _bgThread.join();
#endif
        if(_bgCtx)
            jitkcContextDestroy(_bgCtx);
        for(auto& [_, a] : _artifacts)
            jitkcArtifactDestroy(a);
        for(auto& [_, k] : _kernels)
            jitkcKernelDestroy(k);
        if(_ctx)
            jitkcContextDestroy(_ctx);
    }

    static std::string workerPathStr()
    {
        if(const char* envWorker = std::getenv("JITKC_WORKER_PATH"); envWorker && *envWorker)
            return std::string(envWorker);
        if(const char* envWorker2 = std::getenv("JITKC_WORKER"); envWorker2 && *envWorker2)
            return std::string(envWorker2);
        return {};
    }

    static std::filesystem::path cacheDir()
    {
        const char* disable = std::getenv("JITKC_DISABLE_DISK_CACHE");
        if(disable && std::string(disable) == "1")
            return {};
        const char* envDir = std::getenv("JITKC_CACHE_DIR");
        if(envDir && *envDir)
            return std::filesystem::path(envDir);
        std::error_code ec;
        auto tmp = std::filesystem::temp_directory_path(ec);
        return ec ? std::filesystem::path() : (tmp / "jitkc_gfx12_plugin_cache");
    }

    const jitkcArtifact_t* tryLoadFromDisk(const std::string& key)
    {
        const auto dir = cacheDir();
        if(dir.empty())
            return nullptr;
        const auto coPath = dir / (key + ".co");
        const auto metaPath = dir / (key + ".json");
        std::error_code ec;
        if(!std::filesystem::exists(coPath, ec) || !std::filesystem::exists(metaPath, ec))
            return nullptr;

        std::ifstream coIn(coPath, std::ios::binary | std::ios::ate);
        if(!coIn)
            return nullptr;
        const auto coSize = static_cast<size_t>(coIn.tellg());
        coIn.seekg(0);
        std::vector<uint8_t> coBytes(coSize);
        if(coSize > 0 && !coIn.read(reinterpret_cast<char*>(coBytes.data()), coSize))
            return nullptr;

        std::ifstream metaIn(metaPath, std::ios::binary | std::ios::ate);
        if(!metaIn)
            return nullptr;
        const auto metaSize = static_cast<size_t>(metaIn.tellg());
        metaIn.seekg(0);
        std::string metaJson(metaSize, '\0');
        if(metaSize > 0 && !metaIn.read(metaJson.data(), metaSize))
            return nullptr;

        jitkcArtifact_t* art = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcArtifactLoad(coBytes.data(), coBytes.size(), metaJson.c_str(), &art, &d)
           != JITKC_STATUS_SUCCESS)
        {
            if(d)
                jitkcDiagDestroy(d);
            return nullptr;
        }
        if(jitkcArtifactPrepare(art, 0, &d) != JITKC_STATUS_SUCCESS)
        {
            if(d)
                jitkcDiagDestroy(d);
        }
        return art;
    }

    void saveToDisk(const std::string& key, const jitkcArtifact_t* art)
    {
        const auto dir = cacheDir();
        if(dir.empty())
            return;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if(ec)
            return;

        const void* coBytes = nullptr;
        size_t coSize = 0;
        if(jitkcArtifactCodeObject(art, &coBytes, &coSize) != JITKC_STATUS_SUCCESS || !coBytes)
            return;
        const char* meta = jitkcArtifactMetadataJson(art);
        if(!meta)
            return;

        static std::atomic<uint64_t> sTmpSeq{0};
        const std::string uniq = ".tmp." + std::to_string(sTmpSeq.fetch_add(1, std::memory_order_relaxed));
        const auto coTmp = dir / (key + ".co" + uniq);
        const auto coFinal = dir / (key + ".co");
        const auto metaTmp = dir / (key + ".json" + uniq);
        const auto metaFinal = dir / (key + ".json");

        {
            std::ofstream out(coTmp, std::ios::binary | std::ios::trunc);
            if(!out)
                return;
            out.write(static_cast<const char*>(coBytes), static_cast<std::streamsize>(coSize));
        }
        {
            std::ofstream out(metaTmp, std::ios::binary | std::ios::trunc);
            if(!out)
                return;
            out << meta;
        }
        if(std::filesystem::exists(coFinal, ec)) { std::filesystem::remove(coTmp, ec); } else { std::filesystem::rename(coTmp, coFinal, ec); if(ec) std::filesystem::remove(coTmp, ec); }
        if(std::filesystem::exists(metaFinal, ec)) { std::filesystem::remove(metaTmp, ec); } else { std::filesystem::rename(metaTmp, metaFinal, ec); if(ec) std::filesystem::remove(metaTmp, ec); }
    }

    void ensureInitLocked()
    {
        if(_ctx)
            return;
        jitkcContextOptions_t opts{};
        opts.structSize = sizeof(opts);
        const char* poolEnv = std::getenv("JITKC_WORKER_POOL_SIZE");
        opts.workerPoolSize = (poolEnv && *poolEnv) ? std::max(1, std::atoi(poolEnv)) : 2;
        const std::string wp = workerPathStr();
        opts.workerPath = wp.empty() ? nullptr : wp.c_str();
        if(jitkcContextCreate(&opts, &_ctx) != JITKC_STATUS_SUCCESS)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "jitkcContextCreate failed");
        }
    }

    void ensureBgThreadLocked()
    {
        if(_bgThread.joinable())
            return;
        _bgThread = std::thread([this]() {
            jitkcContextOptions_t opts{};
            opts.structSize = sizeof(opts);
            opts.workerPoolSize = 1;
            const std::string wp = workerPathStr();
            opts.workerPath = wp.empty() ? nullptr : wp.c_str();
            if(jitkcContextCreate(&opts, &_bgCtx) != JITKC_STATUS_SUCCESS)
                _bgCtx = nullptr;

            while(true)
            {
                BgTask task;
                {
                    std::unique_lock<std::mutex> lock(_bgMu);
                    _bgCv.wait(lock, [this] { return _bgStop || !_bgQueue.empty(); });
                    if(_bgStop && _bgQueue.empty())
                        break;
                    task = std::move(_bgQueue.front());
                    _bgQueue.pop_front();
                }
                try
                {
                    const jitkcArtifact_t* art = compileWithElfCheck(
                        task.descPath, task.knobsJson, task.stepDownFn, task.target, _bgCtx);
                    if(task.onReady)
                        task.onReady(art);
                }
                catch(...)
                {
                    // Background specialization failure is non-fatal; Track 1 remains active.
                }
                _bgPending.fetch_sub(1, std::memory_order_release);
                _bgDoneCv.notify_all();
            }
        });
    }

    std::mutex _mu;
    jitkcContext_t* _ctx = nullptr;
    std::unordered_map<std::string, jitkcKernel_t*> _kernels;
    std::unordered_map<std::string, jitkcArtifact_t*> _artifacts;

    std::mutex _bgMu;
    std::condition_variable _bgCv;
    std::condition_variable _bgDoneCv;
    std::deque<BgTask> _bgQueue;
    std::thread _bgThread;
    jitkcContext_t* _bgCtx = nullptr;
    std::atomic<uint32_t> _bgPending{0};
    bool _bgStop = false;

    std::atomic<uint64_t> _memHits{0};
    std::atomic<uint64_t> _diskHits{0};
    std::atomic<uint64_t> _compiles{0};
};

} // namespace jitkc_plugin
